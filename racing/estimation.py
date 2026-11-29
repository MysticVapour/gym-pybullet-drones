"""Stage 3: state estimation from a noisy IMU + camera gate detection (no true position!).

Pipeline (the controller only ever sees the output of `Estimator.update`):
  IMU (240 Hz): accelerometer = true acceleration + constant bias + white noise (world frame;
                attitude is assumed known from the onboard attitude estimator - a simplification).
  Camera (30 Hz): 160x120 image from a camera on a 3-axis gimbal, kept level and pointed along
                the estimated direction of travel.
  Gate detector: colour threshold -> square contours -> 4 corners -> which gate is it
                (the one whose predicted image position is nearest) -> camera position by
                intersecting the 4 corner rays with the gate's 4 known corners (linear least squares).
  Kalman filter: state [position, velocity, accelerometer bias]; IMU predicts, camera fixes correct.
"""
import cv2
import numpy as np
import pybullet as p

W, H, FOV_DEG = 160, 120, 90
CAM_EVERY = 8                       # 240 Hz / 8 = 30 Hz
F_PX = (H / 2) / np.tan(np.deg2rad(FOV_DEG) / 2)       # focal length in px; PyBullet fov is VERTICAL
K_INV = np.linalg.inv(np.array([[F_PX, 0, W / 2], [0, F_PX, H / 2], [0, 0, 1]]))
COLORS = {"orange": ((5, 120, 80), (25, 255, 255)), "green": ((40, 100, 60), (85, 255, 255))}

ACC_NOISE = 0.3     # m/s^2 white noise per sample (vibration-dominated, generous)
ACC_BIAS = 0.15     # m/s^2 std of the constant bias drawn per episode
BIAS_WALK = 0.02    # m/s^2/sqrt(s) assumed in the filter


def gate_corners_world(g):
    """Outer corners of the frame (what the colour contour traces), world coordinates."""
    h = g.size / 2 + g.thickness
    local = np.array([[0, h, h], [0, -h, h], [0, -h, -h], [0, h, -h]])
    return np.array(g.center) + local @ g.rotation.T


class GimbalCamera:
    """Level camera pointing at heading `yaw`; returns RGB image and camera->world rotation."""

    def __init__(self, client):
        self.client = client
        self.proj = p.computeProjectionMatrixFOV(fov=FOV_DEG, aspect=W / H, nearVal=0.05, farVal=20)

    @staticmethod
    def rotation(yaw):
        """Columns: camera x (image right), y (image down), z (forward) in world coordinates."""
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
        down = np.array([0.0, 0.0, -1.0])
        return np.column_stack([right, down, fwd])

    def capture(self, pos, yaw):
        R = self.rotation(yaw)
        view = p.computeViewMatrix(pos, pos + R[:, 2], -R[:, 1])
        _, _, rgb, _, _ = p.getCameraImage(W, H, view, self.proj, renderer=p.ER_TINY_RENDERER,
                                           flags=p.ER_NO_SEGMENTATION_MASK, physicsClientId=self.client)
        return np.reshape(rgb, (H, W, 4))[:, :, :3].astype(np.uint8), R


def detect_quads(img):
    """All 4-cornered colour blobs that don't touch the image border. Returns list of (4,2) arrays."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    quads = []
    for lo, hi in COLORS.values():
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < 40:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
                continue                         # clipped by the image edge: corners unreliable
            approx = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append(approx.reshape(4, 2).astype(float))
    return quads


def project(pts_world, cam_pos, R):
    pc = (pts_world - cam_pos) @ R             # world -> camera coordinates
    z = pc[:, 2]
    uv = np.column_stack([F_PX * pc[:, 0] / z + W / 2, F_PX * pc[:, 1] / z + H / 2])
    return uv, z


def locate_from_corners(px, corners_world, R):
    """Camera position c such that each corner X_j lies on its pixel ray: X_j = c + lam_j d_j.
    Unknowns (c, lam_1..4): 12 linear equations, 7 unknowns -> least squares."""
    d = (K_INV @ np.column_stack([px, np.ones(4)]).T).T @ R.T    # ray directions in world frame
    A = np.zeros((12, 7))
    b = corners_world.reshape(-1)
    for j in range(4):
        A[3 * j:3 * j + 3, 0:3] = np.eye(3)
        A[3 * j:3 * j + 3, 3 + j] = d[j]
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[:3], sol[3:]


class Estimator:
    def __init__(self, env, gates, seed=0):
        self.cam = GimbalCamera(env.getPyBulletClient())
        self.gates = gates
        self.corners = [gate_corners_world(g) for g in gates]
        self.rng = np.random.default_rng(500 + seed)
        self.bias = self.rng.normal(0, ACC_BIAS, 3)
        self.x = None                       # [p, v, b]
        self.P = None
        self.prev_vel, self.prev_t = None, None
        self.k = 0
        self.n_fixes = self.n_rejected = 0
        self.next_gate = 0                  # race progress, tracked from the ESTIMATE
        self.prev_est = None
        self.fix_log = []

    def _init(self, s):
        self.x = np.concatenate([s["pos"], np.zeros(3), np.zeros(3)])   # start pad position known
        self.P = np.diag([0.02**2] * 3 + [0.05**2] * 3 + [ACC_BIAS**2] * 3)

    def update(self, t, s_true):
        if self.x is None:
            self._init(s_true)
            self.prev_vel, self.prev_t = s_true["vel"], t
            return self._out(s_true)
        dt = t - self.prev_t
        # --- IMU measurement (true acceleration from the simulator + bias + noise) ---
        a_true = (s_true["vel"] - self.prev_vel) / dt
        a_meas = a_true + self.bias + self.rng.normal(0, ACC_NOISE, 3)
        self.prev_vel, self.prev_t = s_true["vel"], t
        # --- Kalman predict ---
        pk, vk, bk = self.x[0:3], self.x[3:6], self.x[6:9]
        a = a_meas - bk
        self.x[0:3] = pk + vk * dt + 0.5 * a * dt**2
        self.x[3:6] = vk + a * dt
        Fm = np.eye(9)
        Fm[0:3, 3:6] = np.eye(3) * dt
        Fm[0:3, 6:9] = -0.5 * np.eye(3) * dt**2
        Fm[3:6, 6:9] = -np.eye(3) * dt
        Q = np.zeros((9, 9))
        Q[3:6, 3:6] = np.eye(3) * (ACC_NOISE * dt) ** 2
        Q[0:3, 0:3] = np.eye(3) * (0.5 * ACC_NOISE * dt**2) ** 2
        Q[6:9, 6:9] = np.eye(3) * BIAS_WALK**2 * dt
        self.P = Fm @ self.P @ Fm.T + Q
        # --- Race progress: did the estimate just cross the next gate's plane? ---
        if self.prev_est is not None and self.next_gate < len(self.gates):
            g = self.gates[self.next_gate]
            c, n = np.array(g.center), g.normal
            if (self.prev_est - c) @ n < 0 <= (self.x[0:3] - c) @ n and \
                    np.linalg.norm(self.x[0:3] - c) < 1.0:
                self.next_gate += 1
        self.prev_est = self.x[0:3].copy()
        # --- Camera correction at 30 Hz ---
        self.k += 1
        if self.k % CAM_EVERY == 0:
            self._camera_update(s_true["pos"], t)
        return self._out(s_true)

    def _camera_update(self, true_pos, t):
        est_p, est_v = self.x[0:3], self.x[3:6]
        yaw = np.arctan2(est_v[1], est_v[0]) if np.linalg.norm(est_v[:2]) > 0.3 else self._yaw_to_next(est_p)
        # The image is rendered from the TRUE position (that's where the camera really is),
        # but everything we compute from it uses only the estimate.
        img, R = self.cam.capture(true_pos, yaw)
        for quad in detect_quads(img):
            gi, px = self._associate(quad, est_p, R)
            if gi is None:
                continue
            c, lam = locate_from_corners(px, self.corners[gi], R)
            if np.any(lam <= 0):
                continue
            dist = float(np.mean(lam))
            sigma = 0.01 + 0.01 * dist**2           # fixes get worse with distance
            Rm = np.eye(3) * sigma**2
            Hm = np.zeros((3, 9))
            Hm[:, 0:3] = np.eye(3)
            y = c - self.x[0:3]
            S = Hm @ self.P @ Hm.T + Rm
            if y @ np.linalg.solve(S, y) > 16.0:     # chi-square gate (3 dof, ~99.9 %)
                self.n_rejected += 1
                continue
            Kg = self.P @ Hm.T @ np.linalg.inv(S)
            self.x = self.x + Kg @ y
            self.P = (np.eye(9) - Kg @ Hm) @ self.P
            self.n_fixes += 1
            self.fix_log.append((t, gi, float(np.linalg.norm(c - true_pos)), dist))

    def _associate(self, quad, est_p, R):
        """Which gate is this quad? Only the next two gates in race order are candidates (race
        knowledge prevents matching a distant gate seen through the opening), and among them the
        one whose predicted outline lies closest in the image."""
        best, best_d, best_px = None, 25.0, None   # max mean corner distance (px)
        candidates = range(self.next_gate, min(self.next_gate + 2, len(self.gates)))
        for gi in candidates:
            cw = self.corners[gi]
            uv, z = project(cw, est_p, R)
            if np.any(z < 0.2):
                continue
            # match detected corners to predicted ones (4! small: try the 4 cyclic orders x 2 dirs)
            for order in _ORDERS:
                d = np.mean(np.linalg.norm(quad[order] - uv, axis=1))
                if d < best_d:
                    best, best_d, best_px = gi, d, quad[order]
        return best, best_px

    def _yaw_to_next(self, est_p):
        g = self.gates[min(self.next_gate, len(self.gates) - 1)]
        d = np.array(g.center) - est_p
        return np.arctan2(d[1], d[0])

    def _out(self, s_true):
        return {"pos": self.x[0:3].copy(), "vel": self.x[3:6].copy(), "quat": s_true["quat"]}


_ORDERS = [np.roll(np.arange(4), k) for k in range(4)] + [np.roll(np.arange(4)[::-1], k) for k in range(4)]
