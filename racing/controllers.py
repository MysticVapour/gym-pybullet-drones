"""Controllers for the benchmark.

All methods share the SAME inner loop (the library's attitude PID at 240 Hz). They differ only
in the OUTER loop, which runs at 48 Hz and outputs a desired force vector F (world frame, N):
  - PIDOuter: the library's position PID law, F = P e + I int(e) + D de/dt + m g z
  - MPCOuter: a quadratic program that looks 1 s ahead and returns the best acceleration a,
              F = m (a + g z)
  - NNOuter:  a neural network trained to imitate MPCOuter (Stage 4), F = m (a + g z)
"""
import time

import casadi as ca
import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel

G = 9.8


class InnerLoop:
    """Force vector + yaw -> motor RPMs, using DSLPIDControl's attitude controller unchanged."""

    def __init__(self):
        self.dsl = DSLPIDControl(drone_model=DroneModel.CF2X)
        self.mass = self.dsl.GRAVITY / G
        self.last_target_euler = None
        self.rate_feedforward = False   # tested: no benefit, so keep the library's behaviour
        self.fixed_yaw = 0.0            # see note in rpm()

    def rpm(self, F, yaw, quat, dt):
        """NOTE (measured finding): asking the library's attitude loop to also turn the nose
        along the path cut MPC's best aggressiveness from a_max 10 to 5 m/s^2, although yaw error
        stayed < 18 deg and motors never saturated. Mechanism not identified. The airframe is
        symmetric, so we fly with a fixed heading (fixed_yaw) and give the camera a yaw gimbal.
        Set fixed_yaw = None to follow the requested yaw instead."""
        if self.fixed_yaw is not None:
            yaw = self.fixed_yaw
        d = self.dsl
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        # BUG WORKAROUND (library): _dslPIDAttitudeControl differentiates Euler angles as
        # (cur_rpy - last_rpy) / dt WITHOUT wrapping, so yaw crossing +-180 deg looks like a
        # ~1500 rad/s spin and the D term slams the motors. Re-express last_rpy on the same
        # side of the +-pi seam as the current angles, so the difference is the short way round.
        cur_rpy = np.array(p.getEulerFromQuaternion(quat))
        d.last_rpy = cur_rpy - ((cur_rpy - d.last_rpy + np.pi) % (2 * np.pi) - np.pi)
        # Same conversion as DSLPIDControl._dslPIDPositionControl (lines 204-213):
        scalar_thrust = max(0.0, float(F @ R[:, 2]))      # only the part along the body z axis
        thrust = (np.sqrt(scalar_thrust / (4 * d.KF)) - d.PWM2RPM_CONST) / d.PWM2RPM_SCALE
        z_ax = F / np.linalg.norm(F)                        # point the body z axis along F
        x_c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        y_ax = np.cross(z_ax, x_c)
        y_ax /= np.linalg.norm(y_ax)
        x_ax = np.cross(y_ax, z_ax)
        target_euler = Rotation.from_matrix(np.column_stack([x_ax, y_ax, z_ax])).as_euler("XYZ")
        # RATE FEEDFORWARD: the library's D term damps Euler-angle rates towards target_rpy_rates.
        # Passing zeros (the library default) makes it resist every attitude change, including the
        # ones we ask for. Pass the rate at which the TARGET attitude is changing instead.
        rates = np.zeros(3)
        if self.rate_feedforward and self.last_target_euler is not None:
            rates = ((target_euler - self.last_target_euler + np.pi) % (2 * np.pi) - np.pi) / dt
        self.last_target_euler = target_euler
        return d._dslPIDAttitudeControl(dt, thrust, quat, target_euler, rates)


class PIDOuter:
    """Exactly the position loop of DSLPIDControl (same gains, same integral clipping)."""
    name = "PID"

    def __init__(self, mass):
        d = DSLPIDControl(drone_model=DroneModel.CF2X)
        self.P, self.I, self.D = d.P_COEFF_FOR, d.I_COEFF_FOR, d.D_COEFF_FOR
        self.mg = mass * G
        self.integral = np.zeros(3)

    def force(self, t, state, traj, dt):
        r, rv, _, yaw = (x[0] for x in traj.sample(t))
        e, ev = r - state["pos"], rv - state["vel"]
        self.integral = np.clip(self.integral + e * dt, -2.0, 2.0)
        self.integral[2] = np.clip(self.integral[2], -0.15, 0.15)
        F = self.P * e + self.I * self.integral + self.D * ev + np.array([0, 0, self.mg])
        return F, yaw


class MPCOuter:
    """Linear MPC on a point-mass model (a 'double integrator': position' = v, v' = a).

    Every 1/48 s we solve, over a horizon of N steps of length h:
        minimise  sum_k  q_p |p_k - r_k|^2 + q_v |v_k - rv_k|^2 + r_a |a_k - ra_k|^2
        subject to the point-mass dynamics, and
                   tilt limit:   |a_xy| <= tan(theta_max) (a_z + g)   (8-sided polygon)
                   thrust limit: g_min <= a_z + g <= cos(theta_max) * T_max / m
    and apply only the first acceleration a_0. The reference acceleration ra_k is the
    feedforward that PID lacks; the horizon lets it 'see' turns before reaching them.
    Simplification: the attitude dynamics are left to the inner loop (not in the model).
    """
    name = "MPC"

    def __init__(self, mass, N=25, h=0.04, q_p=100.0, q_v=10.0, r_a=1.0,
                 theta_max_deg=60.0, thrust_to_weight=2.25, thrust_margin=0.75, tau=(0.18, 0.18, 0.04)):
        """tau: first-order lag (s) between commanded and achieved acceleration, per axis.
        Fitted from flight data: the inner loop must rotate the drone before horizontal
        acceleration appears (~0.18 s), vertical only needs motor speed (~0.04 s).
        tau=None gives the plain double-integrator MPC (acceleration appears instantly).
        thrust_margin: use at most this fraction of max thrust, keeping the rest for steering
        (rotating the drone needs some motors faster than others)."""
        self.mass, self.N, self.h = mass, N, h
        self.tau = None if tau is None else np.asarray(tau, dtype=float)
        tan_t = np.tan(np.deg2rad(theta_max_deg))
        T_lim = thrust_margin * thrust_to_weight * G     # max |u + g| (m/s^2)
        nx = 6 if tau is None else 9
        opti = ca.Opti("conic")
        X = opti.variable(nx, N + 1)       # [p, v] or [p, v, a_actual]
        U = opti.variable(3, N)            # commanded acceleration
        x0 = opti.parameter(nx)
        R = opti.parameter(3, N)
        RV = opti.parameter(3, N)
        RA = opti.parameter(3, N)
        opti.subject_to(X[:, 0] == x0)
        cost = 0
        for k in range(N):
            pk, vk, uk = X[0:3, k], X[3:6, k], U[:, k]
            ak = uk if tau is None else X[6:9, k]          # acceleration actually acting now
            opti.subject_to(X[0:3, k + 1] == pk + h * vk + 0.5 * h**2 * ak)
            opti.subject_to(X[3:6, k + 1] == vk + h * ak)
            if tau is not None:
                opti.subject_to(X[6:9, k + 1] == ak + (h / self.tau) * (uk - ak))
            cost += q_p * ca.sumsqr(X[0:3, k + 1] - R[:, k]) + q_v * ca.sumsqr(X[3:6, k + 1] - RV[:, k])
            cost += r_a * ca.sumsqr(uk - RA[:, k])
            for th in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                # tilt limit (8-sided cone)
                opti.subject_to(np.cos(th) * uk[0] + np.sin(th) * uk[1] <= tan_t * (uk[2] + G))
                # total thrust limit |u + g| <= T_lim, as a polyhedron (8 azimuths x 4 elevations)
                for ph in np.deg2rad([0, 30, 60]):
                    opti.subject_to(np.cos(ph) * (np.cos(th) * uk[0] + np.sin(th) * uk[1])
                                    + np.sin(ph) * (uk[2] + G) <= T_lim)
            opti.subject_to(opti.bounded(0.3 * G, uk[2] + G, T_lim))    # never cut thrust fully
        opti.minimize(cost)
        opti.solver("osqp", {"error_on_fail": False}, {"verbose": False, "eps_abs": 1e-4,
                                                      "eps_rel": 1e-4, "max_iter": 400})
        self.solve = opti.to_function("mpc", [x0, R, RV, RA], [U[:, 0]])
        self.a_est = np.zeros(3)   # running estimate of the acceleration currently acting

    def force(self, t, state, traj, dt):
        ts = t + self.h * np.arange(1, self.N + 1)
        r, rv, ra, _ = traj.sample(ts)
        _, _, _, yaw_now = traj.sample(t)
        x0 = np.concatenate([state["pos"], state["vel"]])
        if self.tau is not None:
            x0 = np.concatenate([x0, self.a_est])
        u = np.array(self.solve(x0, r.T, rv.T, ra.T)).ravel()
        if self.tau is not None:   # propagate our own lag model over the hold interval
            self.a_est += (1 - np.exp(-dt / self.tau)) * (u - self.a_est)
        return self.mass * (u + np.array([0, 0, G])), yaw_now[0]


# Lag time constants (x, y, z) re-identified per condition with identify.py (one lap, a_max 3).
ID_TAU = {"nominal": (0.18, 0.18, 0.02), "aero": (0.16, 0.16, 0.02),
          "motor_lag": (0.19, 0.19, 0.09), "lag_0.072": (0.19, 0.19, 0.09)}


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0
