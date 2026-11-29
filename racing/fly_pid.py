"""Stage 1 step 3: fly the spline path with the library's PID controller, using the TRUE state.

Run from the repo root:
    python racing/fly_pid.py                    # GUI, 1.0 m/s
    python racing/fly_pid.py --gui false        # headless
    python racing/fly_pid.py --speed 2.0        # try a faster constant speed
"""
import argparse
import os
import time

import numpy as np
import pybullet as p

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import str2bool, sync

from course import COURSE, START_POS, build_course, draw_course_debug
from path import SplinePath, make_waypoints

HERE = os.path.dirname(__file__)
TAKEOFF_SEC = 2.0   # hover at the path's first point before the clock starts
SETTLE_SEC = 1.0    # keep flying (holding the final point) after the trajectory ends


class ConstantSpeedTrajectory:
    """Turns the geometric path into a timetable: position and velocity at time t.

    Speed profile: a smooth half-cosine ramp from 0 up to `speed` over `ramp` seconds,
    cruise at `speed`, then the mirror-image ramp back down to 0. With ramp = 0 the
    speed jumps instantly (infinite acceleration), which is what the first run did.
    """

    def __init__(self, path: SplinePath, speed: float, ramp: float = 1.0, n=20000):
        self.path, self.speed, self.ramp = path, speed, ramp
        # Lookup table: true distance travelled  <->  spline parameter s.
        s = np.linspace(0, path.length_param, n)
        pts = path.pos(s)
        dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        self._s_table, self._dist_table = s, dist
        self.length = dist[-1]
        # Each ramp covers speed*ramp/2 meters in `ramp` seconds, i.e. it "costs" ramp/2 seconds.
        assert speed * ramp <= self.length, "ramps longer than the path"
        self.duration = self.length / speed + ramp

    def speed_and_distance(self, t):
        """Speed (m/s) and distance travelled (m) at time t."""
        V, R, T = self.speed, self.ramp, self.duration
        t = float(np.clip(t, 0, T))
        if R == 0:
            return (V if t < T else 0.0), V * t
        ramp_dist = V * R / 2
        if t < R:                                   # ramp up: v = V (1 - cos(pi t / R)) / 2
            return (V * (1 - np.cos(np.pi * t / R)) / 2,
                    V * (t / 2 - R / (2 * np.pi) * np.sin(np.pi * t / R)))
        if t > T - R:                               # ramp down: mirror image of the ramp up
            tr = T - t
            return (V * (1 - np.cos(np.pi * tr / R)) / 2,
                    self.length - V * (tr / 2 - R / (2 * np.pi) * np.sin(np.pi * tr / R)))
        return V, ramp_dist + V * (t - R)           # cruise

    def __call__(self, t):
        """Reference position and velocity at time t (after the end: hold the last point)."""
        v, d = self.speed_and_distance(t)
        s = np.interp(d, self._dist_table, self._s_table)
        pos = self.path.pos(s)
        tangent = self.path.d1(s)
        vel = v * tangent / np.linalg.norm(tangent)   # FEEDFORWARD velocity
        return pos, vel


def fly(speed=1.0, gui=True, use_feedforward=True, ramp=1.0, verbose=True):
    """Fly one lap. Returns a dict of logged arrays (time, actual, reference, ...)."""
    path = SplinePath(make_waypoints())
    traj = ConstantSpeedTrajectory(path, speed, ramp=ramp)

    env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1,
                     initial_xyzs=np.array([START_POS]), physics=Physics.PYB,
                     pyb_freq=240, ctrl_freq=48, gui=gui, obstacles=False)
    client = env.getPyBulletClient()
    gate_ids = set(build_course(client))  # after any reset!
    drone_id = env.DRONE_IDS[0]
    if gui:
        draw_course_debug(client)
        ref_pts = path.pos(np.linspace(0, path.length_param, 300))
        for a, b in zip(ref_pts[:-1], ref_pts[1:]):
            p.addUserDebugLine(a, b, lineColorRGB=[0.2, 0.2, 1], lineWidth=1, physicsClientId=client)
        p.resetDebugVisualizerCamera(cameraDistance=5.5, cameraYaw=-60, cameraPitch=-40,
                                     cameraTargetPosition=[1.6, 1.5, 0.6], physicsClientId=client)

    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    dt = env.CTRL_TIMESTEP
    n_steps = int((TAKEOFF_SEC + traj.duration + SETTLE_SEC) / dt)
    log = {k: [] for k in ["t", "pos", "ref", "vel", "ref_vel", "rpy"]}
    crash_time = None

    action = np.zeros((1, 4))
    start = time.time()
    for i in range(n_steps):
        obs, _, _, _, _ = env.step(action)
        state = obs[0]
        t = i * dt - TAKEOFF_SEC          # negative during takeoff; 0 = trajectory clock starts
        ref_pos, ref_vel = traj(max(t, 0.0))
        if t < 0:
            ref_vel = np.zeros(3)         # just hover at the first point during takeoff
        if not use_feedforward:
            ref_vel = np.zeros(3)

        action[0, :], _, _ = ctrl.computeControlFromState(control_timestep=dt, state=state,
                                                          target_pos=ref_pos, target_vel=ref_vel)

        if t >= 0:
            log["t"].append(t)
            log["pos"].append(state[0:3])
            log["ref"].append(ref_pos)
            log["vel"].append(state[10:13])
            log["ref_vel"].append(ref_vel)
            log["rpy"].append(state[7:10])

        touching = [c for c in p.getContactPoints(bodyA=drone_id, physicsClientId=client)
                    if c[2] in gate_ids]
        if touching and crash_time is None:
            crash_time = t
            if verbose:
                print(f"CRASH: drone touched a gate at t = {t:.2f} s, position {np.round(state[0:3], 2)}")
        if gui:
            sync(i, start, dt)
    env.close()

    out = {k: np.array(v) for k, v in log.items()}
    out.update(speed=speed, ramp=ramp, duration=traj.duration, length=traj.length,
               crash_time=np.nan if crash_time is None else crash_time)
    err = np.linalg.norm(out["pos"] - out["ref"], axis=1)
    on_traj = out["t"] <= traj.duration
    out["err"] = err
    if verbose:
        print(f"Speed {speed} m/s, ramp {ramp} s, feedforward={use_feedforward}: path {traj.length:.2f} m, "
              f"planned time {traj.duration:.2f} s")
        print(f"Tracking error during the lap: mean {err[on_traj].mean()*100:.1f} cm, "
              f"max {err[on_traj].max()*100:.1f} cm, final {err[-1]*100:.1f} cm")
        print(f"Max tilt: {np.degrees(np.abs(out['rpy'][:, :2]).max()):.1f} deg")
    return out


def save_flight_figure(out, fig_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from show_course import gate_corners

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    ax.plot(out["ref"][:, 0], out["ref"][:, 1], "k--", lw=1, label="reference")
    ax.plot(out["pos"][:, 0], out["pos"][:, 1], color="tab:blue", lw=2, label="actual")
    for i, g in enumerate(COURSE):
        c = gate_corners(g)
        ax.plot(c[:2, 0], c[:2, 1], color="tab:orange", lw=4)
        ax.annotate(f"G{i+1}", g.center[:2], xytext=(8, 8), textcoords="offset points")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend()
    ax.set_title(f"Top-down, {out['speed']} m/s")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    ax = axes[0, 1]
    ax.plot(out["t"], out["err"] * 100)
    ax.axvline(out["duration"], color="gray", ls=":", label="planned end")
    if not np.isnan(out["crash_time"]):
        ax.axvline(out["crash_time"], color="red", label="crash")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("tracking error (cm)")
    ax.set_title("Distance between actual and reference")
    ax.grid(True)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(out["t"], out["ref"][:, 2], "k--", lw=1, label="reference z")
    ax.plot(out["t"], out["pos"][:, 2], color="tab:blue", label="actual z")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("height (m)")
    ax.grid(True)
    ax.legend()
    ax.set_title("Height")

    ax = axes[1, 1]
    ax.plot(out["t"], np.linalg.norm(out["ref_vel"], axis=1), "k--", lw=1, label="reference speed")
    ax.plot(out["t"], np.linalg.norm(out["vel"], axis=1), color="tab:blue", label="actual speed")
    ax2 = ax.twinx()
    ax2.plot(out["t"], np.degrees(np.linalg.norm(out["rpy"][:, :2], axis=1)), color="tab:green",
             alpha=0.6, label="tilt")
    ax2.set_ylabel("tilt (deg)", color="tab:green")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (m/s)")
    ax.grid(True)
    ax.legend(loc="upper left")
    ax.set_title("Speed and tilt")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fly the spline path with DSLPIDControl")
    parser.add_argument("--speed", default=1.0, type=float)
    parser.add_argument("--gui", default=True, type=str2bool)
    parser.add_argument("--feedforward", default=True, type=str2bool)
    parser.add_argument("--ramp", default=1.0, type=float, help="speed ramp-up/down time (s); 0 = instant")
    args = parser.parse_args()

    out = fly(speed=args.speed, gui=args.gui, use_feedforward=args.feedforward, ramp=args.ramp)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    tag = f"pid_v{args.speed:g}_ramp{args.ramp:g}" + ("" if args.feedforward else "_noff")
    save_flight_figure(out, os.path.join(HERE, "figures", f"flight_{tag}.png"))
    np.savez(os.path.join(HERE, "logs", f"flight_{tag}.npz"), **out)
    print(f"Saved figures/flight_{tag}.png and logs/flight_{tag}.npz")
