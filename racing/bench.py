"""The benchmark: fly one episode of (method, condition, seed, a_max) and score it.

    python racing/bench.py --method MPC --a_max 6 --condition nominal --seed 0 [--gui true]
"""
import argparse
import time

import numpy as np

from gym_pybullet_drones.utils.utils import str2bool, sync

from controllers import InnerLoop, MPCOuter, PIDOuter
from planning import Trajectory
from sim import CONDITIONS, CTRL_FREQ, OUTER_FREQ, Referee, contact_crash, make_env, perturbed_course

TAKEOFF_SEC = 2.0
TIMEOUT_EXTRA = 3.0


def make_outer(method, mass, policy=None, condition=None):
    if method == "MPC-ID":   # MPC whose lag model was re-identified under this condition
        from controllers import ID_TAU
        return MPCOuter(mass, tau=ID_TAU[condition.name])
    if method == "PID":
        return PIDOuter(mass)
    if method == "MPC":
        return MPCOuter(mass)
    if method == "NN":
        from learned import NNOuter
        return NNOuter(mass, policy)
    raise ValueError(method)


def true_state(obs):
    return {"pos": obs[0:3].copy(), "quat": obs[3:7].copy(), "vel": obs[10:13].copy()}


def run_episode(method, condition="nominal", seed=0, a_max=4.0, gui=False, policy=None,
                record=False, outer=None, expert=None, beta=1.0):
    """Returns a dict of metrics (and the logged arrays if record=True).

    `expert`/`beta` are used by Stage 4 data collection (DAgger): the expert is queried at every
    outer step for a label, and with probability beta its action is the one actually flown.
    """
    cond = CONDITIONS[condition] if isinstance(condition, str) else condition
    gates, start = perturbed_course(seed)
    traj = Trajectory(gates, start, a_max=a_max)
    env, gate_ids = make_env(cond, start, gates, gui=gui)
    inner = InnerLoop()
    outer = outer or make_outer(method, inner.mass, policy, cond)
    estimator = None
    if cond.estimated_state:
        from estimation import Estimator
        estimator = Estimator(env, gates, seed=seed)

    dt = 1.0 / CTRL_FREQ
    outer_every = CTRL_FREQ // OUTER_FREQ
    n_steps = int((TAKEOFF_SEC + traj.duration + TIMEOUT_EXTRA) * CTRL_FREQ)
    ref = Referee(gates)
    rng = np.random.default_rng(1000 + seed)
    log = {k: [] for k in ["t", "pos", "est", "ref", "vel"]}
    labels = []
    compute = []
    crashed, crash_t = False, np.nan
    F, yaw = None, traj.yaw[0]
    p_prev, t_prev = None, None

    hover = _Hover()
    rpm = np.zeros(4)
    wall0 = time.time()
    for i in range(n_steps):
        obs, _, _, _, _ = env.step(rpm.reshape(1, 4))
        s_true = true_state(obs[0])
        t = i * dt - TAKEOFF_SEC

        c0 = time.perf_counter()
        s_ctrl = estimator.update(i * dt, s_true) if estimator else s_true
        if i % outer_every == 0:
            if t < 0:   # takeoff: hover at the first reference point (PID-style hold, not timed)
                F, yaw = hover.force(0.0, s_ctrl, traj, outer_every * dt)
            else:
                F, yaw = outer.force(t, s_ctrl, traj, outer_every * dt)
                if expert is not None:   # DAgger: label this state with the expert's action
                    a_prev = expert.a_est.copy()
                    F_exp, _ = expert.force(t, s_ctrl, traj, outer_every * dt)
                    labels.append((outer.last_features, F_exp / inner.mass - np.array([0, 0, 9.8])))
                    if rng.random() < beta:
                        F = F_exp
                    # Both learner and expert must remember the action that was ACTUALLY applied.
                    u_app = F / inner.mass - np.array([0, 0, 9.8])
                    expert.a_est = a_prev + (1 - np.exp(-outer_every * dt / expert.tau)) * (u_app - a_prev)
                    outer.last_u = u_app
                compute.append(time.perf_counter() - c0)
        rpm = inner.rpm(F, yaw, s_ctrl["quat"], dt)

        if t >= 0:
            if p_prev is not None:
                ref.update(t_prev, p_prev, t, s_true["pos"])
            p_prev, t_prev = s_true["pos"], t
            if record:
                log["t"].append(t)
                log["pos"].append(s_true["pos"])
                log["est"].append(s_ctrl["pos"])
                log["ref"].append(traj.sample(t)[0][0])
                log["vel"].append(s_true["vel"])
        if contact_crash(env, gate_ids, t):
            crashed, crash_t = True, t
            break
        if ref.done and t > ref.cross_times[-1] + 0.2:
            break
        if gui:
            sync(i, wall0, dt)
    env.close()

    pos = np.array(log["pos"]) if record else None
    out = {
        "method": method, "condition": cond.name, "seed": seed, "a_max": a_max,
        "planned_time": float(_planned_gate_time(traj, gates)),
        "lap_time": ref.lap_time() if not crashed else float("nan"),
        "gates_passed": ref.n_passed, "n_gates": len(gates),
        "crash": crashed, "crash_time": crash_t,
        "compute_ms_mean": 1000 * float(np.mean(compute)) if compute else float("nan"),
        "compute_ms_max": 1000 * float(np.max(compute)) if compute else float("nan"),
    }
    out["success"] = (out["gates_passed"] == len(gates)) and not crashed
    if record:
        refp = np.array(log["ref"])
        err = np.linalg.norm(pos - refp, axis=1)
        out.update(t=np.array(log["t"]), pos=pos, ref=refp, est=np.array(log["est"]),
                   vel=np.array(log["vel"]), err=err, gates=gates, traj=traj)
        out["err_mean"], out["err_max"] = float(err.mean()), float(err.max())
        # Path error: distance to the racing LINE (ignores being ahead/behind schedule).
        lap = np.array(log["t"]) <= (ref.cross_times[-1] if ref.cross_times else np.inf)
        dpath = _dist_to_path(pos[lap], traj.pos)
        out["path_err_mean"], out["path_err_max"] = float(dpath.mean()), float(dpath.max())
    if estimator is not None:
        out["n_fixes"], out["n_rejected"] = estimator.n_fixes, estimator.n_rejected
        if record:
            e = np.linalg.norm(out["est"] - out["pos"], axis=1)
            out["est_err_mean"], out["est_err_max"] = float(e.mean()), float(e.max())
            out["fix_log"] = estimator.fix_log
    if expert is not None:
        out["labels"] = labels
    return out


def _dist_to_path(pts, line, chunk=400):
    out = []
    for i in range(0, len(pts), chunk):
        d = np.linalg.norm(pts[i:i + chunk, None, :] - line[None, ::4, :], axis=2)
        out.append(d.min(axis=1))
    return np.concatenate(out) if out else np.zeros(1)


def _planned_gate_time(traj, gates):
    """Time at which the reference itself crosses the last gate (the plan's own lap time)."""
    g = gates[-1]
    d = (traj.pos - np.array(g.center)) @ g.normal
    idx = np.where((d[:-1] < 0) & (d[1:] >= 0))[0]
    return traj.t[idx[-1]] if len(idx) else np.nan


class _Hover(PIDOuter):
    def __init__(self):
        super().__init__(InnerLoop().mass)
        self.name = "hover"

    def force(self, t, state, traj, dt):
        r, _, _, yaw = (x[0] for x in traj.sample(0.0))
        e, ev = r - state["pos"], -state["vel"]
        self.integral = np.clip(self.integral + e * dt, -2.0, 2.0)
        self.integral[2] = np.clip(self.integral[2], -0.15, 0.15)
        return self.P * e + self.I * self.integral + self.D * ev + np.array([0, 0, self.mg]), yaw



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="PID")
    ap.add_argument("--condition", default="nominal")
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--a_max", default=4.0, type=float)
    ap.add_argument("--gui", default=False, type=str2bool)
    a = ap.parse_args()
    t0 = time.time()
    r = run_episode(a.method, a.condition, a.seed, a.a_max, gui=a.gui, record=True)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
           if not isinstance(v, (np.ndarray, list)) and k not in ("traj",)})
    print(f"wall time {time.time() - t0:.1f} s")
