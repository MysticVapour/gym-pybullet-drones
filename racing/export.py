"""Collect everything the brief shows into brief/data.json (+ a camera image).

    python racing/export.py
"""
import base64
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import cell  # noqa: E402
from experiments import best_a, common_levels, load  # noqa: E402

OUT = os.path.join(HERE, "brief")
METHODS = ["PID", "MPC", "NN"]
CONDS = ["nominal", "aero", "motor_lag", "estimated", "all"]


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def summarize(c):
    return {k: r3(c[k]) for k in ["success", "lap", "lap_sd", "gates", "path_err", "cpu", "crash", "n"]}


def tables():
    sweep = load("sweep")
    out = {"sweep": {}, "best": {}, "robust": {}, "lag": {}, "reid": {}}
    for m in METHODS:
        rows = [r for r in sweep if r["method"] == m]
        out["sweep"][m] = {str(a): summarize(cell([r for r in rows if r["a_max"] == a]))
                           for a in sorted({r["a_max"] for r in rows})}
        out["best"][m] = best_a(m, sweep)
    rows = load("robust") + load("estimated")
    for m in METHODS:
        out["robust"][m] = {}
        for a in common_levels():
            out["robust"][m][str(a)] = {
                c: summarize(cell(sel)) for c in CONDS
                if (sel := [r for r in rows if r["method"] == m and r["a_max"] == a and r["condition"] == c])}
    rows = load("lag")
    for m in METHODS:
        out["lag"][m] = {}
        for a in sorted({r["a_max"] for r in rows if r["method"] == m}):
            out["lag"][m][str(a)] = {str(tau): summarize(cell(sel)) for tau in [0.0, 0.03, 0.072, 0.12]
                                     if (sel := [r for r in rows if r["method"] == m and r["a_max"] == a
                                                 and r["motor_tau"] == tau])}
    rows = load("reid")
    for m in ["MPC", "MPC-ID"]:
        out["reid"][m] = {}
        for a in sorted({r["a_max"] for r in rows if r["method"] == m}):
            out["reid"][m][str(a)] = {c: summarize(cell(sel)) for c in ["nominal", "motor_lag"]
                                      if (sel := [r for r in rows if r["method"] == m and r["a_max"] == a
                                                  and r["condition"] == c])}
    out["train"] = json.load(open(os.path.join(HERE, "logs", "train_log.json")))
    return out


def flights():
    from bench import run_episode
    from learned import load_policy
    from show_course import gate_corners
    policy = load_policy()
    out = {"a_max": 4.0, "seed": 0, "runs": {}}
    for m in METHODS:
        r = run_episode(m, "nominal", 0, 4.0, record=True, policy=policy if m == "NN" else None)
        k = max(1, len(r["pos"]) // 400)
        out["runs"][m] = {"xy": np.round(r["pos"][::k, :2], 3).tolist(), "success": bool(r["success"]),
                          "lap": r3(r["lap_time"]), "crash": bool(r["crash"]),
                          "gates": r["gates_passed"], "path_err": r3(100 * r["path_err_mean"])}
        if m == "MPC":
            gates, traj = r["gates"], r["traj"]
    out["ref"] = np.round(traj.pos[::20, :2], 3).tolist()
    out["gates"] = [np.round(gate_corners(g)[:2, :2], 3).tolist() for g in gates]
    out["centers"] = [np.round(g.center, 2).tolist() for g in gates]
    # Estimation trace: MPC flying on the estimate (seed 0, a_max 4)
    r = run_episode("MPC", "estimated", 0, 4.0, record=True)
    e = np.linalg.norm(r["est"] - r["pos"], axis=1)
    k = max(1, len(e) // 300)
    out["estimation"] = {"t": np.round(r["t"][::k], 3).tolist(), "err_cm": np.round(100 * e[::k], 2).tolist(),
                         "fix_t": [round(f[0], 3) for f in r["fix_log"]],
                         "fix_err_cm": [round(100 * f[2], 2) for f in r["fix_log"]],
                         "success": bool(r["success"]), "lap": r3(r["lap_time"]),
                         "n_fixes": r["n_fixes"], "n_rejected": r["n_rejected"]}
    return out


def compute_bench():
    """Compute per outer-loop decision, measured one method at a time in a single process
    (the parallel experiment runs share the CPU, so their timings are noisy)."""
    from bench import run_episode
    from learned import load_policy
    policy = load_policy()
    out = {}
    for m in METHODS:
        runs = [run_episode(m, "nominal", s, 3.0, policy=policy if m == "NN" else None) for s in range(3)]
        est = [run_episode(m, "estimated", s, 3.0, policy=policy if m == "NN" else None) for s in range(3)]
        out[m] = {"ms": r3(np.mean([r["compute_ms_mean"] for r in runs])),
                  "ms_max": r3(np.max([r["compute_ms_max"] for r in runs])),
                  "ms_with_estimator": r3(np.mean([r["compute_ms_mean"] for r in est]))}
    return out


def camera_png():
    """One real camera frame from the drone's point of view, with detected corners drawn."""
    from estimation import GimbalCamera, detect_quads
    from sim import CONDITIONS, make_env, perturbed_course
    gates, start = perturbed_course(0)
    env, _ = make_env(CONDITIONS["nominal"], start, gates)
    cam = GimbalCamera(env.getPyBulletClient())
    pos = np.array([2.2, 0.2, 0.9])
    d = np.array(gates[1].center) - pos
    img, _ = cam.capture(pos, np.arctan2(d[1], d[0]))
    env.close()
    big = cv2.resize(img, (img.shape[1] * 4, img.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    for q in detect_quads(img):
        pts = (q * 4 + 2).astype(int)
        cv2.polylines(big, [pts.reshape(-1, 1, 2)], True, (220, 20, 60), 2)
        for x, y in pts:
            cv2.circle(big, (int(x), int(y)), 6, (220, 20, 60), -1)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    data = tables()
    data["flights"] = flights()
    data["compute"] = compute_bench()
    data["camera"] = camera_png()
    with open(os.path.join(OUT, "data.json"), "w") as f:
        json.dump(data, f)
    print("wrote", os.path.join(OUT, "data.json"), os.path.getsize(os.path.join(OUT, "data.json")) // 1024, "KB")
