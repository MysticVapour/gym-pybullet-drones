"""Summary tables from logs/results.jsonl (the brief's charts come from export.py).

    python racing/analyze.py
"""
import os

import numpy as np

from experiments import best_a, load

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ["PID", "MPC", "MPC-ID", "NN"]


def cell(rows):
    """Aggregate a list of episodes: success rate, lap time over successes, gates, path error."""
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    laps = np.array([r["lap_time"] for r in ok])
    return dict(n=n, success=len(ok) / n if n else np.nan,
                lap=laps.mean() if len(laps) else np.nan, lap_sd=laps.std() if len(laps) else np.nan,
                gates=np.mean([r["gates_passed"] / r["n_gates"] for r in rows]) if n else np.nan,
                crash=np.mean([r["crash"] for r in rows]) if n else np.nan,
                path_err=100 * np.nanmean([r.get("path_err_mean", np.nan) for r in rows]) if n else np.nan,
                cpu=np.nanmean([r["compute_ms_mean"] for r in rows]) if n else np.nan)


def fmt(c):
    lap = f"{c['lap']:.2f}±{c['lap_sd']:.2f}" if not np.isnan(c["lap"]) else "DNF"
    return (f"success {100*c['success']:3.0f}% | lap {lap:>10} s | gates {100*c['gates']:3.0f}% | "
            f"path err {c['path_err']:4.1f} cm | cpu {c['cpu']:.2f} ms  (n={c['n']})")


def tables(methods=METHODS):
    sweep = load("sweep")
    print("== E1: aggressiveness sweep, nominal physics, perturbed courses ==")
    for m in methods:
        rows_m = [r for r in sweep if r["method"] == m]
        if not rows_m:
            continue
        for a in sorted({r["a_max"] for r in rows_m}):
            print(f"{m:3s} a_max={a:>4}: " + fmt(cell([r for r in rows_m if r["a_max"] == a])))
        print(f"{m} best a_max (all seeds succeed): {best_a(m, sweep)}\n")

    for group, key, values in [("robust", "condition", ["nominal", "aero", "motor_lag"]),
                               ("lag", "motor_tau", [0.0, 0.03, 0.072, 0.12]),
                               ("reid", "condition", ["nominal", "motor_lag"]),
                               ("estimated", "condition", ["estimated", "all"])]:
        rows = load(group)
        if not rows:
            continue
        print(f"== {group} ==")
        for m in methods:
            for a in sorted({r["a_max"] for r in rows if r["method"] == m}):
                for v in values:
                    sel = [r for r in rows if r["method"] == m and r["a_max"] == a and r.get(key) == v]
                    if sel:
                        print(f"{m:3s} a_max={a:>4} {key}={v!s:>9}: " + fmt(cell(sel)))
        print()


if __name__ == "__main__":
    tables()
