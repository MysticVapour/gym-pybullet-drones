"""Run benchmark experiment groups in parallel and append results to logs/results.jsonl.

    python racing/experiments.py sweep          # E1: aggressiveness sweep, nominal, 5 seeds
    python racing/experiments.py robust         # E2: conditions at common + best a_max
    python racing/experiments.py lag            # E3: motor time-constant sweep
    python racing/experiments.py estimated      # E4: noisy state estimate (Stage 3)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker process
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "logs", "results.jsonl")
SEEDS = list(range(10))
A_COMMON = 3.0
SWEEP = {"PID": [1, 1.5, 2, 2.5, 3, 3.5, 4], "MPC": [2, 3, 4, 5, 6, 7, 8, 10], "NN": [2, 3, 4, 5, 6, 7, 8, 10]}


def _job(spec):
    sys.path.insert(0, HERE)
    from bench import run_episode
    from sim import CONDITIONS, Condition
    if "motor_tau" in spec:
        cond = Condition(f"lag_{spec['motor_tau']:g}", motor_tau=spec["motor_tau"])
    else:
        cond = CONDITIONS[spec["condition"]]
    policy = None
    if spec["method"] == "NN":
        from learned import load_policy
        policy = load_policy()
    t0 = time.time()
    r = run_episode(spec["method"], cond, spec["seed"], spec["a_max"], record=True, policy=policy)
    keep = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()
            if isinstance(v, (int, float, bool, str, np.floating, np.integer, np.bool_))}
    keep = {k: (bool(v) if isinstance(v, np.bool_) else int(v) if isinstance(v, np.integer) else v)
            for k, v in keep.items()}
    keep.update(group=spec["group"], wall_s=time.time() - t0)
    if "motor_tau" in spec:
        keep["motor_tau"] = spec["motor_tau"]
    return keep


def run(specs, workers=8):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    t0 = time.time()
    with Pool(workers) as pool, open(LOG, "a") as f:
        for i, r in enumerate(pool.imap_unordered(_job, specs)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i+1}/{len(specs)}] {r['group']} {r['method']} {r['condition']} a={r['a_max']} "
                  f"seed={r['seed']} success={r['success']} lap={r['lap_time']:.2f}", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


def load(group=None):
    if not os.path.exists(LOG):
        return []
    rows = [json.loads(l) for l in open(LOG)]
    return [r for r in rows if group is None or r["group"] == group]


def best_a(method, rows=None):
    """Largest a_max at which EVERY seed succeeded in the nominal sweep."""
    rows = rows if rows is not None else load("sweep")
    ok = {}
    for r in rows:
        if r["method"] == method:
            ok.setdefault(r["a_max"], []).append(r["success"])
    good = [a for a, s in ok.items() if all(s) and len(s) == len(SEEDS)]
    return max(good) if good else None


def common_levels():
    """Every method is tested at A_COMMON and at EVERY method's best level, so comparisons are like
    for like."""
    return sorted({A_COMMON} | {best_a(m) for m in ["PID", "MPC", "NN"]} - {None})


def specs_for(group, methods):
    specs = []
    if group == "sweep":
        for m in methods:
            specs += [dict(group=group, method=m, condition="nominal", a_max=a, seed=s)
                      for a in SWEEP[m] for s in SEEDS]
    elif group in ("robust", "estimated"):
        conds = ["nominal", "aero", "motor_lag"] if group == "robust" else ["estimated", "all"]
        for m in methods:
            for a in common_levels():
                specs += [dict(group=group, method=m, condition=c, a_max=a, seed=s)
                          for c in conds for s in SEEDS]
    elif group == "reid":
        specs += [dict(group=group, method="MPC-ID", condition=c, a_max=a, seed=s)
                  for c in ["nominal", "motor_lag"] for a in [3.0, 4.0, 5.0] for s in SEEDS]
        specs += [dict(group=group, method="MPC", condition=c, a_max=5.0, seed=s)
                  for c in ["nominal", "motor_lag"] for s in SEEDS]
    elif group == "lag":
        for m in methods:
            for a in common_levels():
                specs += [dict(group=group, method=m, condition="lag", motor_tau=tau, a_max=a, seed=s)
                          for tau in [0.0, 0.03, 0.072, 0.12] for s in SEEDS]
    return specs


def drop(group, methods):
    """Remove earlier rows of this group/methods so a rerun replaces them."""
    if not os.path.exists(LOG):
        return
    rows = [json.loads(l) for l in open(LOG)]
    keep = [r for r in rows if not (r["group"] == group and r["method"] in methods)]
    with open(LOG, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in keep)


if __name__ == "__main__":
    group = sys.argv[1]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["PID", "MPC"]
    drop(group, methods)
    run(specs_for(group, methods))
