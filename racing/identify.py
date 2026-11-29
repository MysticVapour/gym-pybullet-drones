"""System identification for the MPC: fit the first-order lag between commanded and achieved
acceleration (per axis) from one flight.

The MPC's model says  a' = (u - a) / tau.  We fly a lap, record the commanded u and the achieved
acceleration (finite difference of velocity), and pick the tau that best explains the data.

    python racing/identify.py --condition motor_lag
"""
import argparse

import numpy as np

import controllers
from bench import run_episode
from sim import CONDITIONS


def identify_lag(condition="nominal", a_max=3.0, seed=0, taus=np.arange(0.02, 0.41, 0.01)):
    cmd = []
    orig = controllers.MPCOuter.force

    def spy(self, t, state, traj, dt):
        F, y = orig(self, t, state, traj, dt)
        cmd.append((t, F / self.mass - np.array([0, 0, controllers.G])))
        return F, y

    controllers.MPCOuter.force = spy
    try:
        r = run_episode("MPC", condition, seed, a_max, record=True)
    finally:
        controllers.MPCOuter.force = orig
    t, acc = r["t"], np.gradient(r["vel"], r["t"], axis=0)
    tc, uc = np.array([c[0] for c in cmd]), np.array([c[1] for c in cmd])
    u = np.array([np.interp(t, tc, uc[:, j]) for j in range(3)]).T
    m = t < r["planned_time"]
    dt = t[1] - t[0]
    best = []
    for axes in ([0, 1], [2]):
        errs = []
        for tau in taus:
            f = np.zeros_like(u)
            al = 1 - np.exp(-dt / tau)
            for i in range(1, len(f)):
                f[i] = f[i - 1] + al * (u[i - 1] - f[i - 1])
            errs.append(np.sqrt(((acc - f)[m][:, axes] ** 2).mean()))
        best.append(float(taus[int(np.argmin(errs))]))
    tau_xy, tau_z = best
    return (tau_xy, tau_xy, tau_z)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="nominal")
    a = ap.parse_args()
    print(a.condition, "fitted tau (x, y, z):", identify_lag(CONDITIONS[a.condition]))
