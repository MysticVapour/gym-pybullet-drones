"""Stage 2a: a time-optimal speed profile along the spline path (a "racing line" timetable).

Idea: total acceleration is limited to a_max (the drone can only tilt so far).
  - In a turn of curvature k, holding speed v needs sideways acceleration v^2 * k,
    so v <= sqrt(a_max / k).
  - Whatever is left over, sqrt(a_max^2 - (v^2 k)^2), can speed up or slow down.
A forward pass limits how fast we can accelerate, a backward pass limits how late we can brake.
The result is the fastest speed profile on this *fixed* path that respects a_max.
"""
import numpy as np

from path import SplinePath, make_waypoints

RUNOUT = 3.0   # path keeps going 3 m past the last gate so the drone need not brake before it


class Trajectory:
    """Time-parameterised reference: sample(t) -> pos, vel, acc (world frame), yaw."""

    def __init__(self, gates, start, a_max=4.0, v_max=8.0, ds=0.01):
        self.a_max, self.v_max = a_max, v_max
        path = SplinePath(make_waypoints(gates, start, runout=RUNOUT))
        # Dense resample by true arc length.
        u = np.linspace(0, path.length_param, 20000)
        pts = path.pos(u)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        s = np.arange(0, arc[-1], ds)
        u_s = np.interp(s, arc, u)
        kappa = np.maximum(path.curvature(u_s), 1e-6)

        # 1) curvature limit, 2) forward pass (acceleration), 3) backward pass (braking).
        v = np.minimum(v_max, np.sqrt(a_max / kappa))
        v[0] = v[-1] = 0.0
        for i in range(len(s) - 1):
            a_long = np.sqrt(max(a_max**2 - (v[i]**2 * kappa[i])**2, 0.0))
            v[i + 1] = min(v[i + 1], np.sqrt(v[i]**2 + 2 * a_long * ds))
        for i in range(len(s) - 1, 0, -1):
            a_long = np.sqrt(max(a_max**2 - (v[i]**2 * kappa[i])**2, 0.0))
            v[i - 1] = min(v[i - 1], np.sqrt(v[i]**2 + 2 * a_long * ds))

        # Time at each arc-length sample: dt = ds / average speed.
        v_mid = np.maximum((v[:-1] + v[1:]) / 2, 1e-3)
        t_s = np.concatenate([[0.0], np.cumsum(ds / v_mid)])

        # Resample everything on a uniform time grid and differentiate numerically.
        self.dt = 0.005
        self.t = np.arange(0, t_s[-1], self.dt)
        s_t = np.interp(self.t, t_s, s)
        self.pos = path.pos(np.interp(s_t, arc, u))
        self.vel = np.gradient(self.pos, self.dt, axis=0)
        self.acc = np.gradient(self.vel, self.dt, axis=0)
        tangent = path.d1(np.interp(s_t, arc, u))
        self.yaw = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        self.duration = self.t[-1]
        self.s, self.v_profile, self.kappa = s, v, kappa   # kept for plotting

    def sample(self, t):
        """Reference at time(s) t. Before 0: the first point, after the end: the last point."""
        t = np.clip(np.atleast_1d(t), 0, self.duration)
        idx = np.clip(np.round(t / self.dt).astype(int), 0, len(self.t) - 1)
        return self.pos[idx], self.vel[idx], self.acc[idx], self.yaw[idx]
