"""A smooth (C2) geometric path through the gates, built from a cubic spline.

This is *geometry only*: where to fly, not how fast. Timing comes in Stage 1 step 3.

Run from the repo root to check the path and save a figure:
    python racing/path.py
"""
import os

import numpy as np
from scipy.interpolate import CubicSpline

from course import COURSE, START_POS

HOVER_HEIGHT = 0.5     # take off to here before the lap starts
APPROACH = 0.25        # waypoints this far before/after each gate center, along its normal
FINISH_RUNOUT = 0.5    # keep flying this far past the last gate


def make_waypoints(course=COURSE, start=START_POS, runout=FINISH_RUNOUT):
    """Hover point, then (before, center, after) for every gate, then a finish point."""
    pts = [np.array([start[0], start[1], HOVER_HEIGHT])]
    for g in course:
        c = np.array(g.center)
        pts += [c - APPROACH * g.normal, c, c + APPROACH * g.normal]
    pts.append(np.array(course[-1].center) + runout * course[-1].normal)
    return np.array(pts)


class SplinePath:
    """position(s), velocity(s), acceleration(s) as functions of the path parameter s (about meters)."""

    def __init__(self, waypoints):
        self.waypoints = waypoints
        # Parameter = cumulative straight-line distance between waypoints ("chord length").
        seg = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        self.s_knots = np.concatenate([[0.0], np.cumsum(seg)])
        # One cubic per segment, with position/1st/2nd derivatives matching at every knot => C2.
        # 'natural' = zero second derivative at the two ends.
        self.spline = CubicSpline(self.s_knots, waypoints, bc_type="natural")
        self.length_param = self.s_knots[-1]

    def pos(self, s):
        return self.spline(s)

    def d1(self, s):
        return self.spline(s, 1)

    def d2(self, s):
        return self.spline(s, 2)

    def curvature(self, s):
        """kappa = |r' x r''| / |r'|^3  (1 / radius of the best-fitting circle), per meter."""
        r1, r2 = np.atleast_2d(self.d1(s)), np.atleast_2d(self.d2(s))
        return np.linalg.norm(np.cross(r1, r2), axis=1) / np.linalg.norm(r1, axis=1) ** 3

    def arc_length(self, n=5000):
        """True length along the curve (the parameter s is only approximately meters)."""
        pts = self.pos(np.linspace(0, self.length_param, n))
        return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

    def gate_s(self, course=COURSE):
        """Parameter value at each gate center (the middle waypoint of each gate's triple)."""
        return np.array([self.s_knots[1 + 3 * i + 1] for i in range(len(course))])


def check_path(path, course=COURSE):
    """Numbers that tell us whether the path is sane. Returns a dict and prints a summary."""
    s = np.linspace(0, path.length_param, 4000)
    kappa = path.curvature(s)
    pts = path.pos(s)
    angles = []
    for g, sg in zip(course, path.gate_s(course)):
        t = path.d1(sg)
        t = t / np.linalg.norm(t)
        angles.append(np.degrees(np.arccos(np.clip(t @ g.normal, -1, 1))))
    # Smoothness check: the biggest jump in curvature between neighbouring samples (C2 => small).
    jump = np.max(np.abs(np.diff(kappa)))
    stats = {
        "arc_length_m": path.arc_length(),
        "max_curvature_per_m": float(kappa.max()),
        "min_turn_radius_m": float(1 / kappa.max()),
        "max_curvature_step": float(jump),
        "max_gate_crossing_angle_deg": float(max(angles)),
        "min_height_m": float(pts[:, 2].min()),
    }
    for k, v in stats.items():
        print(f"  {k:30s} {v:8.3f}")
    print("  crossing angle per gate (deg): " + ", ".join(f"G{i+1}={a:.1f}" for i, a in enumerate(angles)))
    return stats


def save_path_figure(path, fig_path, course=COURSE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from show_course import gate_corners

    s = np.linspace(0, path.length_param, 2000)
    pts = path.pos(s)
    kappa = path.curvature(s)
    gs = path.gate_s(course)

    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(2, 2, 1)
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=kappa, s=4, cmap="viridis")
    fig.colorbar(sc, ax=ax, label="curvature (1/m)")
    ax.plot(path.waypoints[:, 0], path.waypoints[:, 1], "k.", ms=5, label="waypoints")
    for i, g in enumerate(course):
        c = gate_corners(g)
        ax.plot(c[:2, 0], c[:2, 1], color="tab:orange", lw=4)
        ax.annotate(f"G{i+1}", g.center[:2], xytext=(8, 8), textcoords="offset points")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Top-down: spline path coloured by curvature")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    ax3 = fig.add_subplot(2, 2, 2, projection="3d")
    ax3.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="tab:blue")
    for g in course:
        c = gate_corners(g)
        ax3.plot(c[:, 0], c[:, 1], c[:, 2], color="tab:orange", lw=2)
    ax3.set_zlim(0, 2)
    ax3.set_title("3D")

    ax = fig.add_subplot(2, 2, 3)
    ax.plot(s, kappa)
    for i, sg in enumerate(gs):
        ax.axvline(sg, color="tab:orange", ls="--", lw=1)
        ax.text(sg, ax.get_ylim()[1] * 0.92, f"G{i+1}", ha="center")
    ax.set_xlabel("s, distance along path (m)")
    ax.set_ylabel("curvature (1/m)")
    ax.set_title("Curvature: continuous, no jumps = C2 smooth")
    ax.grid(True)

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(s, pts[:, 2])
    for i, (g, sg) in enumerate(zip(course, gs)):
        ax.plot(sg, g.center[2], "o", color="tab:orange")
    ax.set_xlabel("s, distance along path (m)")
    ax.set_ylabel("height z (m)")
    ax.set_title("Height profile (dots = gate centres)")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    path = SplinePath(make_waypoints())
    print(f"{len(path.waypoints)} waypoints, parameter length {path.length_param:.2f}")
    check_path(path)
    out = os.path.join(os.path.dirname(__file__), "figures", "path.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_path_figure(path, out)
    print(f"Saved {out}")
