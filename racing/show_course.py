"""Show the racecourse: the gates in the PyBullet window with a drone hovering at the start,
plus a saved picture of the layout (top-down and 3D).

Run from the repo root:
    python racing/show_course.py              # GUI
    python racing/show_course.py --gui false  # headless, just prints and saves the figure
"""
import argparse
import os
import time

import matplotlib
import numpy as np
import pybullet as p

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import str2bool, sync

from course import COURSE, START_POS, build_course, draw_course_debug

FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")


def gate_corners(gate):
    """The 4 corners of the opening (plus the first again, to close the square) in world coordinates."""
    h = gate.size / 2
    local = np.array([[0, -h, -h], [0, h, -h], [0, h, h], [0, -h, h], [0, -h, -h]])
    return np.array(gate.center) + local @ gate.rotation.T


def save_course_figure(path):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 5.5))

    # Top-down view: each gate is drawn as a line across its opening, with its normal arrow.
    ax = fig.add_subplot(1, 2, 1)
    for i, g in enumerate(COURSE):
        c = gate_corners(g)
        ax.plot(c[:2, 0], c[:2, 1], color="tab:green" if i == 0 else "tab:orange", lw=4)
        ax.arrow(g.center[0], g.center[1], 0.4 * g.normal[0], 0.4 * g.normal[1],
                 head_width=0.08, color="tab:blue")
        ax.annotate(f"G{i + 1}\nz={g.center[2]:.1f}", g.center[:2], textcoords="offset points",
                    xytext=(10, -25), fontsize=9)
    ax.plot(*START_POS[:2], "k^", ms=10, label="start")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Top-down view (blue = direction to fly through)")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend()

    # 3D view: the actual square openings.
    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    for i, g in enumerate(COURSE):
        c = gate_corners(g)
        ax3.plot(c[:, 0], c[:, 1], c[:, 2], color="tab:green" if i == 0 else "tab:orange", lw=3)
        ax3.text(*(np.array(g.center) + [0, 0, 0.4]), f"G{i + 1}")
    ax3.scatter(*START_POS, color="k", marker="^", s=60)
    ax3.set_xlabel("x (m)")
    ax3.set_ylabel("y (m)")
    ax3.set_zlabel("z (m)")
    ax3.set_zlim(0, 2)
    ax3.set_title("3D view")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(gui=True, duration_sec=8):
    if not gui:
        matplotlib.use("Agg")  # no window needed for the figure
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_path = os.path.join(FIG_DIR, "course.png")
    save_course_figure(fig_path)
    print(f"Saved course figure to {fig_path}")

    env = CtrlAviary(drone_model=DroneModel.CF2X,
                     num_drones=1,
                     initial_xyzs=np.array([START_POS]),
                     physics=Physics.PYB,
                     pyb_freq=240,
                     ctrl_freq=48,
                     gui=gui,
                     obstacles=False)  # no samurai/duck; our gates are the only obstacles
    client = env.getPyBulletClient()
    build_course(client)  # must come AFTER any env.reset(), which wipes the world
    if gui:
        draw_course_debug(client)
        p.resetDebugVisualizerCamera(cameraDistance=5.5, cameraYaw=-60, cameraPitch=-40,
                                     cameraTargetPosition=[1.6, 1.5, 0.6], physicsClientId=client)
    print(f"Bodies in the world: {p.getNumBodies(physicsClientId=client)} "
          f"(1 ground plane + 1 drone + {4 * len(COURSE)} gate bars)")

    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    hover_target = np.array([START_POS[0], START_POS[1], 0.5])
    action = np.zeros((1, 4))
    start = time.time()
    for i in range(int(duration_sec * env.CTRL_FREQ)):
        obs, _, _, _, _ = env.step(action)
        action[0, :], _, _ = ctrl.computeControlFromState(control_timestep=env.CTRL_TIMESTEP,
                                                          state=obs[0],
                                                          target_pos=hover_target)
        if gui:
            sync(i, start, env.CTRL_TIMESTEP)
    print(f"Drone position after {duration_sec} s of hovering: {np.round(obs[0][0:3], 3)} "
          f"(target {hover_target})")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show the racecourse")
    parser.add_argument("--gui", default=True, type=str2bool)
    parser.add_argument("--duration_sec", default=8, type=int)
    run(**vars(parser.parse_args()))
