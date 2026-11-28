"""The racecourse: gates as plain data, plus a builder that puts them into PyBullet.

Conventions
-----------
- World frame: x forward, y left, z up, meters (same as gym-pybullet-drones).
- A gate stands upright. Its `yaw` (radians) is the compass direction it faces:
  yaw = 0 faces +x, yaw = pi/2 faces +y.
- The gate's *normal* is the unit arrow (cos yaw, sin yaw, 0). The drone must
  fly through the opening in the direction of the normal.
- In gate-local coordinates: local x = normal, local y = across the opening
  (width), local z = up (height). The opening is `size` x `size` meters.
"""
from dataclasses import dataclass

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class Gate:
    center: tuple          # (x, y, z) of the opening's center, meters
    yaw: float             # facing direction, radians
    size: float = 0.5      # inner opening width = height, meters
    thickness: float = 0.05  # bar cross-section, meters

    @property
    def normal(self) -> np.ndarray:
        return np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])

    @property
    def rotation(self) -> np.ndarray:
        """3x3 matrix whose columns are the gate's local x, y, z axes in world coordinates."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s, 0.0],
                         [s,  c, 0.0],
                         [0.0, 0.0, 1.0]])


START_POS = (0.0, 0.0, 0.1)  # drone takes off from here, facing +x

# A closed loop about 4 m x 3 m. Each gate's yaw is roughly the average of the
# arrival and departure directions, so the drone flies through it "straight".
# G1->G3 climbs, G4->G5 drops, G6->G1 is the sharp turn.
COURSE = [
    Gate(center=(1.0, 0.0, 0.7), yaw=np.deg2rad(0)),
    Gate(center=(3.0, 0.5, 1.0), yaw=np.deg2rad(30)),
    Gate(center=(3.5, 2.0, 1.4), yaw=np.deg2rad(110)),
    Gate(center=(2.0, 3.0, 1.0), yaw=np.deg2rad(175)),
    Gate(center=(0.5, 2.5, 0.5), yaw=np.deg2rad(220)),
    Gate(center=(-0.3, 1.0, 0.8), yaw=np.deg2rad(285)),
]


def _bars(gate: Gate):
    """The 4 bars of a gate as (offset in gate-local frame, half-extents of the box)."""
    w, t = gate.size, gate.thickness
    edge = w / 2 + t / 2  # distance from the center to the middle of a bar
    horizontal = (t / 2, w / 2 + t, t / 2)  # top/bottom bars also cover the corners
    vertical = (t / 2, t / 2, w / 2)
    return [((0, 0,  edge), horizontal),   # top
            ((0, 0, -edge), horizontal),   # bottom
            ((0,  edge, 0), vertical),     # left
            ((0, -edge, 0), vertical)]     # right


def build_course(client: int, course=COURSE) -> list:
    """Add every gate to the PyBullet world; returns the created body ids.

    IMPORTANT: `env.reset()` calls p.resetSimulation, which deletes these bodies.
    Call this again after every reset.
    """
    body_ids = []
    for i, gate in enumerate(course):
        color = [0.1, 0.8, 0.2, 1] if i == 0 else [1.0, 0.5, 0.0, 1]  # first gate green
        quat = p.getQuaternionFromEuler([0, 0, gate.yaw])
        for offset, half_extents in _bars(gate):
            pos = np.array(gate.center) + gate.rotation @ np.array(offset)
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=client)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color,
                                      physicsClientId=client)
            body_ids.append(p.createMultiBody(baseMass=0,  # mass 0 = fixed in place
                                              baseCollisionShapeIndex=col,
                                              baseVisualShapeIndex=vis,
                                              basePosition=pos.tolist(),
                                              baseOrientation=quat,
                                              physicsClientId=client))
    return body_ids


def draw_course_debug(client: int, course=COURSE):
    """GUI-only helpers: a blue normal arrow and a number label for each gate."""
    for i, gate in enumerate(course):
        c = np.array(gate.center)
        p.addUserDebugLine(c, c + 0.4 * gate.normal, lineColorRGB=[0, 0, 1], lineWidth=3,
                           physicsClientId=client)
        p.addUserDebugText(f"G{i + 1}", c + np.array([0, 0, gate.size / 2 + 0.15]),
                           textColorRGB=[0, 0, 0], textSize=1.5, physicsClientId=client)
