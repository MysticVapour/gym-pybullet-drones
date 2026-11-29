"""Racing simulator wrapper: motor lag, test conditions, seeded course perturbations, and the referee.

Every controller is scored by the same code here, so the benchmark is fair.
"""
from dataclasses import dataclass, replace

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from course import COURSE, START_POS, build_course

PYB_FREQ = 240     # physics steps per second
CTRL_FREQ = 240    # env.step() rate = inner (attitude) loop rate
OUTER_FREQ = 48    # outer loop rate (PID position loop / MPC / network)
MOTOR_TAU_CF2 = 0.072  # Crazyflie motor time constant estimate, arXiv 2404.07837


class RacingAviary(CtrlAviary):
    """CtrlAviary + first-order motor lag.

    The library applies commanded RPMs instantly. Real motors need time to spin up:
        d(rpm_actual)/dt = (rpm_cmd - rpm_actual) / tau
    We filter the command once per physics sub-step and feed the *filtered* RPM to
    the library's force functions (thrust/torque, ground effect, drag).
    """

    def __init__(self, motor_tau=0.0, **kwargs):
        self.motor_tau = motor_tau
        self._rpm_actual = None
        super().__init__(**kwargs)

    def reset(self, seed=None, options=None):
        self._rpm_actual = None
        return super().reset(seed=seed, options=options)

    def _lagged(self, rpm_cmd, nth):
        if self._rpm_actual is None:
            self._rpm_actual = np.tile(np.asarray(rpm_cmd, dtype=float), (self.NUM_DRONES, 1))
        if self.motor_tau > 0:
            alpha = 1.0 - np.exp(-self.PYB_TIMESTEP / self.motor_tau)   # exact discretization
            self._rpm_actual[nth] += alpha * (np.asarray(rpm_cmd) - self._rpm_actual[nth])
        else:
            self._rpm_actual[nth] = rpm_cmd
        return self._rpm_actual[nth].copy()

    # The step loop always calls _physics first in each sub-step, so the filter updates there.
    def _physics(self, rpm, nth_drone):
        super()._physics(self._lagged(rpm, nth_drone), nth_drone)

    def _groundEffect(self, rpm, nth_drone):
        super()._groundEffect(self._rpm_actual[nth_drone], nth_drone)

    def _drag(self, rpm, nth_drone):
        super()._drag(self._rpm_actual[nth_drone], nth_drone)


@dataclass(frozen=True)
class Condition:
    name: str
    physics: Physics = Physics.PYB
    motor_tau: float = 0.0
    estimated_state: bool = False   # True = controller sees a Kalman-filter estimate (Stage 3)


CONDITIONS = {
    "nominal": Condition("nominal"),
    "aero": Condition("aero", physics=Physics.PYB_GND_DRAG_DW),
    "motor_lag": Condition("motor_lag", motor_tau=MOTOR_TAU_CF2),
    "estimated": Condition("estimated", estimated_state=True),
    "all": Condition("all", physics=Physics.PYB_GND_DRAG_DW, motor_tau=MOTOR_TAU_CF2,
                     estimated_state=True),
}


def perturbed_course(seed, xy=0.15, z=0.10, yaw_deg=10.0):
    """Seed 0 = the nominal course. Other seeds move every gate a little (uniform noise)."""
    if seed == 0:
        return list(COURSE), np.array(START_POS)
    rng = np.random.default_rng(seed)
    gates = []
    for g in COURSE:
        c = np.array(g.center) + rng.uniform([-xy, -xy, -z], [xy, xy, z])
        gates.append(replace(g, center=tuple(c), yaw=g.yaw + np.deg2rad(rng.uniform(-yaw_deg, yaw_deg))))
    start = np.array(START_POS) + np.append(rng.uniform(-0.05, 0.05, 2), 0.0)
    return gates, start


def make_env(condition: Condition, start, gates, gui=False):
    env = RacingAviary(motor_tau=condition.motor_tau, drone_model=DroneModel.CF2X, num_drones=1,
                       initial_xyzs=np.array([start]), physics=condition.physics,
                       pyb_freq=PYB_FREQ, ctrl_freq=CTRL_FREQ, gui=gui, obstacles=False)
    gate_ids = build_course(env.getPyBulletClient(), gates)   # after the reset done in __init__
    return env, set(gate_ids)


class Referee:
    """Gate passes, lap time and crashes.

    Gate pass rule: between two consecutive samples the drone crosses the plane of the NEXT
    gate in the normal's direction, and the crossing point is inside the opening.
    Crossing the plane outside the opening (within 1.5 m of the centre) counts as a miss and
    the referee moves on to the following gate.
    """

    def __init__(self, gates):
        self.gates = gates
        self.next = 0
        self.passed = []        # bool per gate, in order
        self.cross_times = []
        self.done = False

    def update(self, t_prev, p_prev, t, p_now):
        if self.next >= len(self.gates):
            return
        g = self.gates[self.next]
        c, n = np.array(g.center), g.normal
        d0, d1 = (p_prev - c) @ n, (p_now - c) @ n
        if d0 < 0 <= d1:
            frac = d0 / (d0 - d1)
            x = p_prev + frac * (p_now - p_prev)
            local = g.rotation.T @ (x - c)          # (along normal, across, up)
            if max(abs(local[1]), abs(local[2])) > 1.5:
                return                              # crossing the infinite plane far away: ignore
            ok = abs(local[1]) <= g.size / 2 and abs(local[2]) <= g.size / 2
            self.passed.append(bool(ok))
            self.cross_times.append(t_prev + frac * (t - t_prev))
            self.next += 1
            if self.next == len(self.gates):
                self.done = True

    @property
    def n_passed(self):
        return int(sum(self.passed))

    def lap_time(self):
        """Time of the last gate crossing if every gate was passed cleanly, else NaN (DNF)."""
        if len(self.passed) == len(self.gates) and all(self.passed):
            return self.cross_times[-1]
        return float("nan")


def contact_crash(env, gate_ids, t):
    """Touching a gate bar at any time, or the ground once the lap clock has started."""
    client, drone = env.getPyBulletClient(), env.DRONE_IDS[0]
    for c in p.getContactPoints(bodyA=drone, physicsClientId=client):
        if c[2] in gate_ids or (c[2] == env.PLANE_ID and t > 0):
            return True
    return False
