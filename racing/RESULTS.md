# Drone Racing — Experiment Log

Every experiment gets an entry: what changed, the metrics, and what I learned.
Newest entries go at the bottom.

## Summary table

| # | Date | Stage | Planner | Controller | State source | Lap time (s) | Gate pass rate | Mean / max tracking error (m) |
|---|------|-------|---------|------------|--------------|--------------|----------------|-------------------------------|
| 0 | 2026-11-27 | 0 | — (library circle demo) | DSLPIDControl | true state | — | — | — |

---

## Entry 0 — Stage 0: setup and first flight (2026-11-27)

**What changed**
- Created a virtual environment at `.venv` (Python 3.13.7, Homebrew). The README tests with 3.12; 3.13 works so far.
- Installed PyBullet built from source (no prebuilt wheel exists for Python > 3.10) and the repo in editable mode (`pip install -e .`).
- Ran `gym_pybullet_drones/examples/pid.py`: 3 Crazyflie drones fly circles of radius 0.3 m, one lap per 10 s.

**Setup facts worth remembering**
- Drone: Crazyflie 2.x (`cf2x`), mass 0.027 kg, arm 0.0397 m, thrust-to-weight 2.25, so max thrust is about 0.6 N against a weight of 0.265 N.
- Physics runs at 240 Hz and control at 48 Hz, so each motor command is held for 5 physics steps.
- The default physics (`Physics.PYB`) has **no drag, ground effect or downwash**. That's a cleaner world than reality.
- State per drone is 20 numbers: position (3), quaternion (4), roll/pitch/yaw (3), velocity (3), angular velocity (3), last motor RPMs (4).

**Metrics**: none yet; this entry only confirms the setup works.

**What I learned**
- A quadrotor only pushes along its own body "up". To move sideways it must **tilt**, so position is controlled *through* orientation (it's underactuated: 4 motors, 6 ways to move).
- `DSLPIDControl` is a **cascade**: the outer PID turns position error into a desired force arrow (which sets the target tilt and total thrust); the inner PID turns tilt error into torques, and a mixer turns thrust and torques into 4 motor speeds.
- The `+ GRAVITY` term holds the weight up. While tilted, total thrust must *rise* (thrust × cos(tilt) = weight) or the drone sinks.
- Braking comes from the D term: with a target velocity of 0, moving toward the target makes the velocity error push backwards, so the drone tips back to slow down.
- Correction to my first answer: for a 1 m jump the inner loop does **not** stay idle. It tips the drone toward the target, holds the tilt, tips it back to brake, then levels out.
