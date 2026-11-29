window.CONTENT = {
findings: [
  "<strong>Look-ahead control finishes laps 21–30% faster than PID with the same reliability.</strong> Taking each method's most aggressive setting that finished all 10 courses: PID laps in 7.05 s (a_max 2.5), MPC in 5.54 s (a_max 4), the learned flier in 4.95 s (a_max 5). At a_max 5 the network finished 10 of 10 courses and MPC 8 of 10; with 10 courses that gap is within noise, so treat the two as tied.",
  "<strong>A small network copied the MPC from about 82,000 examples in 8 minutes on a laptop, and runs about 33 times faster.</strong> It needs 0.08 ms per decision against 2.5 ms for the MPC and 0.02 ms for PID. All three fit easily inside the 20.8 ms budget at 48 Hz.",
  "<strong>Aerodynamics barely matter on this course.</strong> Ground effect, drag and downwash added at most about 2.5 cm of path error and cost no completed laps at any method's best setting.",
  "<strong>Motor lag is the imperfection that decides the race.</strong> With the Crazyflie's measured 72 ms motor time constant, MPC and the network still finish every course at a_max 2.5, drop to 80% at a_max 4 and to 0% at a_max 5. PID falls to 20% at a_max 3. At 120 ms every method fails, because the simulator's shared attitude controller goes unstable between 0.10 and 0.11 s even while hovering. That leaves only about 40% margin over the real drone.",
  "<strong>Refitting the MPC's model under motor lag helps only a little.</strong> Success at a_max 3 rose from 90% to 100% and at a_max 5 from 0% to 20%; at a_max 4 it stayed at 80%. The bottleneck is the attitude loop all methods share, not the outer controller's model.",
  "<strong>Camera-based position works well enough to race on.</strong> Gate detection plus an IMU Kalman filter tracks position to about 2–3 cm. Flying on that estimate cost MPC and the network 1–2 cm of extra path error and almost no laps (network 100%, MPC 90% at a_max 5). Matching each detection only against the next two gates was essential: before that, 2 of 10 courses lost track and crashed.",
  "<strong>When every imperfection is stacked, the network falls behind its teacher.</strong> At a_max 4 with aero, motor lag and estimation together, MPC finishes 90% of courses, the network 40% and PID none. At a_max 3 MPC and the network both finish all 10. The network was trained on clean physics only, and stacked imperfections push it into states it never saw.",
  "<strong>Two problems turned up in the simulator's controller.</strong> Its attitude loop differentiates yaw without wrapping at ±180°, which produces a false 1,500 rad/s spin (fixed in our wrapper; a candidate pull request). And asking it to turn the nose along the path halved MPC's usable aggressiveness, for a reason we could not pin down, so all flights hold a fixed heading."
],
stages: [
  {title: "Stage 0 · What the simulator models",
   concepts: [
     "<strong>Rigid body.</strong> The drone is one solid object: 27 g, four propellers. Its state is position, velocity, orientation and spin rate.",
     "<strong>Thrust only points up the body.</strong> Each propeller pushes along the drone's own z axis with force k<sub>F</sub>·rpm². To move sideways the drone has to tilt. Position is controlled through orientation.",
     "<strong>Cascade control.</strong> An outer loop turns position error into a desired force arrow; an inner loop rotates the body to point along it and sets the motor speeds."],
   code: [["controllers.py:52", "z_ax = F / np.linalg.norm(F): the body's up axis is told to point along the desired force."]],
   questions: ["The drone hovers and the target jumps 1 m forward. Which loop acts first, and what does it do?",
               "Why must total thrust rise while the drone is tilted and holding height?"]},
  {title: "Stage 1 · Course, path and the PID baseline",
   concepts: [
     "<strong>Smooth means C2.</strong> A cubic spline joins the gates with no jumps in position, velocity or acceleration. Acceleration comes from tilt, and tilt cannot change instantly.",
     "<strong>Path versus trajectory.</strong> A path is a shape; a trajectory adds a timetable. The controller needs to know where to be at each moment.",
     "<strong>Feedforward.</strong> Telling the PID the expected velocity, not just the target position, cut tracking error about 11 times.",
     "<strong>Referee.</strong> A gate counts when the drone crosses its plane inside the 0.5 m opening, in the right direction."],
   code: [["controllers.py:83", "The PID law: F = P·e + I·∫e + D·ė + m·g. It only reacts to error that already exists."],
          ["sim.py:127", "The gate pass test: the crossing point must lie within half the opening in both directions."]],
   questions: ["At a constant 1 m/s, why did the first flight tilt 30° in the first half second?",
               "PID gets velocity feedforward but no acceleration feedforward. Where on the course should that hurt most?"]},
  {title: "Stage 2 · A racing timetable and MPC",
   concepts: [
     "<strong>Speed limit from curvature.</strong> Holding speed v through a turn of curvature κ needs v²κ of sideways acceleration, so v ≤ √(a_max / κ). A forward pass limits acceleration and a backward pass limits braking.",
     "<strong>MPC (model predictive control).</strong> Every 1/48 s, solve for the best accelerations over the next second, apply only the first, repeat. Seeing the turn coming is what PID lacks.",
     "<strong>Quadratic program.</strong> Squared-error cost plus linear constraints. CasADi builds it once; OSQP solves it in about 2.5 ms.",
     "<strong>System identification.</strong> The drone reaches a commanded acceleration only after a lag (about 0.18 s sideways, because it has to rotate first). Fitting that lag from flight data and adding it to the model let MPC fly harder plans."],
   code: [["planning.py:32", "v = min(v_max, √(a_max/κ)): the curvature speed limit."],
          ["controllers.py:129", "The lag state in the MPC model: a' = (u − a)/τ."],
          ["controllers.py:134", "Tilt limit as 8 linear constraints, so the problem stays a QP."]],
   questions: ["Why does MPC apply only the first of its 25 planned accelerations?",
               "If the drone's lag were 0.3 s instead of 0.18 s, would you expect MPC's best a_max to go up or down? Why?"]},
  {title: "Stage 3 · Seeing gates and estimating position",
   concepts: [
     "<strong>IMU.</strong> An accelerometer measures acceleration with a constant bias plus noise. Integrating it twice gives position that drifts away within seconds.",
     "<strong>Gate fix.</strong> Each detected corner pixel defines a ray from the camera. The camera is where the four rays meet the gate's four known corners: one linear least-squares solve.",
     "<strong>Kalman filter.</strong> Keeps a best guess and how uncertain it is. The IMU moves the guess forward; each camera fix pulls it back, weighted by how much each source is trusted. It also learns the accelerometer bias.",
     "<strong>Data association.</strong> Deciding which gate a detection belongs to. Wrong matches poison the filter, so detections are matched only against the next two gates in race order, and fixes that disagree too much with the prediction are rejected."],
   code: [["estimation.py:84", "locate_from_corners: camera position from four corner rays."],
          ["estimation.py:175", "Outlier gate: reject a fix whose surprise exceeds a chi-square threshold of 16."],
          ["estimation.py:189", "Race-order association: only the next two gates are candidates."]],
   questions: ["Why does a single wrongly matched gate make later, correct fixes look like outliers?",
               "The camera runs at 30 Hz and the IMU at 240 Hz. What would happen to the estimate if the camera stopped seeing gates for 2 seconds?"]},
  {title: "Stage 4 · Learning to fly from the MPC",
   concepts: [
     "<strong>Imitation learning.</strong> Train a network to output what the expert (MPC) would do, given the same inputs: the upcoming racing line relative to the drone, its velocity and its last command.",
     "<strong>DAgger.</strong> A pure copycat drifts into states the expert never visited. So the network flies, the expert labels the states it actually reaches, and the new examples are added for the next round.",
     "<strong>Why it is fast.</strong> The MPC solves an optimization every step. The network only does two matrix multiplications."],
   code: [["bench.py:87", "With probability beta the expert's action is flown; otherwise the network's. Beta falls from 1 to 0 over five rounds."],
          ["bench.py:92", "Both learner and expert remember the action that was actually applied."]],
   questions: ["Why did the network handle each imperfection on its own but struggle when all three were stacked?",
               "What would you add to the training data to make it more robust?"]}
],
limits: [
  "Simulation only, one airframe (Crazyflie 2.x) and one course design with 10 layouts per result. With 10 courses, a success rate of 80% is consistent with anything from about 45% to 97%; differences of one or two laps are noise.",
  "The MPC is linear: it models the drone as a point mass with a fitted lag, and leaves rotation to the shared attitude loop. A full nonlinear MPC could do better and would cost more compute.",
  "The racing line is a fixed spline through gate centres, and one global acceleration limit sets the timetable. A time-optimal path would be faster for every method.",
  "The estimator assumes attitude is known, uses simulated IMU noise, and mounts the camera on a yaw gimbal. The renderer has flat lighting and no motion blur, which makes detection easier than in reality.",
  "The learned flier imitates MPC on clean physics only. It was not trained with reinforcement learning or with randomized imperfections.",
  "All flights hold a fixed heading because asking the simulator's attitude loop to yaw along the path hurt performance for a reason we did not identify.",
  "Timings come from one laptop core. The MPC's first solve takes about 130 ms while CasADi warms up; later solves average 2.5 ms."
]
};
