# What Is Not Established

Updated 2026-12-30. Active work; these exclusions apply to the repository's
current public claims.

- Autonomous real-arm pick and place.
- Physical object-success ground truth. Yahboom arm state is command-derived,
  not observed joint feedback; a recorded command does not prove object success.
- TensorRT/PyTorch numerical parity for the 2026-08 checkpoint-35000 engines.
  The Thor benchmark records no numerical deltas. Parity was measured on
  2026-11-28 for checkpoint-40000 on 20 recorded simulation observations only
  ([results](thor_trt_parity_2026-11-28/RESULTS.md)); it is not a task-success
  or physical-arm result.
- Muscle-driven playback of the MyoArm conversion in Omniverse
  (`reports/biomech_twin/`), and driven accuracy close to MuJoCo's: muscles
  and joint couplings do not convert; joint-driven replay is 9.4 degrees RMS.
- That the OpenUSD cell twin matches the physical cell. Its table, prop and
  camera poses were not measured against the bench, the arm is the primitive
  URDF approximation, "in reach" is a radius band rather than an IK solve, and
  the overlap check uses bounding boxes ([report](omniverse_twin/README.md)).
- That a physical UR10e, or any other larger arm, can do the Synria cup task.
  In simulation 18 of 25 takes placed the part, but in 19 the arm reached a
  torque limit with a finger on the table (17 and 5 with the path 10 mm
  higher). The gripper, weight and friction are
  chosen values; cell collisions and safety are not covered
  ([report](arm_transfer/README.md)).
- That the command agent is safe for, or has controlled, a physical arm or an
  Isaac scene. Its results are planning checks in an empty MoveIt scene, and its
  confirmation question is not a safety gate
  ([overview](../agents/command_agent/README.md)).
- That a physical FANUC R-2000iC/210F can do the task at four times the size with a 47 kg
  part, or that a policy was trained for it. In simulation 17 of 24 replayed takes placed
  the part, only 13 of them cleanly, and in 5 the gripper hit the arm itself. The joint force limits come from the
  arm model, not FANUC's catalogue ([report](arm_transfer_r2000/README.md)).
- A trained policy controlling a UR10e or a FANUC arm. Its recorded motion from the simulated Synria arm is
  replayed there, scaled; the policy never saw either arm or the larger part
  ([report](arm_transfer_policy/README.md)).
- A larger arm improving a policy. The 7 attempts that lift only on the larger arms come from the simulated
  gripper and solid part.
- Sustained thermal and safety validation. The committed Thor benchmark and Orin
  day-one probes are short runs, not thermal soak or safety qualification.

## Ludo Results

1. Reported executor scores are Isaac Sim results. Kinematic attach and
   release-hold compensate for documented contact-model limits; they are not
   real-hardware manipulation evidence.
2. The default expert executor combines a PPO reaching policy with scripted
   grasp, placement, endgame and fallback behavior. The separate GR00T
   evaluation lane is not the policy behind the expert aggregate.
3. Earlier fixed-board sessions moved one token per color. The ledger later
   records a seed-5 capture with a two-command plan. That single exercised path
   does not establish general multi-token play or physical capture reliability.
4. The benchmarked sessions used game-engine RNG rolls. Later executor options
   include simulated dice manipulation and face reading. Those remain
   simulation and do not establish physical dice perception.
5. The selected seeds 10-12 block uses fixed board pose and a cup object, without
   distractor or lighting/pose-randomized evaluation. Its scoring rule and
   configuration are not pooled with the GR00T lane or earlier configurations.
6. GR00T eval01 is **0/20 corrected**, not the raw 1/20. The untouched cup
   satisfied the old geometric rule; the current policy lane requires a grasp.
   Its target-blind placement result is not a fair goal-conditioned comparison.

## Learned-Policy Results

1. Every learned-policy result is Isaac Sim; every trial file carries
   `lane: simulation` and `physical_evidence: false`. No learned policy has run
   on the physical arm.
2. The placement results (0, 16 and 20 of 50) are one placement seed (2026).
   20 against 16 is inside the noise; the second seed (2027) has not run, so
   neither corpus size is adopted.
3. The 45-take teleoperated policy is scored on a lift task, not a place task;
   it is not a direct comparison with the placement policies.

## Phone Teleoperation

1. Phone AR teleoperation (iPhone through HEBI Mobile I/O, Android through WebXR) has
   been tested with mocked pose streams and a scripted phone only. No take has been
   recorded with a real phone, and no gate pass rate, latency or tracking accuracy is
   claimed for either phone.
2. The workspace box and speed limits in `config/synria_phone_teleop.json` are chosen
   values, not measured operator limits; the camera offsets are LeRobot's iPhone 14 Pro
   default, not measured on the operator's phones.
3. The phone to robot axis convention follows LeRobot's documented phone mapping and is
   unverified on either phone.
4. Phone takes drive the Isaac twin only. They say nothing about the physical arm.

## Evidence

- [Thor benchmark and missing parity record](thor_trt_benchmark/thor_trt_benchmark.json)
- [Orin short-run probes](jetson/yahboom_day_one/day_one_smoke.json)
- [GR00T corrected sidecar](ludo_groot17_eval01/session_summary_corrected.json)
- [Experiment ledger](../docs/SYNRIA_EXPERIMENT_LEDGER.md)
- [Executor](../isaac/scripts/ludo_turn_executor.py)
