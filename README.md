# Physical AI Jetson Robotics

Robot simulation, policy inference, teleoperation and evidence collection on Jetson AGX Thor, Jetson Orin NX and an RTX 5090 host.

**[Visual evidence: device charts, simulation and corrections](docs/evidence/README.md)** · **[Videos](VIDEOS.md)**

## Status

**Active and incomplete.**

- Thor GR00T inference and Orin CUDA/camera probes run through to recorded benchmark artifacts, linked below.
- The Isaac Sim Ludo executor runs commands through scoring and reports, with scripted components and kinematic attach.
- In Isaac Sim, a learned pick-and-place policy went from 0 to 16 of 50 cup placements when its demonstrations kept deliberate mistakes and their corrections (20 of 50 at 291 demonstrations, inside the noise); see Status by Layer.
- The rover recording path (Orin ROS/ZMQ host, RTX client) is [verified end to end](docs/notes/yahboom_strategy_2026-08-20.md). Human demonstrations have been recorded on the rover by joystick teleop and collected as training data (operator-reported; the dataset is not in this repository).

**Not established:** autonomous real-arm pick and place; physical object-success ground truth; sustained thermal and safety validation. See [NOT_CLAIMED](reports/NOT_CLAIMED.md).

## Status by Layer

What is real, in one table. Labels: **measured** (a committed artifact with device and date), **implemented, unmeasured** (runs, no performance artifact), **scaffold** (code or plan only), **planned** (not started).

| Layer | Status | Date | Hardware | Artifact |
|---|---|---|---|---|
| GR00T inference, eager and TensorRT | **measured** | 2026-08-20 | Jetson AGX Thor 128GB, 120 W | [`reports/thor_trt_benchmark/thor_trt_benchmark.json`](reports/thor_trt_benchmark/thor_trt_benchmark.json) |
| Device probes: CUDA matmul, camera grab, thermal, power | **measured**, 9.9 s run | 2026-08-20 | Jetson Orin NX, MAXN_SUPER | [`reports/jetson/yahboom_day_one/day_one_smoke.json`](reports/jetson/yahboom_day_one/day_one_smoke.json) |
| Ludo expert executor, scripted plus PPO reach, seeds 10-12 | **measured**, simulation | runs 2026-08-19, aggregate 2026-08-20 | Isaac Sim on RTX 5090 | [`reports/ludo_stats_frozen/`](reports/ludo_stats_frozen/) |
| GR00T policy lane evaluation | **measured**, simulation; result and its correction are in [Corrections](#corrections-and-retractions) | 2026-08-20 | Isaac Sim on RTX 5090 | [`reports/ludo_groot17_eval01/`](reports/ludo_groot17_eval01/) |
| M3 Pro recording path: Orin ROS/ZMQ host, RTX keyboard client, joystick teleop | **implemented, unmeasured**; verified end to end; human demonstrations recorded by joystick teleop and collected as training data (operator-reported; dataset not in this repository, episode count not recorded here) | 2026-08-20, updated 2026-12-15 | Jetson Orin NX, RTX 5090 host | [`docs/notes/yahboom_strategy_2026-08-20.md`](docs/notes/yahboom_strategy_2026-08-20.md) |
| Physical dice roll and integrated game, simulation demos | **implemented, unmeasured**; videos, not scored runs | 2026-08-24 to 2026-08-27 | Isaac Sim on RTX 5090 | [`docs/notes/ludo_game_milestones_2026-08-21.md`](docs/notes/ludo_game_milestones_2026-08-21.md) |
| Vendor asset staging with receipts and hashes | **implemented**; no vendor assets in this repository | 2026-09-07 | any | [`scripts/fetch_vendor_assets.py`](scripts/fetch_vendor_assets.py), [`docs/VENDOR_ASSET_REMOVAL.md`](docs/VENDOR_ASSET_REMOVAL.md) |
| Rover board contract and first motion tests: /cmd_vel, /arm6_joints, /odom_raw, /scan0, /scan1, /imu/data_raw, /battery | **implemented, unmeasured**; topics verified read-only and three operator-confirmed motion tests, recorded in prose, no artifact | 2026-08-20 | Jetson Orin NX, ROSMASTER M3 Pro on stand | [`docs/notes/yahboom_strategy_2026-08-20.md`](docs/notes/yahboom_strategy_2026-08-20.md) |
| Rover base deadman and safety bridge: LiDAR min-obstacle, battery and deadman rules posted as safety events | **implemented, unmeasured**; the firmware has no /cmd_vel timeout, the host-side deadman exists, detection-to-stop latency never timed | 2026-08-20 | Jetson Orin NX, RTX 5090 host | [`robots/lerobot_robot_rosmaster_m3pro/`](robots/lerobot_robot_rosmaster_m3pro/), [`scripts/jetson/m3pro_watchdog_test.py`](scripts/jetson/m3pro_watchdog_test.py) |
| Rover joystick and scripted teleop: js0 arm and base, m3pro_pub | **working, unmeasured**; drives the arm and the base after the rover arm repair (two servos and their wiring replaced, arm recalibrated) and a replacement standard USB gamepad; used to record the human demonstrations collected as training data (operator-reported); no timing or accuracy artifact | 2026-08-20, updated 2026-12-15 | Jetson Orin NX | [`scripts/jetson/`](scripts/jetson/) |
| Orin NX software inventory capture | **implemented**; read-only command record, not a measurement | 2026-08-20 | Jetson Orin NX | [`reports/inventory/yahboom_orin_nx.json`](reports/inventory/yahboom_orin_nx.json) |
| Synria arm MoveIt 2 planning (OMPL RRTConnect through move_group) | **measured, simulation only**; 50 of 50 seeded joint-space goals planned, median planning time 11.6 ms, p95 12.4 ms, median trajectory 21 points over 1.95 s; 5 sampled goals rejected by the state validity check before planning; owner-authored approximate collision model (primitives, the arm's joint kinematics and limits, no vendor meshes); empty scene, no robot moved | 2026-10-29 | RTX 5090 host, ROS 2 Jazzy, MoveIt 2.12.4 | [campaign record](reports/simulation/synria_moveit_planning.json), [campaign script](scripts/linux_rtx/moveit_planning_campaign.py), [headless launch](ros2_ws/src/synria_arm_moveit_config/launch/planning.launch.py), [approximate URDF](ros2_ws/src/synria_arm_description/urdf/synria_6dof_arm.urdf) |
| Rover ROS 2 packages: rosmaster_m3pro description, control, bringup, hardware, perception, simulation, moveit_config | **scaffold**; configuration files only, no executables, the description includes a vendor URDF that is not in this repository | | | [`ros2_ws/src/`](ros2_ws/src/), [`ros2_ws/src/rosmaster_m3pro_hardware/config/hardware_interface.yaml`](ros2_ws/src/rosmaster_m3pro_hardware/config/hardware_interface.yaml) |
| Synria cell twin in OpenUSD: layered stage, 50 seeded layouts, six-check validator, Kit extension panel | **measured, simulation only**; 50 of 50 layouts pass in plain OpenUSD and inside Isaac Sim; the extension loads from a clean headless launch and validates all 50; stage load median 0.152 s cold, 0.057 s warm; one screenshot per layout; primitive arm model, box-based overlap test, no IK reach check, panel not driven in a windowed session | 2026-11-28 | rtx-5090-workstation, Isaac Sim 6.1 | [report](reports/omniverse_twin/README.md), [extension](exts/embodiededge.cell_twin/), [cell stage](isaac/usd/scenes/synria_cell_twin/cell.usda), [tests](tests/test_cell_twin.py) |
| Scan to twin: rover depth scan to an OpenUSD twin with collider and matched camera, checked in Isaac Sim | **measured, single static view, simulation checks only**; re-rendered depth matches the real scan to 0.69 mm mean (95th percentile 4.1 mm, 95.3 % within 5 mm); 10 of 10 dropped cubes rest on the scanned floor and desk; LiDAR cross-check not possible in this capture (no shared surface); no tape-measure ground truth yet | 2026-12-08 | Jetson Orin NX capture, RTX 5090 Isaac Sim 6.2 | [`isaac/scan_to_twin/`](isaac/scan_to_twin/), [`reports/scan_to_twin/README.md`](reports/scan_to_twin/README.md) |
| CAD/BIM to twin: IFC building model converted with the HOOPS converter, made simulation-ready in an overlay layer, checked against IfcOpenShell | **measured on two open sample models, simulation only**; 12 of 12 elements match the IfcOpenShell reference exactly by GlobalId; simulated LiDAR agrees with the source geometry on 1,440 of 1,440 beams (max 0.003 mm); 7 of 7 dropped cubes rest on the floor slab; curved or B-rep geometry not tested | 2026-12-08 | RTX 5090, Isaac Sim 6.2 | [`isaac/scan_to_twin/cad/`](isaac/scan_to_twin/cad/), [`reports/scan_to_twin/README.md`](reports/scan_to_twin/README.md#cadbim-path-an-ifc-building-model-to-a-simulation-ready-twin) |
| Rover Isaac Sim model, first-party primitive geometry | **scaffold**; chassis, camera and LiDAR dimensions are listed as measurement debt | | | [`isaac/usd/robots/rosmaster_m3pro/`](isaac/usd/robots/rosmaster_m3pro/), [`docs/rosmaster_m3pro/MILESTONE_1_DESCRIPTION.md`](docs/rosmaster_m3pro/MILESTONE_1_DESCRIPTION.md) |
| SLAM helpers: mecanum odometry calibration, map store, navigation plans | **scaffold**; demo data and unit tests only, no hardware calibration session recorded | | | [`slam/`](slam/), [`reports/slam/README.md`](reports/slam/README.md) |
| Rover SLAM measurement harness: session recorder, pose log, operator marks, drift and kidnap metrics | **implemented**; first session recorded on the Orin (stationary, below), lap and kidnap metrics not yet exercised on hardware | 2026-09-16 | Jetson Orin NX | [`scripts/jetson/slam_session.py`](scripts/jetson/slam_session.py), [`slam/metrics.py`](slam/metrics.py), [`docs/rosmaster_m3pro/SLAM_FIRST_RUN_PROTOCOL.md`](docs/rosmaster_m3pro/SLAM_FIRST_RUN_PROTOCOL.md) |
| Vendor SLAM Toolbox stack on the Orin, robot stationary: resource cost only | **measured**, 301 s recording; board input power VDD_IN p50 11,061 mW, slam_toolbox RSS peak 647 MB, 2,946 MB RAM available at minimum, 65.0 C peak zone temperature, no throttling suspected; no motion, so no map-quality or drift number | 2026-09-16 | Jetson Orin NX, MAXN_SUPER, desktop session active | [`reports/slam/sessions/2026-09-16_stationary/session.json`](reports/slam/sessions/2026-09-16_stationary/session.json), [`provenance.json`](reports/slam/sessions/2026-09-16_stationary/provenance.json) |
| SLAM Toolbox mapping replayed offline from the recorded session on the rover's own board (recorded scans, odometry and transforms played back with the bag clock into a fresh mapping node) | **measured**, recorded-data replay: the 299 s stationary bag replayed at 1x; the node registered one scan node (no motion, so no loop closure), published 100 map updates, and its final map holds 61 occupied and 482 free cells at 5 cm (1.36 m2 known); slam_toolbox RSS peak 36.3 MB and 14.4 s CPU over the replay; board input power VDD_IN p50 5.63 W with only the replay running. Correction to the earlier no-overlap summary: the saved-grid comparison records 1 overlapping occupied cell out of 122 in the union (IoU 0.0082). Each run establishes its own map frame; this is not aligned map accuracy, drift or navigation evidence | 2026-10-30 | jetson-orin-nx | [`scripts/jetson/slam_bag_replay.py`](scripts/jetson/slam_bag_replay.py), [replay record](reports/slam/sessions/2026-09-16_stationary/offline_replay_2026-10-30/metrics.json), [map](reports/slam/sessions/2026-09-16_stationary/offline_replay_2026-10-30/map.pgm) |
| Rover SLAM mapping run, loop closure and re-localisation | **planned**; the vendor SLAM stack lives on the Orin, not in this repository; the only map so far is the offline replay of a stationary session above, so loop closure and re-localisation still need a driven session | | | [`docs/YAHBOOM_ROBOT_CAR_PLAN.md`](docs/YAHBOOM_ROBOT_CAR_PLAN.md) |
| Rover navigation and obstacle avoidance, Nav2 or vendor stack | **planned** | | | [`docs/YAHBOOM_ROBOT_CAR_PLAN.md`](docs/YAHBOOM_ROBOT_CAR_PLAN.md) |
| Rover sensor and odometry calibration: LiDAR mount poses, wheel odometry scale, camera intrinsics | **planned**; no calibration data in this repository | | | [`docs/rosmaster_m3pro/MILESTONE_1_DESCRIPTION.md`](docs/rosmaster_m3pro/MILESTONE_1_DESCRIPTION.md) |
| Video-to-data layer | **scaffold**, feasibility record only | 2026-08-21 | RTX 5090 | [`docs/notes/video_to_data_layer_plan_2026-08-21.md`](docs/notes/video_to_data_layer_plan_2026-08-21.md) |
| Autonomous real-arm pick and place | **planned** | | | [`reports/NOT_CLAIMED.md`](reports/NOT_CLAIMED.md) |
| TensorRT versus PyTorch numerical parity | **measured**, pass (lowest cosine 0.99996 over 20 observations; largest arm difference 0.037 rad against 1.67 rad median between two eager samples) | 2026-11-28 | Jetson AGX Thor, JetPack 7.2.2, checkpoint-40000 | [`reports/thor_trt_parity_2026-11-28/RESULTS.md`](reports/thor_trt_parity_2026-11-28/RESULTS.md) |
| Sustained thermal and safety validation | **planned**; existing runs are 60 s and 9.9 s | | | [`reports/NOT_CLAIMED.md`](reports/NOT_CLAIMED.md) |
| Synria D1 task-bound recording, native final stills, gates and summaries | **implemented, unmeasured**; fake sources and released upstream 0.6.1 synthetic datasets, no hardware run | 2026-10-08 | none | [D1 protocol](docs/ludo_flagship/D1_DATASET_PROTOCOL.md), [task registry](config/synria_tasks.json), [writer tests](tests/test_lerobot_dataset_writer.py) |
| Synria Teleop Console: recording, offline review and audited curation | **measured, simulation only**; simulation-mode sessions recorded 50 takes, 21,746 frames, with the real leader arm driving the Isaac Sim follower; physical mode is built but no take has been recorded with the physical follower arm | 2026-10-17 and 2026-10-18 | RTX 5090 / Isaac Sim, real leader arm | [Console guide](docs/ludo_flagship/TELEOP_CONSOLE.md) |
| Phone AR teleoperation (iPhone ARKit, Android WebXR) | **implemented, unmeasured**; a phone drives the Isaac twin's end effector through the committed kinematic chain and operator limits (hold to enable, workspace box, speed and joint-step limits, gripper buttons); takes use the leader-arm quality gates and LeRobot writer and record their input and phone system. Tested with mocked pose streams and a scripted-phone demo only; no take from a real phone yet. The phone packages are installed in the recording environment (hebi-py 2.11.0, teleop 0.1.5), and the Android server answered a local probe as designed (no key 403, key 200 with the pairing cookie, no loopback listener). Simulation lane only: the console never moves the physical arm | 2026-12-15 | RTX 5090 host, Isaac Sim | [`docs/ludo_flagship/TELEOP_CONSOLE.md`](docs/ludo_flagship/TELEOP_CONSOLE.md#phone-teleop-mode) |
| Ludo D1: physical Synria demonstrations | **planned**, 0/100 qualifying episodes | | | [`reports/ludo_flagship/data/D1_dataset_summary.json`](reports/ludo_flagship/data/D1_dataset_summary.json) |
| Synria fixed-task ACT training and checkpoint diagnostics/playback | **measured, simulation only**; ACT trained on 45 teleoperated takes (real leader arm driving the Isaac Sim follower), 20,000 steps; closed-loop lift of the cup on 28 of 50 seeded placements (25 of 50 with a second training seed); adding 167 takes generated in the scene MimicGen-style lifts 238 of 300 over three training runs each scored on two placement seeds (75, 83 and 80 of 100 per run), against 130 of 300 for three runs of the 45-take recipe (53, 29 and 48); the scripted executor lifts 50 of 50 on the same placements; no policy has run on the physical arm | 2026-10-18, 2026-11-25 | RTX 5090, Isaac Sim 5.1 | [generated-take trials](reports/sim_policy/mimic_cup_01/), [45-take trials](reports/sim_policy/paired_seed2026/trials_simcup17oct3_n045_step-000020000_20261018T192549Z.json), [scripted trials](reports/sim_policy/staged_seed2026/trials_staged_expert_pick_cup_20261018T221650Z.json), [paired campaigns](reports/sim_policy/paired_seed2026/PAIRED.md), [data-scaling study](reports/sim_policy/pick_cup_17oct3/study.json), [training guide](docs/ludo_flagship/ACT_TRAINING_RUNBOOK.md), [trainer](scripts/train_synria_act.py) |
| Synria demonstration generation from teleoperated takes (MimicGen method, in the Isaac scene) | **measured, simulation only**; two sets of 200 generated cup takes: `mimic_cup_01` (seed 6026) 167 kept, `mimic_cup_02` (seed 7026) 156 kept; the policy trained on 45 teleoperated plus 167 generated takes lifted 238 of 300 against 130 of 300 for the 45 takes alone (three training runs each, seeds 2026 and 2027) and is the kept `pick_cup` policy; `mimic_cup_02` not yet trained | 2026-12-01 | RTX 5090, Isaac Sim 5.1 | [mimic_cup_01](reports/sim_policy/mimic_cup_01/), [mimic_cup_02](reports/sim_policy/mimic_cup_02/), [generator](synria_lerobot/mimic_generation.py), [recorder](scripts/record_mimic_demonstrations.py), [tests](tests/test_mimic_generation.py) |
| Synria goal-conditioned pick-and-place, learned policy (ACT), cup placed on its mark | **measured, simulation only**; the same 50 seeded placements (seed 2026) for every row: 131 flawless scripted demonstrations placed 0 of 50; 122 demonstrations that keep deliberate off-target arrivals and their corrections placed 16 of 50 (32%) and lifted 38 (paired exact McNemar p 3e-5 against the 131-take policy); the same recipe at 291 demonstrations placed 20 of 50 (40%) and lifted 46, inside the noise against 16 (paired p 0.57); corpora that add back-outs and a return to rest placed 3 of 50; the scripted executor places 50 of 50; no policy has run on the physical arm | 2026-10-19 to 2026-10-30 | RTX 5090, Isaac Sim | [paired campaigns](reports/sim_policy/paired_seed2026/PAIRED.md), [corrections corpus](reports/sim_policy/staged_place_02/), [291-take study](reports/sim_policy/staged_place_05/) |
| Command agent: a language-model planner behind five ordered safety gates | **measured, planning simulation only**; none of the 87 wrong plans proposed by planners in three suites passed every gate without the operator being asked; a 1.7B local model on a CPU planned 39 of 40 unseen valid commands correctly, but the intent gate accepts few natural phrasings (7 of 40 with version 2); empty MoveIt scene, two of six skills have a motion, no Isaac campaign and no robot | 2026-12-28 to 2026-12-30 | RTX 5090 host, models on the CPU | [Overview](agents/command_agent/README.md), [results](reports/agents/command_agent/) |
| Synria checkpoint HTTP serving and die-into-cup D2 evaluation | **implemented, unmeasured**; saved model/normalizers, localhost and fake-ROS trials only | 2026-10-08 | none | [server](scripts/serve_synria_policy.py), [D2 protocol](docs/ludo_flagship/D2_EVAL_PROTOCOL.md), [evaluation](synria_lerobot/evaluation.py) |
| Board, token and die perception | **implemented, unmeasured**; synthetic accuracy fixtures only | 2026-10-08 | none | [`reports/ludo_flagship/perception/`](reports/ludo_flagship/perception/), [`synria_lerobot/perception.py`](synria_lerobot/perception.py) |
| Synria standalone die-into-cup, roll-and-dump and cup-return sequence | **implemented, unmeasured**; three task-bound policies, fake sources and operator labels, no physical roll | 2026-10-08 | none | [roll runbook](docs/ludo_flagship/D4_OPERATOR_RUNBOOK.md#standalone-fixed-scene-roll), [runner](synria_lerobot/game_runner.py), [tests](tests/test_synria_roll_skills.py) |
| Legacy turn/full-game software | **implemented, unmeasured**; fake winner/abort tests; token motion and goal design deferred | 2026-10-08 | none | [turn executor](synria_lerobot/turn_executor.py), [game tests](tests/test_synria_game_runner.py) |
| Ludo D2: first learned physical skill, die into cup, >=14/20 successes | **planned** | | | [D2 runbook](docs/ludo_flagship/D2_OPERATOR_RUNBOOK.md) |
| Ludo D3: one successful physical Ludo turn | **planned** | | | [D3 runbook](docs/ludo_flagship/D3_OPERATOR_RUNBOOK.md) |
| Ludo D4: three consecutive successful physical-roll turns | **planned** | | | [D4 runbook](docs/ludo_flagship/D4_OPERATOR_RUNBOOK.md) |
| Ludo D5: one successful full physical game | **planned** | | | [D5 runbook](docs/ludo_flagship/D5_OPERATOR_RUNBOOK.md) |

With the Python 3.12 `robot-learning` recording environment active, try the
[console](docs/ludo_flagship/TELEOP_CONSOLE.md) without a robot:

```bash
synria-teleop-console --demo --workspace "$HOME/synria-console-demo"
```

## Measured Results

[Charts, distributions, source limits and media](docs/evidence/README.md).

| Measurement | Hardware | Date (UTC) | Result | Evidence |
| --- | --- | --- | --- | --- |
| GR00T PyTorch eager | AGX Thor 128GB, 120W | 2026-08-20 | **126.6 ms median, 7.9 Hz** | [benchmark](reports/thor_trt_benchmark/thor_trt_benchmark.json), [log](reports/thor_trt_benchmark/bench.log) |
| GR00T TensorRT | AGX Thor 128GB, 120W | 2026-08-20 | **101.6 ms median, 9.8 Hz** | [benchmark](reports/thor_trt_benchmark/thor_trt_benchmark.json) |
| FP16 CUDA matmul | Orin NX, MAXN_SUPER | 2026-08-20 | 2048 matrix size; 200 warm samples; **9.72 TFLOPS at p50** | [day-one probe](reports/jetson/yahboom_day_one/day_one_smoke.json), [provenance](reports/jetson/yahboom_day_one/provenance.json) |
| V4L2 camera grab | Orin NX | 2026-08-20 | 640 x 480, 60 frames; **16.7 FPS from p50 interval** | [day-one probe](reports/jetson/yahboom_day_one/day_one_smoke.json), [provenance](reports/jetson/yahboom_day_one/provenance.json) |
| Thermal / input power | Orin NX | 2026-08-20 | Peak **61.781 C**; VDD_IN peak **11616.2 mW**; no throttling suspected by the probe | [day-one probe](reports/jetson/yahboom_day_one/day_one_smoke.json) |
| Ludo, Isaac Sim, post-fix seeds 10-12 | RTX 5090 | Runs 2026-08-19; aggregate 2026-08-20 | **32/36 first tries**; **35/36 turns** after the executor's built-in single retry (3 of 36 turns succeeded on retry, 4 retries ran); successful first-try error p50 **19.2 mm**, p95 **24.6 mm** | [frozen aggregate](reports/ludo_stats_frozen/stats_2026-08-20T050701Z_reports_ludo_soak_s1%5B012%5D.json), [run provenance](reports/ludo_soak_s10/provenance.json) |
| Rover depth scan into Omniverse (scan to twin) | Orin NX capture, RTX 5090 workstation, Isaac Sim 6.2 | 2026-12-08 | Twin re-renders the real depth to **0.69 mm mean, 4.1 mm p95** after two camera-offset fixes (from 6.55 mm median, 21.6 mm p95); **10 of 10** cubes rest on the scan after the drop-point picker required full surface coverage | [report](reports/scan_to_twin/README.md) |
| IFC building model into Omniverse (CAD/BIM to twin) | RTX 5090 workstation, Isaac Sim 6.2 | 2026-12-08 | Converted in **1.9 s**, millimetres to metres; **12 of 12** elements match IfcOpenShell exactly; PhysX LiDAR agrees with the source on **1,440 of 1,440** beams (max **0.003 mm**); 7 of 7 cubes rest on the slab | [report](reports/scan_to_twin/README.md#cadbim-path-an-ifc-building-model-to-a-simulation-ready-twin) |
| Synria cup task carried to a UR10e (simulation) | RTX 5090 workstation, Isaac Sim 6.2 | 2026-12-28 | At twice the size **25 of 25** takes fit on reach and speed, 18 at 3x, 6 at 4x; two takes played under physics with at most **0.73 mm** tool error and no contact; with a simulated gripper and part, **18 of 25** placed (operator: 22), but the arm reaches a torque limit in 19 runs, all with a finger on the table; carried 10 mm higher, 17 placed and **5** reach a limit | [report](reports/arm_transfer/README.md) |
| Same task on a FANUC R-2000iC/210F (simulation) | RTX 5090 workstation, Isaac Sim 6.2 | 2026-12-29 | At four times the size with a **47 kg** part, **24 of 25** takes fit on reach, speed and wrist load; with a simulated gripper and part, 17 of 24 placed (operator: 21), **13** of them clear of the arm, the table and every force limit; the gripper hits the arm itself in 5 | [report](reports/arm_transfer_r2000/README.md) |
| Trained policy's motion on larger arms (simulation) | RTX 5090 workstation, Isaac Sim 6.2 | 2026-12-30 | 100 recorded attempts of a Synria pick-up policy, replayed: of the **77** it lifted, the UR10e at 2x lifted **75** and the FANUC at 4x with a 47 kg part lifted **73**; the policy itself does not run on the larger arms | [report](reports/arm_transfer_policy/README.md) |
| MyoArm (MuJoCo musculoskeletal arm) into Omniverse | RTX 5090 workstation, Isaac Sim 5.1 | 2026-11-28 | Skeleton replays **exactly** (0.0009 mm, 0.05 deg, 52 links) after 7 import fixes incl. one revolute joint per hinge; PD-driven replay **9.4 deg RMS** vs 3.6 in MuJoCo; muscles and joint couplings not converted | [report](reports/biomech_twin/README.md) |

Thor conditions: BF16, batch 1, 100 iterations after 10 warmups; E48 checkpoint-35000, simulated dataset inputs. These are measured end-to-end timings, not sums of component medians. Parity against PyTorch was not recorded for that run; it was measured on 2026-11-28 for checkpoint-40000 on JetPack 7.2.2 ([results](reports/thor_trt_parity_2026-11-28/RESULTS.md)), with latency on that stack of 125.1 ms eager and 97.9 ms TensorRT (median, 120W).

Thor GPU temperature peaked at **42.0 C**, with no throttling observed over the benchmark run.
[Thermal record](reports/thor_trt_benchmark/thor_trt_benchmark.json).

**The thermal figures are short benchmarks, not soak tests.** The Orin probe ran for 9.9 seconds. Camera grab timing is not perception latency.

**Ludo is simulation, not physical manipulation.** The executor includes scripted grasp/endgame/fallback behavior, kinematic attach and release-hold patches. The selected block uses the same recorded scoring rule: final error below 35 mm and tilt below 15 degrees, judged after hold/withdrawal. Earlier configurations and the separately scored GR00T evaluation are not pooled into it. The sentinel-bearing clearance percentile is omitted.

## Corrections and Retractions

- **The 128 ms / 7.8 Hz TensorRT attribution is retracted.** It was a torch.compile baseline. The TensorRT stage failed on a missing `matplotlib` import. The first successful recovered TensorRT benchmark is the 101.6 ms / 9.8 Hz run above. [Correction record](docs/notes/instrumentation_pass_2026-08-19.md)
- **GR00T Ludo eval01 is 0/20, not 1/20.** The apparent success never touched the cup; adjacent targets allowed the untouched cup to satisfy the geometric scoring rule. The raw artifact remains, with a [corrected sidecar](reports/ludo_groot17_eval01/session_summary_corrected.json).
- **The `checkpoint` field in both GR00T Ludo provenance records names the PPO approach policy, not the GR00T policy.** The executor loads that checkpoint in every lane; the served GR00T checkpoint is named in the findings note and the ledger. Their empty `uncommitted.patch` files are empty by construction: untracked files set `git_dirty` but never reach `git diff HEAD`. A `correction` block in each [provenance record](reports/ludo_groot17_eval01/provenance.json) says so; the raw fields are unchanged.
- **That target-blind GR00T run is not a fair goal-conditioned comparison.** Its placement goal was neither visible nor encoded in the constant instruction. It cannot establish goal-conditioned placement ability. [Analysis](docs/notes/groot17_eval01_findings_2026-08-20.md)

[NOT_CLAIMED](reports/NOT_CLAIMED.md) records the limits of these results.

## Architecture

The RTX host runs Isaac simulation, training and the recording client. The Orin host owns ROS board I/O behind a ZMQ boundary. Thor runs the separately measured GR00T inference workload. Logs, provenance, scoring and corrections are retained with their runs.

Views: [system](docs/diagrams/system-architecture.mmd), [deployment](docs/diagrams/deployment-view.mmd), [runtime](docs/diagrams/runtime-flow.mmd), [data flow](docs/diagrams/data-flow.mmd). Details: [architecture](docs/architecture.md).

## Design Decisions

| Decision | Rejected alternative and reason | Record |
| --- | --- | --- |
| ROS on the Orin, LeRobot client over ZMQ | Installing the newer LeRobot stack into the Orin Python 3.10 ROS environment: the required Python versions conflict | [hardware boundary](robots/lerobot_robot_rosmaster_m3pro/lerobot_robot_rosmaster_m3pro/hardware.py), [host](robots/lerobot_robot_rosmaster_m3pro/lerobot_robot_rosmaster_m3pro/m3pro_host.py) |
| Recorded arm state is command-derived | Assuming joint feedback: the board does not publish it; commanded pose does not prove achieved pose | [hardware contract](robots/lerobot_robot_rosmaster_m3pro/lerobot_robot_rosmaster_m3pro/hardware.py) |
| Declare simulator contact patches | Treating a fitting contact approximation as task success: broken contact behavior required attach/release intervention, limiting what the score proves | [limitations](reports/NOT_CLAIMED.md), [executor](isaac/scripts/ludo_turn_executor.py) |
| Host-side deadman and disconnect stop in active control | Relying on base-command expiry: the documented test found motion continued after command publication stopped | [timeout finding](docs/notes/yahboom_strategy_2026-08-20.md), [implementation](robots/lerobot_robot_rosmaster_m3pro/lerobot_robot_rosmaster_m3pro/hardware.py) |
| Joystick recording input, keyboard kept as fallback | Keyboard only: chosen on 2026-08-20 while the bundled pad's dead axes and buttons and the rover arm's faults blocked arm input; with the arm repaired and a standard USB gamepad, the joystick drives arm and base and was used to record the human demonstrations | [bring-up record](docs/notes/yahboom_strategy_2026-08-20.md), [keyboard fallback recorder](robots/lerobot_robot_rosmaster_m3pro/lerobot_robot_rosmaster_m3pro/record_kbd.py) |

## Hardware and Environment

- **Jetson AGX Thor 128GB:** benchmark at 120W, L4T R38.4.0, BF16 GR00T n1d7-family pipeline. [Device/run record](reports/thor_trt_benchmark/thor_trt_benchmark.json)
- **Jetson Orin NX:** Yahboom M3 Pro host, L4T R36.4.4, ROS 2 Humble and Python 3.10.12. Probe records TensorRT 10.7.0.23 and PyTorch 2.5.0a0+872d972e41.nv24.08. [Provenance](reports/jetson/yahboom_day_one/provenance.json)
- **RTX 5090 development host:** Isaac Sim 5.1 / Isaac Lab 2.3.2 simulation environment. [Setup](docs/SETUP_RTX.md), [recorded run environment](reports/ludo_soak_s10/provenance.json)

The **Isaac-GR00T checkout, TensorRT engines and required GR00T checkpoints are external**, not vendored here. Historical report paths can refer to files on the original machines. Isaac Sim/Lab, vendor ROS runtime/message packages, robot geometry and external game-table scenes must also be obtained separately. Root-package installation does not install those environments.

**Data availability.** Raw simulation corpora (`reports/ludo_corpus*`), LeRobot conversions and fine-tuned checkpoints (`reports/training/ludo_*`, `reports/training/synria_e46_lerobot*`), per-run frame dumps, per-frame metadata and per-run videos are not distributed in this repository and are not under Git LFS. Where the experiment ledger or notes name those paths, they describe local artifacts on the original machines, available on request. Each run directory keeps its provenance, session summary and turn records tracked, so every number cited in this README and the [evidence page](docs/evidence/README.md) resolves to a tracked file.

## Setup

Core Python utilities and static checks:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q tests/test_ros2_description_yahboom.py tests/test_simulation_foundation.py
python scripts/fetch_vendor_assets.py --help
```

Vendor-dependent checks skip when optional assets are absent. Obtain the vendor sources, stage them locally and regenerate USDs using the [vendor setup path](docs/VENDOR_INTEGRATION_MAP.md#setup). Missing downloads fail explicitly; converted vendor assets are ignored by Git. This does not yet reproduce every historical scene or contact patch.

Use [RTX setup](docs/SETUP_RTX.md) for Isaac and [Jetson deployment](docs/JETSON_DEPLOYMENT.md) for the device paths. The M3 Pro recorder uses a separate newer LeRobot environment; the root `robot-learning` extra is not that environment. Hardware operation requires the operator present and the documented device checks.

## What Is Next

- Run the 291-take and 122-take placement policies on a second placement seed (2027) before adopting either; the seed-2026 difference (20 against 16 of 50) is inside the noise.
- Complete and accept the Phase 0A safety record, verify the candidate limits,
  and fill the empty operator fields in
  [`reports/synria/phase0a_safety_recovery.md`](reports/synria/phase0a_safety_recovery.md).
- Only after explicit operator authorization, complete the reduced-speed
  evidence template in [`reports/synria/first_safe_motion.md`](reports/synria/first_safe_motion.md).
- Follow the [D1 operator runbook](docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md):
  collection is now roll-first using the [fixed-scene task registry](config/synria_tasks.json).
  Qualifying windows require operator timing and configuration; none is set yet.
  Required `--task-id` selects its registry instruction/window; disposable smoke
  preserves that snapshot with a separate nonqualifying 20-second override.
  Each skill has its own dataset and trained checkpoint; the front still keeps
  native pixels while stored observations keep the configured image size.
  Follow [training](docs/ludo_flagship/ACT_TRAINING_RUNBOOK.md) and
  [frozen diagnostics](docs/ludo_flagship/CHECKPOINT_PROBE_RUNBOOK.md), then the
  first [die-into-cup D2 evaluation](docs/ludo_flagship/D2_OPERATOR_RUNBOOK.md).
  The [three-skill roll](docs/ludo_flagship/D4_OPERATOR_RUNBOOK.md#standalone-fixed-scene-roll)
  uses operator die input; roll-only success cannot advance D4 or D5. This is
  the prospective [2026-10-08 decision](docs/ludo_flagship/DECISIONS.md), with
  token moves and goal-conditioning design deferred until the roll works.
  M3/Yahboom and unrelated work remain parked until D5 unless they block a
  current flagship gate.

## License and Attribution

First-party work is [MIT](LICENSE). That grant does not cover vendor robot assets or external checkpoints/engines. Users obtain robot assets directly from their vendors under their terms; [NOTICE](NOTICE) and the [removal manifest](docs/VENDOR_ASSET_REMOVAL.md) record provenance and unresolved terms.

**History note.** This public repository starts from a clean tree on 2026-09-09 with no vendor geometry in any commit. The development history before that date, which contained the removed vendor files, is retained in a private repository and is not published.
