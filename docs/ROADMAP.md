# Roadmap

Updated 2026-09-18. Completed code or device probes do not establish autonomous
physical manipulation. Current evidence and exclusions: [README](../README.md).

## Milestone 1: Software Foundation

- Cross-platform Python package
- CLI smoke demos
- Windows/Linux CI
- architecture and hardware docs
- synthetic robot telemetry generator

## Milestone 2: RoboCar SLAM

- ROS 2 workspace bootstrap ✅
- sensor calibration notes ✅ (`slam/calibration.py`, `physical-ai-lab slam-calibration`)
- map generation workflow (hardware-later)
- navigation launch files (hardware-later)
- Jetson SLAM benchmark report (hardware-later)
- Yahboom Orin NX manual base/arm and ROS/ZMQ recording-path bring-up recorded
  (`docs/notes/yahboom_strategy_2026-08-20.md`); sustained safety validation pending
- mecanum odometry calibration and drift report ✅ (`physical-ai-lab mecanum-calibration`)
- multimodal voice/vision interaction demo (hardware-later)
- mobile manipulation task using the onboard 6DOF arm (hardware-later)

## Milestone 3: Robotic Arm Sim-to-Real

- First-party OpenUSD structure retained; vendor robot geometry now fetched locally
  ([vendor setup](VENDOR_INTEGRATION_MAP.md))
- Isaac Lab reaching environment ✅ (`isaac/isaaclab_tasks/synria_pickplace/`)
- domain randomization: the exercised scene reset varies pose/placement, with a
  configurable layout-draw range (`--placement-seed`, `--randomize-scale`; target
  piece and spawn offsets in `mdp.py`). This does not scale object geometry.
  Opt-in dome-light intensity/colour and piece-colour event terms in `env_cfg.py`
  are implemented behind `visual_randomization` / `SYNRIA_VISUAL_RANDOMIZATION=1`
  and remain unmeasured. The policy-trial scene has its own reset; no campaign has
  established visual or physics randomization benefit. No physics randomization
  is implemented. [Scope decision](decisions/2026-10-30-measured-evidence-scope.md).
- real-arm calibration workflow (hardware-later)
- Simulation training/evaluation reports and Thor inference benchmark recorded;
  autonomous physical-arm policy deployment remains unestablished
- Synria 6DOF arm ROS 2 / MoveIt 2 simulation packages ✅
  (`ros2_ws/src/synria_arm_description/`, `synria_arm_moveit_config/`, `synria_arm_gazebo/`);
  recovered physical serial/state/MoveIt bring-up exists externally and
  uncommitted, classified implemented/unmeasured until formalized here
- Synria C10 wrist-camera calibration and eye-in-hand perception ✅ (simulation contract
  and pipeline defined; real calibration hardware-later)
- LeRobot / ALOHA-style demonstration dataset workflow ✅
  (`synria_lerobot/schema.py`, `dataset.py`, `recorder.py`, `policy_eval.py`)
- Synria upstream parity TODOs ✅ (all 8 RTX-Now items complete: see
  `docs/SYNRIA_UPSTREAM_TODO.md`)
- vendor robot-description audit ✅ (`docs/reports/synria_vendor_description_parity.md`)
- ROS 2 Humble-to-Jazzy compatibility pass ✅ (`docs/reports/synria_ros2_jazzy_port.md`)
- simulated cube sorting and hand-eye calibration ✅
  (`synria_lerobot/cube_sort.py`, `reports/synria/hand_eye_calibration_sim.md`,
  `reports/demo/synria_cube_sort_sim.md`)

## Milestone 4: OpenUSD Digital Twin

- simulated cameras and markers ✅ (USD scene structure, C10 camera xacro)
- synthetic dataset generation ✅ (`synria_lerobot/dataset.py`, GR00T dataset adapter)
- validation scenes for navigation and manipulation ✅ (Isaac USD scene builders)
- Synria arm cell twin ✅ (layered OpenUSD stage, 50 seeded layouts validated, Kit extension;
  `reports/omniverse_twin/README.md`)
- Yahboom mobile base and 6DOF arm digital twin (RTX-gated: USD re-import from vendor
  URDF needs Isaac Sim)

## Milestone 5: Edge Vision Runtime

- ONNX model-loading/inference paths (`edge_ai/onnx_runner.py`, explicit mock + real path);
  this module does not export ONNX models
- TensorRT deployment notes ✅ (`docs/JETSON_DEPLOYMENT.md`, `edge_ai/README.md`)
- live camera inference demo ✅ (`edge_ai/camera_inference.py`, `physical-ai-lab edge-ai-benchmark`)
- Separate Thor GR00T and Orin matmul/camera probes recorded on 2026-08-20;
  these are different workloads, not an Orin-versus-Thor comparison

## Milestone 6: Robot Operations Copilot ✅

- document ingestion ✅ (telemetry → triage pipeline)
- telemetry summarization ✅ (`physical_ai_lab/ops_copilot.py`, sliding window replay)
- safety-bounded recommendations ✅ (`AnthropicClassifier` + `DeterministicClassifier`,
  `escalate_to_human` flag on every report)
- operator CLI/API ✅ (`physical-ai-lab ops-copilot`, `ops-copilot-health`, `--replay` mode)
- ROS 2 node ✅ (`ros2_ws/src/physical_ai_ops_copilot/`)
- GR00T fine-tune scaffold ✅ (`isaac/isaaclab_tasks/synria_pickplace/gr00t/`)

## Next Up

- Complete the read-only Phase-0 Synria recovery/safety artifact, starting from
  `reports/synria/recovered_real_arm_state_2026-09-17.md`.
- With explicit operator authorization, record reduced-speed Synria motion and
  controlled-stop evidence under the Phase-0 physical prerequisites.
- Define the versioned physical dataset state/action contract, then record the
  first disposable camera-backed smoke episode and proceed toward D1.

## Parked until D5

- TensorRT/PyTorch numerical parity with recorded tolerances and deltas
- Sustained Jetson thermal/power and safety soak validation not required by a
  current Synria delivery-stage safety gate
- Yahboom SLAM/navigation evidence (Yahboom Orin NX)
