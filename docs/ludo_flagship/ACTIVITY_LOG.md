# Ludo flagship activity log

Append-only. UTC timestamp first. One entry per session and per notable
event. Links to artifacts, never claims without them.

- 2026-09-17T00:00Z - Work order issued: `docs/work-order-ludo-flagship-2026-09-17.md`. Focus Rule added. State of record: zero real demonstrations; recording path implemented and verified 2026-08-20; learned policies 0/20 in simulation (eval01, eval02); Synria sim training blocked by asset defects; Orin reflashed to OEM 2026-09-10, host service to be re-created under `jetson`.
- 2026-09-18T03:05:51Z - Scope correction recorded after operator clarification: D1-D5 are exclusively for the physical Synria/Alicia-D arm. The prior M3-first route is reversed; Yahboom/M3 evidence is non-qualifying background. Recovered Synria serial/state/MoveIt and real-to-sim mirroring exist externally but remain implemented, unmeasured pending formalization and committed evidence. GraspGlue is kinematic attach/release, not a physical grasp, autonomous-policy result, or dataset. No D1 dataset exists and no D1-D5 stage is reached. Artifacts: `docs/work-order-ludo-flagship-2026-09-17.md`, `docs/ludo_flagship/DECISIONS.md`, `docs/ludo_flagship/MILESTONES.md`.
- 2026-09-18T03:23:41Z - Read-only recovery audit frozen from the external Alicia-D checkout at HEAD `ad203a9`: symlink and dirty inventory recorded; code/bag-inspected facts separated from operator/history runtime claims; no current serial device or relevant runtime observed; GraspGlue and invalid token scene state documented. D1-D5 remain unreached. Artifact: `reports/synria/recovered_real_arm_state_2026-09-17.md`.
- 2026-09-25T16:32:28Z - Reviewed the Isaac ROS 5.0 release against the flagship focus rule. Added a required visual sanity gate for physical Synria LeRobot datasets before amplification/fine-tuning, and recorded the deferred Isaac ROS 5.0 constraints: FoundationPose needs a measured RGB-D path, the current Orin NX is not an in-place Lyrical/JetPack 7.2 migration target, future nodes must avoid removed direct NITROS APIs, and FoundationStereo remains parked without calibrated stereo evidence. No D1-D5 stage changed. Artifacts: `docs/SYNRIA_GR00T_FINETUNE.md`, `docs/STACK_WATCHLIST.md`, `docs/notes/isaac_ros_5_0_review_2026-09-25.md`.
- 2026-10-08T02:46:00Z - Implemented and fake-validated the `synria_physical_v1` D1 recording path: local package namespace cleanup and repository hygiene guard; versioned physical state/action/image contract; isolated command-disabled leader-state launch configuration; operator-controlled recorder with lazy runtime dependencies, disposable smoke mode and final stills; eight quality gates; per-session provenance/summary/notes artifacts; aggregate 10/50/100 progress; and operator protocol/runbook. No hardware, serial port, camera, driver, launch file, or teleoperation was run. Candidate driver interfaces and limits remain unverified. D1 remains planned at 0/100 qualifying episodes. Artifacts: `docs/ludo_flagship/D1_DATASET_PROTOCOL.md`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`, `reports/synria/phase0a_safety_recovery.md`, `reports/synria/first_safe_motion.md`, `reports/ludo_flagship/data/D1_dataset_summary.json`.
- 2026-10-08 - WP1 added the physical Synria embodiment, committed/hash-matched D2 protocol gate, camera-linked operator EvalLog, frozen scoring and policy-ledger helper. Four fake-only tests pass; no hardware ran. D2 remains planned. Artifacts: `synria_lerobot/evaluation.py`, `docs/ludo_flagship/D2_EVAL_PROTOCOL.md`.
- 2026-10-08 - WP2 added bounded policy requests, inference/end-to-end latency records, contract validation, absolute and delta clamps, and opt-in command sinks that require verified limits. Sixteen fake-only safety tests pass. Hardware hold behavior and candidate step bounds remain unverified. Artifacts: `synria_lerobot/policy_client.py`, `config/synria_policy.json`.
- 2026-10-08 - WP3 added transactional engine planning, calibration/reachability files, guarded policy move execution and append-only camera-graded turns. Five fake tests cover success, failure, skips, reset-confirmed retries and policy faults. Empty physical calibration fields remain unverified; D3 remains planned. Artifacts: `synria_lerobot/turn_executor.py`, `config/synria_board_calibration.json`, `config/synria_reachable_squares.json`.
- 2026-10-08 - WP4 added OpenCV marker localisation, square-local colour detection, fixed-pad pip reading and committed accuracy gates. Each harness scored 24 synthetic images with accuracy 1.0; this is synthetic software validation only, not physical accuracy. Three gate/harness tests pass. Artifacts: `reports/ludo_flagship/perception/board_synthetic_accuracy.json`, `reports/ludo_flagship/perception/tokens_synthetic_accuracy.json`, `reports/ludo_flagship/perception/die_synthetic_accuracy.json`; reproducible fixture: `tests/test_synria_perception.py`. No hardware or camera was opened.
- 2026-10-08 - WP5 added a configured pick/drop/shake/invert/read state machine and full Ludo game runner using guarded policy actions. Six fake-only tests cover a game from initial state to winner, failed-attempt retry, unreadable die abort, operator abort, stale frames, phase failure, and D4 consecutive-success reset. Frozen statistics use `isaac/scripts/ludo_stats.py`. Physical roll parameters are intentionally empty pending operator verification; D4 and D5 remain planned. Artifacts: `synria_lerobot/game_runner.py`, `config/synria_roll.json`, `tests/test_synria_game_runner.py`.
- 2026-10-08 - WP6 removed the unused checkers stub, added D2–D5 operator runbooks and a preflight/session entry point, and completed integration safety checks (frozen retry schedule, hard response deadline, command-offer latency, operator interruption and artifact retention). The CI lint scope remains unchanged with 332 legacy scripts/isaac/scripts findings requiring non-mechanical review. Full software tests use only fakes and synthetic images; no device, camera, serial, driver, launch or teleoperation runtime was used. D2–D5 remain planned. Artifacts: `docs/ludo_flagship/D2_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/D3_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/D4_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/D5_OPERATOR_RUNBOOK.md`, `synria_lerobot/sessions.py`.
- 2026-10-08T03:31:02Z - Windows CI rejected unchanged protocol and accuracy-report text because Git's stored LF bytes differ from CRLF checkout bytes. The committed-text gate now permits only that line-ending conversion, while tests still reject changed content and mismatched protocol hashes. This is software compatibility validation only; no hardware ran. Artifacts: `synria_lerobot/evaluation.py`, `tests/test_synria_evaluation.py`.
- 2026-10-08T04:01:02Z - D1 recorder correction 1: delegated new dataset-root creation to upstream LeRobot, wrote the physical contract afterward, refused incompatible or incomplete existing roots, resumed matching datasets from their persisted episode count, and gave disposable smoke datasets a non-existing child path. Updated the optional dataset dependency to upstream 0.6 for Python 3.12 and newer while retaining core Python 3.10 compatibility. Fake-source regressions and real upstream 0.6.2 creation/resumption tests passed using temporary synthetic datasets only. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_physical_recorder.py`, `pyproject.toml`.
- 2026-10-08T04:06:31Z - D1 recorder correction 2: passed task labels inside each upstream frame dictionary and added idempotent dataset finalization on successful, cancelled, interrupted, failed, and partially initialized session exits. Cleanup attempts all acquired resources and preserves the original session error if another resource fails to close. Real upstream 0.6.2 synthetic-video recording, finalization, task-label reload, and fake failure-path regressions passed. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_physical_recorder.py`.
- 2026-10-08T04:12:39Z - D1 recorder correction 3: added configurable stored image width and height, converted BGR input to RGB and resized during capture, rejected incompatible image schemas on resume, and encoded final stills with the correct channel order. Each saved episode now records actual native and stored camera resolutions and source identities; session provenance validates and includes those capture facts. Corrected an existing camera-source type annotation without changing inference behavior. Fake captures and real upstream 0.6.2 synthetic-video reload tests verified dimensions, color order, stills, and provenance; full lint and type checks passed. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `synria_lerobot/physical_contract.py`, `synria_lerobot/quality_gates.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_physical_recorder.py`, `tests/test_cli_d1.py`.
- 2026-10-08T04:25:42Z - D1 recorder correction 4: added multi-episode sessions with persistent indices, explicit retry/discard after save failures, one-episode smoke sessions, and lightweight session results. An exclusive dataset lock and per-episode closed writer boundary protect append transactions; rollback restores small metadata and sidecar lengths and removes only recognized newly created recording files, without copying existing videos. Interrupted recovery retains the journal, lock, and pending frames and blocks continuation. Synthetic upstream 0.6.2 tests injected failures after data, metadata, and sidecar writes, verified exact prior-file preservation, and reloaded three unique episodes after retry or process resumption. Smoke episodes no longer contribute to qualifying progress or demonstration success, and duplicate summaries cannot count a resumed dataset twice. Camera setting changes require a separate dataset; resumed collection reuses the same summary directory. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `synria_lerobot/recording_transaction.py`, `synria_lerobot/quality_gates.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_recording_transaction.py`, `tests/test_physical_recorder.py`, `tests/test_quality_gates.py`.
- 2026-10-08T04:41:15Z - D1 recorder correction 5: added owned background ROS executors with depth-one subscriptions and latest-frame camera grabbers, retaining original arrival timestamps and surfacing worker failures. Bounded shutdown joins workers before destroying their resources. A source-staleness gate now checks host-monotonic sample ages, ROS header delay in the ROS clock domain, strictly increasing sample times, and derived-action timestamp lineage; missing legacy timing evidence fails closed. Saved episodes, capture provenance, operator output, and session summaries report achieved sample rate separately from requested rate, with configurable freshness thresholds in summary provenance. Fake threaded sources verified latest-only reads, no publishers, sticky errors, and teardown ordering; real upstream 0.6.2 synthetic datasets preserved float64 timestamps and failed exactly the staleness gate when delayed evidence was injected. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `synria_lerobot/physical_contract.py`, `synria_lerobot/quality_gates.py`, `physical_ai_lab/cli.py`, `tests/test_recording_sources.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_quality_gates.py`.
- 2026-10-08T04:45:14Z - D1 recorder correction 6: made the physical contract select seven position/gripper values or thirteen values including six reported joint velocities. Position-only ROS parsing ignores unused velocity arrays, including malformed or nonfinite data; optional leader actions remain position/gripper only. Required velocities are validated before entering recording, and each capture reads and validates the newest source state rather than reusing a preflight snapshot. Fake-source tests cover missing or lost velocities, unused invalid arrays, and no image capture or save after failed preflight. Real upstream 0.6.2 synthetic dataset tests verified both state shapes, matching quality records, and an empty dataset after a refused start. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/physical_contract.py`, `synria_lerobot/recorder.py`, `tests/test_physical_contract.py`, `tests/test_recording_sources.py`, `tests/test_physical_recorder.py`, `tests/test_lerobot_dataset_writer.py`.
- 2026-10-08T04:47:44Z - D1 recorder correction 7: made `next_state` the CLI, runbook, and protocol default for the operator-confirmed hardware-sync wiring where only the follower is connected to the PC. Corrected the prior leader-primary decision without rewriting it. Direct leader actions and the isolated read-only launch remain explicit options for an additional leader USB connection and a separate dataset. Fake CLI construction tests verified that the default creates no leader source and the explicit leader path remains available with positions-only parsing. No hardware, serial port, camera, driver, launch file, or teleoperation was run, and the existing teleoperation was not changed. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `tests/test_physical_recorder.py`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/D1_DATASET_PROTOCOL.md`, `docs/ludo_flagship/DECISIONS.md`.
- 2026-10-08T04:54:49Z - D1 recorder correction 8: added configurable nonnegative action lookahead, defaulting to one sample. Derived actions and their original timestamps come from follower frame i+k, clamped to the last frame; optional leader actions remain direct with effective lookahead zero. The contract, episode metadata, quality records, capture provenance, session summaries, and aggregate record configured/effective steps, nominal delay, and requested integer-valued rate. Resume rejects changed lookahead or rate, including disagreement with stored library metadata; summary generation refuses contradictory contract, operator-supplied, episode, or capture facts before writing artifacts. Fake tests cover zero, one, two, and beyond-tail horizons plus metadata corruption. Real upstream 0.6.2 synthetic tests recorded two episodes, closed, resumed a third, finalized, and reloaded three episodes for each action source with correct image shape and stored lookahead. Nominal delay is not a measured hardware timing claim. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/physical_contract.py`, `synria_lerobot/recorder.py`, `synria_lerobot/quality_gates.py`, `physical_ai_lab/cli.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_physical_contract.py`, `tests/test_physical_recorder.py`, `tests/test_quality_gates.py`, `tests/test_cli_d1.py`.
- 2026-10-08T05:12:45Z - D1 recorder correction 9: made recorder `--fps` mandatory and added a two-second incoming follower-state measurement before opening any dataset or camera. The measurement counts callbacks rather than cached reads, tracks maximum arrival gaps, checks state/header freshness, and refuses missing sources, worker failures, or requested rates above the observed rate. Required-velocity preflight also runs before dataset creation. Per-episode evidence retains callback count, interval, measured rate, and maximum gap, allowing distinct measurements on resumed runs without changing the dataset's requested rate. Physical summaries refuse missing or insufficient incoming-rate evidence. Fake clocks and callbacks covered repeated reads, stopped streams, bursts, stale headers, terminal worker faults, and startup cleanup; real upstream 0.6.2 synthetic datasets preserved different per-run measurements through resumption and session/aggregate summaries. The runbook records the vendor's 15 or 30 fps suggestion as guidance, not a measured source rate. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `synria_lerobot/physical_contract.py`, `synria_lerobot/quality_gates.py`, `tests/test_recording_sources.py`, `tests/test_physical_recorder.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_quality_gates.py`, `tests/test_cli_d1.py`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`.
- 2026-10-08T05:16:06Z - D1 recorder correction 10: isolated the optional USB-leader driver's absolute zero-calibration and demonstration inputs under disabled leader-only names, alongside the existing state and joint-command remaps. Command enablement remains false. Source-only tests parse the launch syntax without importing or executing it, assert exactly four remaps and one leader node, and exclude follower or teleoperation changes. The operator-supplied warning that zero calibration can switch torque off remains a reason for isolation, not a tested hardware behavior. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned; this software is implemented, unmeasured. Artifacts: `ros2_ws/src/synria_arm_bringup/launch/leader_state.launch.py`, `tests/test_synria_arm_bringup.py`.
- 2026-10-08T05:17:58Z - D1 recorder correction 11: removed the generic database/screen-pointer term from the hygiene blacklist while preserving the other prohibited names, session-file rule, and runtime-dependency allowlist. Regression tests accept ordinary pointer code and reject every remaining prohibited name case-insensitively. Targeted hygiene tests and repository lint, type, and hygiene checks passed. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned. Artifacts: `scripts/check_repo_hygiene.py`, `tests/test_repo_hygiene.py`.
- 2026-10-08T05:27:04Z - D1 recorder correction 12: aligned the operator runbook and protocol with required gripper/rate settings, configurable image size and action lookahead, follower-only hardware-sync defaults, optional isolated USB-leader capture, multi-episode retry/discard flow, and consistent resumption into one dataset/session summary. Documented a separate guarded Python 3.12 recording environment, original session metadata restoration, the disposable smoke episode's lack of retained visual evidence or automatic gates, and first-retained-episode review before scaling. README wording now distinguishes fake sources and upstream 0.6.2 synthetic-dataset checks from hardware validation. Repository links, shell syntax, and recorder/summary flag consistency were checked statically without executing the examples. No hardware, serial port, camera, driver, launch file, or teleoperation was run. D1 remains planned at zero qualifying physical episodes; this software is implemented, unmeasured. Artifacts: `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/D1_DATASET_PROTOCOL.md`, `docs/ludo_flagship/timeline.jsonl`, `README.md`.
- 2026-10-08T05:34:46Z - D1 recorder correction 13: added fail-closed publisher-count snapshots for the default joint-command and policy-target topics plus additive configured absolute topics. Checks run after state preflight before dataset/camera construction and before each episode; refusals preserve recorder state. Graph errors, invalid counts, and terminal source failures refuse recording without creating publishers. Required operator-declared state-source kind, follower topic, and guarded topics now accompany episode/capture evidence and session/aggregate summaries; missing or conflicting physical-source evidence is refused. Fake graphs cover default/custom topics, late publishers, query failures, and resource cleanup. Upstream 0.6.2 synthetic datasets preserve both declared source kinds and distinct measured-rate evidence across resumed runs. The runbook prohibits the operator-confirmed torque-releasing startup default, gives an explicit unchanged-torque standalone candidate only for future authorized preflight, and requires operator-verified read-only configuration for the alternative source. Graph discovery remains a best-effort snapshot, not a hardware safety interlock. No hardware, serial port, camera, driver, launch file, or teleoperation was run or changed. D1 remains planned at zero qualifying physical episodes; this software is implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `synria_lerobot/physical_contract.py`, `synria_lerobot/quality_gates.py`, `physical_ai_lab/cli.py`, `tests/test_recording_sources.py`, `tests/test_physical_recorder.py`, `tests/test_quality_gates.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_cli_d1.py`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/D1_DATASET_PROTOCOL.md`.
- 2026-10-08T05:59:55Z - Integration WP0 merged the hardened D1 recording branch into the D2–D5 software branch with both histories retained. Append-only activity, decision, and timeline entries from both branches were preserved; overlapping camera-source type declarations were consolidated without changing runtime behavior. The merged tree passed repository lint, type, and hygiene checks and 993 fake/synthetic software tests, with 52 optional tests skipped. No hardware, serial port, camera, driver, bridge, launch file, or teleoperation was run. D1–D5 remain planned; these capabilities are implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `synria_lerobot/physical_contract.py`, `synria_lerobot/policy_client.py`, `docs/ludo_flagship/DECISIONS.md`, `docs/ludo_flagship/timeline.jsonl`.
- 2026-10-08T06:08:02Z - Integration WP1 replaced independently configured step deltas with six joint-speed limits and one gripper-speed limit multiplied by the required session command period. Move and roll loops reject a conflicting period. Command sinks require explicit motion opt-in plus operator verification of both position/gripper limits and policy safety settings; malformed verification markers cannot become truthy strings. Each policy requires an explicit response timeout in its session and ledger recipe cell, with no shared timeout default. Session provenance preserves the applied speeds, period, deadline, and verification fields; historical policy rows remain unchanged. Fake tests cover unequal periods, each axis, invalid and boolean inputs, derived overflow/underflow, dual verification gates, adapter refusal, timeout propagation, and ledger preservation. The repository suite passed 1092 tests with 52 optional tests skipped; lint, typing and hygiene checks passed. Candidate speeds, response deadlines, cadence and controlled hold remain unverified on hardware. No hardware, serial port, camera, driver, bridge, launch file, or teleoperation was run. D1–D5 remain planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/policy_client.py`, `synria_lerobot/sessions.py`, `synria_lerobot/evaluation.py`, `synria_lerobot/quality_gates.py`, `synria_lerobot/turn_executor.py`, `synria_lerobot/game_runner.py`, `config/synria_policy.json`, `config/synria_session.json`, `tests/test_synria_policy_client.py`, `tests/test_synria_sessions.py`, `tests/test_synria_evaluation.py`, `docs/ludo_flagship/POLICY_LEDGER.md`.
- 2026-10-08T06:16:09Z - Integration WP2 replaced JSON pixel lists with a shared bounded wire codec for two raw uint8 RGB images, encoded as base64 with explicit shape, dtype and color metadata. Both image allocations are validated before decoding; request/response byte caps, structural limits, strict base64, finite JSON and duplicate-key checks reject malformed inputs. The HTTP client returns request-local encoding/response-decoding timings, preserving inference and end-to-end fields without shared timing state or invented server image-decode measurements. Synthetic tests round-trip two 224×224 views, reject invalid/oversized data before network or image allocation, and isolate concurrent request timings through mocked HTTP. The repository suite passed 1145 tests with 52 optional tests skipped; lint, typing and hygiene checks passed. No real server, network request, hardware, serial port, camera, driver, bridge, launch file, or teleoperation was run. Transport performance remains unmeasured and D1–D5 remain planned. Artifacts: `synria_lerobot/policy_codec.py`, `synria_lerobot/policy_client.py`, `tests/test_synria_policy_codec.py`, `tests/test_synria_policy_client.py`, `docs/ludo_flagship/D2_OPERATOR_RUNBOOK.md`.
- 2026-10-08T06:42:11Z - Integration WP3 added a lazy read-only-first ROS session adapter using the existing latest-state and RGB camera interfaces. Graph preflight requires both configured trajectory action servers, rejects standalone follower drivers across namespaces and unsafe/competing publishers, and pins the session's own policy endpoint identity. Motion requires both verified safety files, an operator-verified physical gripper mapping, observed disarmed startup, recorded leader-sync-OFF confirmation and a fresh manual arming transition. Six-joint policy targets and the separately clamped gripper action use only configured allowed paths; direct joint commands, bridge arming and arm trajectory goals are never published. The command period cannot be shorter than the configured bridge move time and is anchored after successful publication; clamps use the final measured state, with local armed/health checks serialized at command submission. Eligible fault/exit holds send one fresh measured arm target before bounded gripper-cancellation waits, without gripper position commands or torque-off. Owned gripper cancellation is bounded, terminal outcomes are recognized, and deferred callbacks cannot affect a later goal; unresolved outcomes or live workers retain owned resources and report cleanup failure. Sessions now perform actual read-only preflight without motion opt-in, retain source/rate/bridge/sync provenance, and attempt all final evidence writes despite cleanup faults. A synthetic 20-trial session produced camera-linked grades, stills, EvalLog and frozen statistics using fake ROS, fake sources and a stub policy. The repository suite passed 1234 tests with 52 optional tests skipped; the offline upstream 0.6.2 synthetic-dataset suite passed 34 tests, and lint, typing and hygiene checks passed. No hardware, serial port, camera, ROS runtime, driver, bridge, launch file or teleoperation was run. Graph snapshots and observed arming commands are not a hardware interlock or independent bridge acknowledgment; physical action names, gripper mapping, bridge timing and cancellation/hold behavior remain operator-unverified. D1–D5 remain planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/ros_adapter.py`, `synria_lerobot/sessions.py`, `synria_lerobot/physical_contract.py`, `config/synria_ros_adapter.json`, `config/synria_session.json`, `tests/test_synria_ros_adapter.py`, `tests/test_synria_sessions.py`, `docs/ludo_flagship/D2_OPERATOR_RUNBOOK.md`.
- 2026-10-08T07:31:07Z - Integration WP6 added a committed, hash-bound diagnostic probe template, authoritative finalized episode metadata checks and a complete disjoint training/held-out partition before training. The per-save hook records every finalized checkpoint's policy/step/time and dataset/checkpoint/probe identity, masks padding, reports six joint errors in radians and gripper error in metres, rechecks inputs after prediction, and retains immutable failed evaluations with timeline errors. Output guards prevent reports from modifying hashed inputs. Optional physical probes reuse the guarded session path, preserve every operator-graded attempt/failure/abort, and sample both RGB views throughout each trial with external WebM files, timestamps, achieved rate and label/end-frame linkage. Missing clips fail diagnostics without discarding labels; camera faults block pending normal offers and live workers retain source resources. A static local playback page shows every checkpoint, step/time curves and fixed-trial clips side by side without selecting a policy. Fifty-five focused synthetic tests include five scripted-improvement checkpoints, malformed evidence, encoder/source failures, retries, bounded cleanup and HTML escaping; a generated video file was encoded/read without a camera. The full suite passed 1289 tests with 53 optional tests skipped; 35 offline upstream 0.6.2 tests passed, including real finalized episode metadata, and lint/type/hygiene checks passed. No training, hardware, serial port, camera device, ROS runtime, driver, bridge, launch file or teleoperation was run. Actual operator probe choices are unconfigured; serving identity is operator-declared until server attestation is implemented. Probes are diagnostic only, never D2 evaluation or policy selection. D1–D5 remain planned; this software is implemented, unmeasured. Artifacts: `synria_lerobot/checkpoint_eval.py`, `config/synria_checkpoint_probes.json`, `scripts/playback_synria_training.py`, `tests/test_synria_checkpoint_eval.py`, `tests/test_checkpoint_eval_lerobot.py`, `docs/ludo_flagship/CHECKPOINT_PROBE_RUNBOOK.md`.
- 2026-10-08T07:35:00Z - Integration WP6 review follow-up made synthetic symbolic-link fixtures skip only unsupported or permission-denied creation, including Windows privilege error 1314; unrelated filesystem errors still fail. The camera-fault fixture now waits for the worker's recorded error before returning its fake policy response, without changing production behavior or adding sleeps. Seventeen targeted cases passed five consecutive runs, and final repository acceptance passed 1293 tests with 53 optional tests skipped; lint, typing and hygiene remained green. This is test portability and synchronization evidence, not a diagnosis of an observed remote CI failure or a hardware result. Artifact: `tests/test_synria_checkpoint_eval.py`.
- 2026-10-08T07:55:12Z - Integration WP4 added a thin local upstream ACT training entry point with required physical-contract, cadence, per-policy timeout, seed and step inputs. Committed/hash-matched probes and the complete held-out/training split are validated before model construction; normalization aggregates only selected training-episode statistics. The wrapper calls upstream optimizer-update and checkpoint-save APIs, preserves the D1 image/state/action schema and recorded lookahead, and records dataset/probe/contract/recipe/host/source-version evidence. Every successful periodic/final unique-step save invokes the diagnostic hook; raw checkpoints stay outside git, partial saves remain explicitly unusable without a qualifying hash, and each optimization run receives one policy-ledger row including failures and explicit N/A when no checkpoint exists. Primary training/evaluation errors survive secondary manifest/ledger write failures. The optional dependency now uses upstream 0.6's training extra on Python 3.12. A temporary fake-source D1 dataset supported two actual offline CPU updates, two saved/evaluated checkpoints and strict local model plus saved-normalizer reload; held-out sentinel data was excluded from training statistics. Forty-three offline upstream tests and 1332 repository tests passed, with 61 optional tests skipped in the base environment; lint, typing and hygiene checks passed. CI's test step now has a ten-minute bound, per-test output, stack-dump diagnostics and slow-test durations because prior Windows runs remained pending for over an hour without available partial logs; this is diagnostic instrumentation, not a claimed hang fix. No physical dataset training, hardware, serial port, camera device, ROS runtime, driver, bridge, launch file or teleoperation was run; accelerators were hidden for the tiny synthetic tests. No policy was selected from probes, and D1–D5 remain planned. This software is implemented, unmeasured. Artifacts: `synria_lerobot/act_training.py`, `scripts/train_synria_act.py`, `config/synria_act_training.json`, `tests/test_synria_act_training.py`, `tests/test_synria_act_training_real.py`, `docs/ludo_flagship/ACT_TRAINING_RUNBOOK.md`, `.github/workflows/ci.yml`.
- 2026-10-08T08:01:27Z - Integration WP4 review identified a goal-observability blocker: upstream ACT consumes configured state/images, not task text; the existing executor supplies planned target coordinates and token identity only in text, with no visual goal cue declared by the physical contract. Run/checkpoint metadata and the training runbook now explicitly mark these checkpoints ineligible for varying-target D2–D5 motion. Serving integration is deferred pending an operator-approved observable-goal design or prospective restricted task scope; no goal features or new server were added. Verbose codec rejection tests received short case identifiers while retaining the same large payloads and assertions; this limits log size and does not establish the cause of pending Windows runs. Artifacts: `synria_lerobot/act_training.py`, `docs/ludo_flagship/ACT_TRAINING_RUNBOOK.md`, `tests/test_synria_act_training_real.py`, `tests/test_synria_policy_codec.py`.
- 2026-10-08T08:38:28Z - D1 still correction item 1 preserves copy-owned native RGB alongside each latest resized capture and pins only the final accepted front sample for the pending episode. Dataset image features and stored dimensions are unchanged; native pixels are not retained per dataset frame. Stop, hard-cap rejection and save retry cannot substitute a newer camera frame. The writer validates native dimensions/source/timestamp before its existing transaction, and capture/session provenance records the still resolution and exact source stamp; legacy records without this evidence remain explicitly unknown. Fake buffer-reuse and cap tests plus offline upstream 0.6.2 tests verify a 640×480 saved JPEG with unchanged 224×224 dataset images, RGB values, timestamp linkage and late-failure rollback/retry. The repository suite passed 1347 tests with 62 optional tests skipped; the upstream writer suite passed 40 tests, and lint, typing and hygiene passed. No hardware, serial port, camera device, ROS runtime, driver, bridge, launch file or teleoperation was run. D1–D5 remain planned and this software remains implemented, unmeasured; varying-target serving integration remains blocked. Artifacts: `synria_lerobot/physical_contract.py`, `synria_lerobot/recorder.py`, `synria_lerobot/quality_gates.py`, `tests/test_physical_recorder.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_quality_gates.py`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/D1_DATASET_PROTOCOL.md`.
- 2026-10-08T09:08:20Z - Roll-first item 1 added exactly three fixed-scene task definitions with unconfigured operator-timed windows: die_into_cup, roll_and_dump and cup_return. An immutable per-task snapshot binds instruction, exact operator success rule, scene requirements and window to a canonical hash; the physical contract derives its recording text and duration bounds from that snapshot without file I/O. The recorder hard cap follows the selected maximum, and dataset creation/resume, episode/capture/quality metadata, session summaries, aggregates and training/probe contract reconstruction reject absent or conflicting task identity rather than guessing a default. Different datasets can retain different declared windows. Prospective decisions and milestones now defer token moves and any goal-conditioning design until the roll works; D1's episode target and D2's 14-of-20 threshold are unchanged. CLI task-id selection is the next package; until bound, the recorder entry point fails closed without an explicit configured snapshot. Synthetic checks passed 1383 repository tests with 67 optional tests skipped; real dataset/metadata tests passed 46 cases on released upstream 0.6.1 and 46 on the local 0.6.2 development checkout, including task/text/window/hash/legacy refusal, resume and saved task-label agreement. Lint, typing and hygiene passed. Actual ACT training was not run in this package: the known released-0.6.1 checkpoint signature difference is reserved for the training compatibility package. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. All real task windows remain null; no physical task timing or success is claimed. D1–D5 remain planned and software is implemented, unmeasured. Artifacts: `config/synria_tasks.json`, `synria_lerobot/task_registry.py`, `synria_lerobot/physical_contract.py`, `synria_lerobot/recorder.py`, `synria_lerobot/quality_gates.py`, `tests/test_task_registry.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_quality_gates.py`, `docs/ludo_flagship/DECISIONS.md`, `docs/ludo_flagship/MILESTONES.md`.
- 2026-10-08T09:26:04Z - Roll-first item 2 binds the recorder's required task-id to the fixed-scene registry before any temporary directory, ROS source, dataset or camera is opened. Qualifying instruction, scene declaration and duration bounds come only from the selected snapshot; unknown tasks, unconfigured timing and CLI duration overrides are refused. Disposable smoke preserves the original snapshot/hash, including null timing, while recording a separate nonqualifying purpose and explicit 20-second window override. Strict boolean/purpose checks, streamed resume-sidecar validation and summary/aggregate checks prevent cross-purpose mixing or count relabeling. Training, checkpoint evaluation, sessions, the direct ROS adapter and motion sink creation reject disposable contracts. The existing native final-still path and configured dataset image dimensions are unchanged. Synthetic acceptance passed 1431 repository tests with 69 optional tests skipped, plus 51 writer/metadata tests on released upstream 0.6.1 and 51 on the local 0.6.2 development checkout; lint, typing and hygiene passed. No actual ACT training was run; the released checkpoint API compatibility fix remains a separate package. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Real task timing remains unset, D1–D5 remain planned, and this software is implemented, unmeasured. Artifacts: `synria_lerobot/task_registry.py`, `synria_lerobot/physical_contract.py`, `synria_lerobot/recorder.py`, `synria_lerobot/quality_gates.py`, `tests/test_task_registry.py`, `tests/test_lerobot_dataset_writer.py`, `tests/test_physical_recorder.py`, `tests/test_quality_gates.py`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/D1_DATASET_PROTOCOL.md`.
- 2026-10-08T09:31:07Z - Roll-first item 3 defines separate collection protocols for die_into_cup, roll_and_dump and cup_return, with fixed scene/reset conditions, permitted die variations, camera-backed operator pass/fail rules and task-specific registry timing. The common D1 protocol now links those skills and removes usable superseded token-task instructions. Quality-valid failures remain retained and may count under the existing D1 gates; disposable smoke never counts. The roll-and-dump protocol requires the operator to observe the no-cup-drop condition throughout the episode, since a final still cannot prove that history. Real windows remain unset pending operator timing and a prospective decision. Documentation and registry consistency checks only were performed; no hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. D1–D5 remain planned and the software is implemented, unmeasured. Artifacts: `docs/ludo_flagship/DIE_INTO_CUP_PROTOCOL.md`, `docs/ludo_flagship/ROLL_AND_DUMP_PROTOCOL.md`, `docs/ludo_flagship/CUP_RETURN_PROTOCOL.md`, `docs/ludo_flagship/D1_DATASET_PROTOCOL.md`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`.
- 2026-10-08T09:34:00Z - Roll-first item 3 verification: all local links in the five protocol/runbook files, task IDs and null windows, limitation sentences, removed token-square instructions and timeline JSON passed static checks. Forty-five existing synthetic registry tests, the repository hygiene checker and whitespace checks passed. No hardware-facing execution was performed; this confirms document consistency only. Artifacts: `tests/test_task_registry.py`, `docs/ludo_flagship/D1_DATASET_PROTOCOL.md`.
- 2026-10-08T09:41:56Z - Roll-first item 4 repaired checkpoint-save compatibility with released upstream 0.6.1 and the local 0.6.2 development checkout. The existing training wrapper now unwraps the model and inspects the save function's named parameters, passing accelerator only when it is explicitly keyword-capable; a generic keyword receiver is not treated as support. Save failures propagate once, without TypeError retry or masking, into the unchanged partial-checkpoint, diagnostic-hook and one-row policy-ledger flow. Existing dependency constraints and installed-version manifest fields were verified and retained. Pure API-shape/error tests passed, including released/development signatures, generic keywords, positional-only parameters and internal TypeError identity. Each installation passed all eight real tiny CPU training cases, including two updates, both checkpoint hooks and strict local model plus saved-normalizer reload, with installed version asserted in run/checkpoint manifests. Combined synthetic writer/metadata/training acceptance passed 59 cases on each installation; the repository suite passed 1436 tests with 69 optional tests skipped, and lint, typing, hygiene and diff checks passed. These runs hid accelerators, stayed offline and used temporary synthetic datasets only. No physical policy was trained, no serving or motion eligibility changed, and no hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. D1–D5 remain planned and software remains implemented, unmeasured. Artifacts: `synria_lerobot/act_training.py`, `tests/test_synria_act_training.py`, `tests/test_synria_act_training_real.py`, `docs/ludo_flagship/ACT_TRAINING_RUNBOOK.md`.
- 2026-10-08T10:00:09Z - Roll-first item 5 adds a local HTTP server for one finalized, hash-bound ACT checkpoint and its saved normalizers. A required trainer completion receipt binds every manifest field, full task/contract snapshot, dataset/probe identity, step and command cadence; evaluated status confirms diagnostic completion only, with no metric threshold or policy selection. The current registry must match the trained fixed-scene task. Requests use bounded uint8 RGB transport and exact task text/contract, preserve request identity/timestamps, reject unobserved goals before queue/reset mutation, and offer chunk slots 0,q,2q for the recorded command period. Canonical JSON identity accepts reordered keys while rejecting boolean/number substitutions. Local loading checks the tree before and after model/processor loading, permits only default registered ACT processors and confined safetensors state, and refuses custom imports or pretrained-backbone downloads before upstream constructors. New manifests expose physical feature shapes and fixed-scene eligibility for only the trained roll task; varying-target eligibility and text conditioning remain false. The metadata endpoint and bounded client helper expose checkpoint/task/contract/cadence/shape and per-policy timeout evidence. Forty-seven stub/refusal/localhost cases passed. The repository suite passed 1483 tests with 69 optional tests skipped; each upstream installation passed 59 synthetic writer/metadata/training cases, including two actual CPU updates, saved-normalizer reload and serving the finalized checkpoint over localhost. Lint, typing, hygiene, CLI help and whitespace checks passed. Released 0.6.1 and the local 0.6.2 development checkout remain distinct installation evidence. No physical dataset training, hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Real timing and motion safety remain operator-unverified; D1–D5 remain planned and software is implemented, unmeasured. Artifacts: `synria_lerobot/policy_server.py`, `scripts/serve_synria_policy.py`, `synria_lerobot/policy_codec.py`, `synria_lerobot/policy_client.py`, `synria_lerobot/act_training.py`, `tests/test_synria_policy_server.py`, `tests/test_synria_act_training_real.py`, `docs/ludo_flagship/ACT_TRAINING_RUNBOOK.md`.
- 2026-10-08T10:32:25Z - Roll-first item 6 adds a standalone three-skill runner in the registered die_into_cup, roll_and_dump, cup_return order, with three receipt- and endpoint-bound policies sharing one guarded source adapter and command sink. Explicit per-policy budgets, timeouts and common cadence are checked before sources open; each budget follows held readiness confirmation and ends in hold before a task-specific camera-linked label, never automatic success. Failed, declined and aborted attempts retain evidence and stop the next skill. Native front JPEGs preserve their source timestamps while policy images stay resized RGB. Operator die input is the default; optional die perception requires committed accuracy evidence with matching measured image dimensions and the harness's BGR convention. Legacy token-motion session routes are refused before opening sources; standalone roll completion does not advance D4 or D5. Diagnostic probes now require prospective fixed-task/full-contract/scene registration and use the same attested executor while retaining both full-trial camera clips, every failure and separate diagnostic-only reporting. Old square-based probe definitions cannot silently qualify. Fake ROS, synthetic images and localhost stub endpoints verified one permitted publisher, no arming/direct-command publisher, readiness boundaries, native 640×480 evidence with unchanged stored images, failures, aborts, cadence and cleanup. The repository suite passed 1540 tests with 69 optional tests skipped; released upstream 0.6.1 and the local 0.6.2 development checkout each passed 59 synthetic dataset/metadata/tiny CPU-training-and-serving tests. Lint, typing, hygiene and parser-help checks passed. No physical policy, hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Physical timing, task success and safety remain unverified; D1–D5 remain planned and software is implemented, unmeasured. Artifacts: `synria_lerobot/sessions.py`, `synria_lerobot/turn_executor.py`, `synria_lerobot/game_runner.py`, `synria_lerobot/ros_adapter.py`, `synria_lerobot/evaluation.py`, `synria_lerobot/checkpoint_eval.py`, `synria_lerobot/perception.py`, `tests/test_synria_roll_skills.py`, `tests/test_synria_ros_adapter.py`, `tests/test_synria_checkpoint_eval.py`, `docs/ludo_flagship/D4_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/CHECKPOINT_PROBE_RUNBOOK.md`.
- 2026-10-08T10:39:16Z - Roll-first item 6 review corrected repeated diagnostic attempts on one command path: the current attempt now reuses one abort boundary guard instead of nesting another wrapper. A synthetic regression constructs 100 successive executors on one path, verifies the same underlying sink and exactly one current abort check per command boundary, repeats execution, blocks a pending abort before publication and forwards hold once. The final repository suite passed 1541 tests with 69 optional tests skipped; 199 focused roll/probe/fake-ROS cases and exact lint, typing, hygiene and whitespace checks passed. The previously recorded 59-case upstream results remain applicable because the dataset, checkpoint, training and serving implementation and optional fixtures did not change in this review correction. No hardware-facing execution occurred, and all milestone/status claims are unchanged. Artifacts: `synria_lerobot/turn_executor.py`, `tests/test_synria_roll_skills.py`.
- 2026-10-08T14:55:53Z - Roll-first item 7 prospectively registers the first D2 task as die_into_cup, retaining the 20-trial/14-success template threshold and existing committed-byte/hash gate. The completed protocol binds the full task/contract/window, chosen checkpoint, per-policy timeout, cadence, command budget and ordered fixed scenes before any source opens. A dedicated D2 route reuses the attested fixed-skill executor without board coordinates or goal text; native front-camera labels remain separate from optional yes/no/unknown funnel observations. EvalLog retains original object labels, unknown outcomes, execution faults, aborted/declined attempts and reset interruptions; only completed execution plus a success label qualifies an attempt, and incomplete or noncompleted campaigns cannot pass. Fixed statistics report first-try rate, observed/unknown funnel counts and separate object/execution failure categories. Legacy token logs remain readable, while new token-motion D2 sessions are refused. Cleanup attempts all callbacks and final evidence writes on interruption. Eighteen focused registration/scoring/cleanup cases and ten localhost/fake-ROS integration cases passed, including 20 graded trials with 14 successes, native 640×480 JPEGs and only the configured policy publisher/gripper action. Static lint, typing, hygiene and whitespace checks passed; full independent CI and optional-library verification follow before committing. Item 6's Ubuntu fake-roll CI failure was deterministically reproduced with mismatched source/runner clocks; shared clock injection and fake epochs 3 and 100 now test freshness and cadence consistently, without changing production defaults. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Real windows and physical safety remain unverified; D1–D5 remain planned and software is implemented, unmeasured. Artifacts: `docs/ludo_flagship/D2_EVAL_PROTOCOL.md`, `docs/ludo_flagship/D2_OPERATOR_RUNBOOK.md`, `synria_lerobot/evaluation.py`, `synria_lerobot/sessions.py`, `synria_lerobot/ros_adapter.py`, `tests/test_synria_fixed_evaluation.py`, `tests/test_synria_fixed_evaluation_ros.py`, `tests/test_synria_ros_adapter.py`.
- 2026-10-08T15:00:52Z - Roll-first item 7 final independent verification passed 1570 repository tests with 69 optional tests skipped, all 59 synthetic dataset/metadata/tiny CPU-training-and-serving cases on released upstream 0.6.1, and exact lint, typing, hygiene and whitespace checks. Independent source review passed 172 fixed/historical evaluation, probe, registry and session cases. The D2 runbook now uses distinct preflight and motion output directories so the retained read-only report cannot block the qualifying session. These checks used fakes, temporary synthetic data and localhost only; no hardware-facing execution occurred. Real task timing and safety remain unverified, D1–D5 remain planned, and software remains implemented, unmeasured. Artifacts: `tests/test_synria_fixed_evaluation.py`, `tests/test_synria_fixed_evaluation_ros.py`, `docs/ludo_flagship/D2_OPERATOR_RUNBOOK.md`.
- 2026-10-08T15:19:25Z - Roll-first item 8 completes the operator path across separate task-bound D1 datasets, frozen diagnostic probes, upstream ACT training, finalized-checkpoint serving, the first die-into-cup D2 evaluation and the standalone three-skill roll. Runbooks retain next-state actions, required measured-rate-compatible FPS, lookahead, explicit image sizes, native final stills and operator-timed registry windows with no qualifying defaults. Candidate MoveIt/bridge/manual arming and disarm commands are labeled unverified; the one-degree-per-control-cycle write cap must not be raised without a recorded operator decision. One-shot hold/disarm is not proof of stopping an accepted trajectory; the site/controller stop procedure remains required. Training owns the one policy-ledger row; evaluations append references and owner decisions rather than duplicate it. The existing prospective 2026-10-08 decision and stage thresholds are preserved, and all real windows remain null. A new optional acceptance test actually records two synthetic die-into-cup episodes, passes their gates, freezes one held-out episode and step-2 policy selection before training, performs two CPU updates and both checkpoint hooks, reloads saved normalizers, serves that checkpoint through 20 fake-ROS trials with 14 scripted success labels, then runs all three skills. The roll uses the actual synthetic-trained die-into-cup checkpoint plus two clearly identified task-bound stub models, not three physically trained policies. Independent final code checks passed 1571 repository tests with 70 optional tests skipped, all 60 combined optional cases on released package-index LeRobot 0.6.1, and the same 60 on the separate local 0.6.2 development checkout. Exact lint, typing, hygiene and whitespace checks passed. A bounded CPU-only released-library CI job was added without changing the existing platform matrix or ROS build. Item 7's Windows protocol-hash failures were diagnosed as default-text-encoding conversion in fixtures; explicit UTF-8 I/O and a simulated cp1252 regression repair the fixture while preserving production committed-byte/hash checks. No attributes rule, renormalization, amend or history rewrite was used; the new CI revision has not yet been remotely verified. Documentation links, syntax-only command checks and append-only ledger checks passed. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Physical task success, timing and safety remain unverified; D1–D5 remain planned and all new software remains implemented, unmeasured. Artifacts: `tests/test_synria_roll_acceptance_real.py`, `tests/test_synria_fixed_evaluation.py`, `tests/test_synria_act_training_real.py`, `.github/workflows/ci.yml`, `README.md`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/ACT_TRAINING_RUNBOOK.md`, `docs/ludo_flagship/CHECKPOINT_PROBE_RUNBOOK.md`, `docs/ludo_flagship/D2_OPERATOR_RUNBOOK.md`, `docs/ludo_flagship/DECISIONS.md`, `docs/ludo_flagship/MILESTONES.md`.
- 2026-10-08T17:35:00Z - Add a separate positive, finite first-state discovery wait (default 10 seconds) and --state-startup-timeout-s for follower and optional leader subscriptions. Missing first-state errors name the topic and wait and ask the operator to check the running source and shared ROS domain. The operator reported a healthy standalone subscriber receiving its first message 0.83 seconds after node creation during the 2026-10-08 bench smoke investigation; this is an operator-reported observation, not measured evidence produced or independently verified by this change. The one-second post-startup source timeout, rate-measurement freshness and callback-gap checks, camera behavior and shutdown timeouts are unchanged. The runbook documents startup troubleshooting and a preview process retaining a camera after its window closes. Fake-clock tests cover delayed discovery, missing samples, invalid waits, unchanged staleness and CLI forwarding. Exact CI lint, typing and hygiene checks passed; 1587 repository tests passed with 70 optional tests skipped, and all 60 released-library synthetic dataset/training/serving cases passed separately. No hardware, serial port, camera device, ROS runtime, driver, bridge, launch file or teleoperation was run. Software remains implemented, unmeasured; D1 remains planned and README labels are unchanged. Artifacts: `synria_lerobot/recorder.py`, `tests/test_recording_sources.py`, `tests/test_physical_recorder.py`, `docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md`.
- 2026-10-10T05:47:17Z - Close out the recording base before console development. The working tree and stash inventory were empty; local and remote main both pointed to cd8a165. The D1 and D2 software branches were fully contained in main, while startup fix 871d07d remained one commit ahead and unmerged. Create teleop-console from main and retain that fix with normal merge be97d76, preserving its append-only evidence and owner attribution. Main's latest remote CI run 37803405927 succeeded. Fresh local checks passed lint, typing across 62 source files, repository hygiene, and 1587 repository tests with 70 optional tests skipped; the four released-library acceptance files passed all 60 cases using Python 3.12.3, LeRobot 0.6.1, CPU tensor runtime 2.11.0 and ffmpeg 6.1.1. Dependency consistency also passed. These counts supersede the older 1571-test baseline for this merged base; the previously committed roll workflow already recorded 70 skips and 60 optional cases. All three task windows remain unset, D1 stays planned at 0/100 qualifying episodes, and no unfinished work or recorded data was altered. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Software remains implemented, unmeasured. Artifacts: `synria_lerobot/recorder.py`, `.github/workflows/ci.yml`, `config/synria_tasks.json`, `tests/test_lerobot_dataset_writer.py`, `tests/test_checkpoint_eval_lerobot.py`, `tests/test_synria_act_training_real.py`, `tests/test_synria_roll_acceptance_real.py`.
- 2026-10-10T06:15:37Z - Implement the local Synria Teleop Console over the shared read-only recording builder, preserving the reference terminal path, startup discovery fix, preflight checks, task windows, transaction ownership and quality thresholds. Named sessions retain exact settings; SQLite catalogs authoritative dataset sidecars with append-only events, rotating backups, individual recovery blocks and recoverable trash/purge. Preview reads existing latest samples; offline frame-exact review pairs both cameras with stored state/action rows. Exclusions use a shared sibling log; summaries remove excluded episodes and refuse stale evidence, while training fails closed on active exclusions rather than weakening frozen held-out checks. Demo has an explicit nonqualifying purpose, separate storage and synthetic timing; summary, training, serving and evaluation refuse it. Physical smoke runs the shared preflight then starts its existing 20-second temporary capture, retains review until close and audits disposal; this behavior was fake-tested only. No physical task window was inferred or set. Independent isolated gates passed 1627 foundation tests with 70 skips and 60 released-library cases, then 1641 catalog tests with 70 skips, then 1670 web-snapshot tests with 70 skips. A separate handle-lifetime correction closes backup targets and failed constructor connections explicitly, with four regression cases; its isolated snapshot passed 1674 tests with 70 skips. The final working tree passed 1674 tests with 71 skips in 48.29 seconds; skips comprise 47 optional dataset-library, 6 optional tensor-library and 18 absent vendor-asset cases. All five released-library CPU acceptance files passed 61 cases without skips in 49.68 seconds using Python 3.12.3, LeRobot 0.6.1 and CPU tensor runtime 2.11.0. Exact lint, typing across 70 files, hygiene and whitespace gates passed; all 20 touched/new Python files passed docstring and Python 3.10 syntax audits. The installed demo entry point served its page and state over ephemeral loopback HTTP and exited cleanly; an already-installed browser captured the labeled synthetic screenshot. Acceptance records two real-format synthetic episodes, checks playback against upstream rows, refuses physical downstream use, tests curation, reloads before irreversible purge and checks deletion/tombstones. Decisions retain editable repository configuration, fail-closed training curation and transient smoke ownership. Follow-up remains operator review before physical use, prospective task timing, physical source/camera performance, a newly registered curated training partition and manual checks for evidence whose identifier differs from the session slug. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. All new capabilities remain implemented, unmeasured; D1 remains at 0/100 qualifying episodes and D1–D5 remain planned. Artifacts: `synria_lerobot/console/`, `synria_lerobot/exclusions.py`, `tests/test_console_acceptance_real.py`, `.github/workflows/ci.yml`, `docs/ludo_flagship/TELEOP_CONSOLE.md`, `docs/assets/synria-teleop-console-demo.png`, `docs/ludo_flagship/DECISIONS.md`.
- 2026-10-10T07:14:56Z - Added documented Synria recording presets to the new-session form, preserving custom scalar values and the existing recorder validation. Dropdowns cover state topics, 15/30 FPS, 224-pixel dimensions, one-frame lookahead, a 10-second startup wait and 10/50/100-episode targets; actual gripper/source/camera identities remain operator choices. Hardware-sync follower actions remain the default, with USB leader actions optional. No task windows, safety checks, CLI behavior or milestone labels changed. Validation: lint, typing across 70 source files, hygiene and whitespace passed; 26 targeted form/web tests passed; the full CI virtual-environment suite passed 1684 tests with 71 optional skips; all five released LeRobot 0.6.1 CPU acceptance files passed 61 tests without skips. Initial system-interpreter collection lacked the declared chess dependency; the complete existing CI environment passed without source or dependency changes. An isolated installed browser rendered all eight dropdown controls, and loopback HTTP confirmed no active physical session. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Implemented, unmeasured. Artifacts: `synria_lerobot/console/static/index.html`, `synria_lerobot/console/static/form-presets.js`, `tests/test_console_presets.py`, `tests/console_form_presets.cjs`, `tests/test_console_web.py`, `docs/ludo_flagship/TELEOP_CONSOLE.md`, `docs/ludo_flagship/DECISIONS.md`.
- 2026-10-10T07:45:39Z - Added an explicit pre-recording readiness button, accessible red/amber/green snapshot meter and dedicated camera-mapping panel with name-only refresh. Diagnostics reuse the shared recorder builder under disposable purpose, sample latest values without starting/saving an episode, close all owned sources and remove the empty temporary dataset. Required operator confirmations cover physical safety and facts that software cannot establish. Checks expose source rate/freshness/header timing, command publishers, dependency availability, camera identity/RGB size/brightness/distinct views, skew, limits, task setup and disk space. Same-identity video interfaces are refused as two cameras. Unset task windows or unverified limits cannot produce green physical readiness. Results expire after 60 seconds; form changes and withdrawn confirmations invalidate green display. Actual recording contract/recovery and all start/quality guards remain authoritative. Validation: lint, typing across 71 source files, hygiene, whitespace and JavaScript syntax passed; 38 targeted readiness/web cases passed; final full suite 1706 passed with 71 optional skips; all five released LeRobot 0.6.1 CPU files passed 62 cases with no skips, including real empty-dataset diagnostic cleanup using synthetic sources. Isolated browser rendering and loopback GETs verified the physical interface remained Not checked with no active session; its check button was not invoked. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Implemented, unmeasured; no stage or timing decision changed. Artifacts: `synria_lerobot/console/readiness.py`, `synria_lerobot/console/app.py`, `synria_lerobot/console/static/readiness.js`, `synria_lerobot/console/static/readiness.css`, `tests/test_console_readiness.py`, `tests/console_readiness_ui.cjs`, `tests/test_console_acceptance_real.py`, `docs/ludo_flagship/TELEOP_CONSOLE.md`.
- 2026-10-10T08:19:46Z - Added name-only USB connection dropdown and setup suggestions from host metadata, previous operator declarations and documented recording candidates. Manufacturer serial and current power remain explicit required facts; missing fields are now named individually. Restore existing camera mappings for review without opening devices or guessing roles; keep optional USB hints distinct from arm identity and preserve user edits. Validation: full suite 1711 passed with 71 optional skips; all five released LeRobot 0.6.1 CPU acceptance files passed 62 cases without skips; lint, typing across 71 source files, hygiene, whitespace and JavaScript syntax passed. An isolated installed browser rendered the updated physical form and loopback GETs confirmed no active session; no readiness check was invoked. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Implemented, unmeasured; no task timing, milestone or recorder safety rule changed. Artifacts: `synria_lerobot/console/app.py`, `synria_lerobot/console/static/serial-identity.js`, `tests/test_console_service.py`, `tests/test_console_presets.py`, `tests/console_setup_ui.cjs`, `docs/ludo_flagship/TELEOP_CONSOLE.md`.
- 2026-10-10T10:05:49Z - Corrected connection diagnostics stopping at blank manufacturer-serial and starting-power documentation. The no-episode diagnostic now reports missing recording metadata separately and continues shared source checks only after the unchanged physical safety confirmations; session and smoke recording still reject missing metadata. Form validation failures name the configuration error and unattempted checks show NOT CHECKED. Validation: 71 targeted console tests passed; full CI suite 1716 passed with 71 optional skips; all five released LeRobot 0.6.1 CPU acceptance files passed 62 cases without skips. Lint, typing across 71 source files, hygiene, whitespace and JavaScript syntax passed. The idle physical web interface was refreshed and inspected over loopback GET only; no diagnostic was invoked on physical sources. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Implemented, unmeasured; stage thresholds and task windows unchanged. Artifacts: `synria_lerobot/console/app.py`, `synria_lerobot/console/readiness.py`, `synria_lerobot/console/static/readiness.js`, `tests/test_console_readiness.py`, `tests/console_readiness_ui.cjs`, `docs/ludo_flagship/TELEOP_CONSOLE.md`.
- 2026-10-10T10:17:48Z - Added individual software and connection-path statuses, short errors and collapsed technical details. Software availability is checked without importing device runtimes; source rows expose in-progress checks and cannot remain Launching after an interrupted diagnostic. The physical launcher now loads the existing recording and ROS library environment without starting robot services; demo skips ROS setup. The first launcher refresh exposed an older editable install missing the console executable, corrected by module entry-point execution and a fake-shell regression. The reloaded idle physical interface discovered all five required software components and rendered their individual Ready rows over loopback; this is library discovery only, not hardware or compatibility evidence. Validation: 49 targeted tests passed; final repository suite 1722 passed with 71 optional skips; all five released LeRobot 0.6.1 CPU acceptance files passed 62 cases. Lint, typing across 71 files, hygiene, whitespace, shell and JavaScript syntax passed. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Implemented, unmeasured; all physical preflight and recording requirements remain unchanged. Artifacts: `synria_lerobot/console/app.py`, `synria_lerobot/console/readiness.py`, `synria_lerobot/console/static/readiness.js`, `scripts/linux_rtx/synria_teleop_console.sh`, `tests/test_console_launcher.py`, `tests/test_console_readiness.py`, `docs/ludo_flagship/TELEOP_CONSOLE.md`.
- 2026-10-10T10:43:12Z - Added guided setup, actionable next-step navigation, separate connection cards and offline operator procedures with allowlisted repository references. Adversarial tests found and corrected misleading subscriber readiness, stale green cards, polling-erased errors and recording shortcuts active inside help dialogs. An isolated installed browser exercised hidden invalid fields, missing safety confirmations, state timeout, camera ownership errors, recovery blocks, failed-save retention and successful retry, network loss without mutation replay, reload and narrow-screen layout. The screenshot uses explicit synthetic UI fixtures, not physical data. Validation: final repository suite 1736 passed with 71 optional skips; all five released LeRobot 0.6.1 CPU acceptance files passed 62 cases without skips. Lint, typing across 71 files, hygiene, whitespace and JavaScript syntax passed. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Implemented, unmeasured; no task window, limit, threshold or milestone changed. Operator hardware validation and a verified site-specific read-only state-source startup procedure remain required. Artifacts: `synria_lerobot/console/static/operator-guide.js`, `synria_lerobot/console/static/operator-guide.css`, `tests/test_console_operator_guide.py`, `tests/console_operator_guide.cjs`, `tests/console_guided_browser.cjs`, `docs/assets/synria-console-guided-setup.png`, `docs/ludo_flagship/TELEOP_CONSOLE.md`.
- 2026-10-10T10:49:00Z - Remote Ubuntu jobs exposed a failure in the isolated browser regression while all Windows jobs and released-library acceptance passed. The test wrapper hid captured diagnostics, so retain browser stderr on protocol timeout and include child output in the assertion without changing test selection or expectations. Local full suite remains 1736 passed with 71 optional skips; lint, typing and hygiene pass. Remote browser cause remains under investigation; no successful remote result is claimed. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Artifacts: `tests/console_guided_browser.cjs`, `tests/test_console_operator_guide.py`.
- 2026-10-10T10:52:00Z - The diagnostic run identified an unhandled reset of the isolated browser protocol pipe. Handle process/pipe failures explicitly, preserve bounded child diagnostics, and prefer an available native browser executable before distribution wrappers. No browser sandbox or test assertion is disabled. A deliberately invalid executable now proves startup fails clearly without an unhandled event or false screenshot. Local validation: 15 focused cases passed; full suite 1737 passed with 71 optional skips; lint, typing and hygiene passed. Released-library behavior is unchanged; its 62 cases passed on the preceding remote head. Remote validation of this transport correction remains pending. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Artifacts: `tests/console_guided_browser.cjs`, `tests/test_console_operator_guide.py`.
- 2026-10-10T10:55:00Z - Ubuntu Python 3.11/3.12 browser cases passed after transport hardening; Python 3.10 reached the browser but timed out during initial page creation before exercising the UI. Add a protocol-readiness handshake and one bounded 45-second browser initialization budget, keeping the 15-second command and 10-second UI-condition deadlines unchanged. No arbitrary sleep, retry, skip or sandbox bypass is added. All local gates pass: full suite 1737 passed with 71 optional skips, 15 focused cases, lint, typing and hygiene; current released-library suite passed 62 cases. Remote completion remains pending. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Artifact: `tests/console_guided_browser.cjs`.
- 2026-10-10 - [Diagnostic details redacted at operator request in a later commit.] A separately authorized follower-state diagnostic identified the missing running source and restored state reception using a standalone driver with command writes and startup torque-off disabled and command/calibration/demo inputs isolated. The recorder passed first-sample, freshness and requested-rate checks; no guarded command publishers were observed. A joint reading was outside an unverified candidate limit; no limit change or motion was requested. No cameras, episodes, torque commands, calibration or teleoperation were run. The source was left running at the end of this diagnostic. Device and host identity, local paths, executable fingerprints, raw telemetry and exact measurements have been removed from this entry and its artifact. No stage or README status advanced. Artifact: `reports/synria/state_source_diagnostic_2026-10-10.json`.
- 2026-10-10 - At the operator's explicit request, redact the preceding diagnostic's identifying details and raw telemetry in a new commit. Preserve its occurrence, qualitative results, unresolved safety caveat and stage limitations. This is an explicit privacy correction to the otherwise append-only ledger, not a claim that the diagnostic did not occur. Earlier commits retain the original content; no history rewrite or force push performed. No hardware, runtime configuration or application code changed during redaction. Validation: current tracked-tree scan found no remaining copies of the newly disclosed unique device/USB identifiers or executable fingerprint; diagnostic host paths and raw telemetry removed; JSON and timeline parse successfully; lint, typing, hygiene and whitespace passed; fake-only repository suite 1737 passed with 71 optional skips. Released-library acceptance was not rerun for this documentation-only correction.
- 2026-10-10 - Improve physical session setup by offering previously recorded follower manufacturer serials as dropdown suggestions, keeping them distinct from USB adapter IDs. The driver’s joint-state stream does not expose the manufacturer serial, so a machine-local `follower_serial_options.json` supports the operator-reported identity without adding it to tracked source; demo mode does not read physical serial choices. Serial suggestions never replace explicit recording metadata. The task form now lists timing-registration state for every skill and a staged curriculum: cup pickup/place, die pickup/place, fixed-scene die-into-cup, roll-and-dump, cup return, bounded low-energy table release, and deferred board-token skills. These planning tasks are not enabled outside the reviewed registry. The form remains read-only for timing: the governing console work order requires real-task timing in DECISIONS.md and registration through a reviewed task-registry change, and forbids console overrides. Focused fake-only tests: 45 passed; repository lint, typing, hygiene and whitespace passed. Full collectable suite: 1786 passed, 18 skipped, 6 CPU-training acceptance failures in the combined run; the 9 affected ACT/roll tests passed when run separately. The full run excluded game_core/test_game_core.py because the environment lacks optional python-chess. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Task windows and stage labels were not changed.
- 2026-10-10 - Replace the serial autocomplete with an actual dropdown, with saved local choices and a manual label-entry option. Do not make unknown manufacturer serial block read-only connection checks; the server continues to require it before session creation. The browser regression caught and prevented a client-side required-field regression. All 45 focused service, form and browser cases pass; repository lint, types, hygiene, timeline parsing and privacy scan pass. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run.
- 2026-10-10T17:45:59Z: Unified the console's live source-alignment decision with the episode quality gate's shared timestamp-skew helper. The latest contemporaneous state/camera timestamps must fit the unchanged 0.050 s threshold; a USB leader timestamp is included only for leader actions, while intentionally shifted next-state actions are excluded. Readiness output includes the measured source timestamps and skew. Machine-scale float rounding at exactly 0.050 s is tolerated without materially changing the threshold. Focused readiness tests: 34 passed; ruff, mypy (2 files), hygiene and whitespace checks passed. The full suite was not run. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Implemented, unmeasured.
- 2026-10-10: Replaced the hard-to-spot recommended-values button with an explicit setup dropdown. Choosing the follower-only preset applies only known candidates (next-state actions, follower topic, candidate FPS, image size, lookahead, startup wait and episode target); unknown gripper/source/camera/serial/power and operator-owned task windows or limit verification remain unfilled. “Keep current values” does not overwrite edits. Focused preset tests: 13 passed, including the browser-form simulation. The linter and type checker cover Python, not JavaScript; JavaScript was exercised by the test harness and syntax check. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Implemented, unmeasured.
- 2026-10-10T17:31:04Z - Made task-window registration discoverable from the first setup screen and added the exact operator sequence to the read-only Configure panel. The panel directs the operator to time the real skill, record observations and chosen bounds in `DECISIONS.md`, then make a reviewed change to `config/synria_tasks.json`; it has no time-entry or override controls. Added synthetic browser navigation assertions and static markup checks. All console-focused tests: 154 passed, including the navigation regression. Ruff, mypy (71 source files), hygiene, JavaScript syntax and whitespace checks passed. The full repository suite and released-library acceptance suite were not run for this focused UI change. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Task windows and stage labels are unchanged; implemented, unmeasured.
- 2026-10-10T17:37:40Z - Added direct links from readiness blockers to missing serial/power fields, the task-window status panel, and the read-only Synria limits file. Investigated the external Alicia-D limit references: the Joint5 cap and self-collision model are documented for the Isaac ghost-arm/simulation path, so they are not treated as physical-arm verification or copied into the recorder's limits. Kept verification fields empty and explained the evidence needed. Corrected source alignment reporting: incomplete fresh samples now show neutral Not checked; complete samples show measured skew and the unchanged threshold. Fake-source tests cover aligned, missing-camera and excessive-skew cases. All console tests: 157 passed. Ruff, mypy (71 source files), hygiene, JavaScript syntax, timeline parse and whitespace checks passed. Full repository and released-library acceptance suites not run. No hardware, camera device, serial port, ROS runtime, driver, bridge, launch file or teleoperation was run. Limits and task windows remain unverified/unset; implemented, unmeasured.
- 2026-10-11T04:58:00Z: Recorded the operator's verified joint limits: `config/synria_limits.yaml` now holds the exact radian conversions of the operator's whole-degree collision boundaries, signed verified_by Obinna Edeh on 2026-10-10, plus an explicit one degree recording tolerance for the six joints. `PhysicalLimits` carries the tolerance and one shared helper applies it to the episode state_action_limits gate and the readiness probe; the gripper and the whole command path (ROS adapter clamp and validation, policy client clamp) keep the exact limits, with tests for a -34.37 degree Joint3 passing the recording gate, -35.5 degrees failing, gripper and command-path exactness, and tolerance loading rules. The earlier candidate numbers were a two-decimal copy of these same boundaries. Operator decision made before any qualifying episode.
- 2026-10-11T05:20:00Z: Clarified the Record screen after operator feedback that it showed no start, save or stop: one plain-language banner now states the phase and the single next action (ready, recording with a seconds-left countdown, stopped with the save choice, saving, saved with worded quality checks, practice run finished with a Close sources button, hard cap named), buttons say what they do with the available ones emphasised and disabled ones explained by tooltip, counters read as words, and camera source JSON sits behind a details toggle. The snapshot gained a stop reason and a smoke-complete flag; no recorder transition, guard or keyboard shortcut changed. Fake-DOM tests cover every banner state and the browser test checks the stopped and saved banners.
- 2026-10-11T17:30:00Z: Redesigned the console around one navigation model after the operator reported moving from step to step and back. Every place has a hash address so Back, Forward and refresh keep the place; the global nav is Home, Sessions and Help only, and flows show a breadcrumb with one exit. Home asks what to do and offers three cards (new session, continue or practice run, review), a neutral status strip and a one-time intro. New session is a two-step wizard with a fixed footer that lists what is left in words, inline fields for missing values, four tiles for the arm feed, cameras and storage with a thumbnail from the last read-only check, and a check that starts by itself. Recording is a mode with one action per state, Pause and Finish, a review overlay and a session summary. The readiness report now keeps the camera samples it already read for the tiles; no guard, threshold, token, recorder transition or keyboard shortcut changed. The browser test walks Home to recording with the primary buttons only, checks refresh on every route, Back keeping inputs, expiry never changing the step and a stale check rerun in place. Synthetic demo only; no hardware run.
- 2026-10-11T20:30:00Z: Added Teach a new task from a sentence. A pure Python task planner with one validated schema, the eight breakdown rules, a chain check, a built-in offline planner with a recipe set (including the seed breakdown for rolling a die) and a guided fallback, and an optional external task planner command configured only through one environment variable at launch, run without a shell, bounded by a timeout, validated and falling back to the built-in planner. A task library in the console workspace database stores goals and immutable sub-task versions; a version a session binds to is frozen and edits create the next version. Sessions on library tasks record against a one-task snapshot file with the exact task hash plus task source, goal, version and chain position; every quality gate runs but library takes never count toward the published milestones, and the published registry stays the source for evidence claims. The console gained a Teach something new screen with editable step cards and Save tasks as the only primary, a grouped task dropdown with a library chip, and Time it, which listens read-only to the arm feed and stores an operator confirmed take window with the task version. Also fixed the demo's random alignment failures by ticking synthetic devices at device rates, added a Finished session status, and applied the designer's defect and polish list. No hardware was run; fakes only.
- PENDING, bench weekend 2026-10-18; replace this line's prefix with the UTC time when it happens: First sim take recorded through the simulation console on teleop commit `<sha>`: session `<name>`, task `<task_id>`, episode 0, `<N>` frames at `<rate>` Hz over `<s>` s, gates `<passed/failed>`; sim topics at `<Hz>`; dataset `<path outside git>`; smoke report `<path>`. Simulation evidence only; no physical claim.
- 2026-10-17T21:53:29Z: Joint stops measured on the arm by a read-only sweep: the operator jogged every joint to both stops while the console host logged the follower feed (106331 samples); every bound of the 2026-10-10 file lay inside its measured stop. Operator decision: Joint2 upper 96 to 100 (stop 101.2, folded rest reads 100.3), Joint3 lower -34 to -35 (static stop -34.6, recorded motion -35.1), Joint5 upper 65 to 68 (stop 69.0); the old file is kept as `config/synria_limits_2026-10-10_reference.yaml`, the working file `config/synria_limits.yaml` carries `verified_on` 2026-10-17. Report `reports/limits/sweep_20261017T215329Z.json`. Gripper captured in a second sweep at 2026-10-17T22:19:38Z: 50mm closed 0.0000 m, open 0.0250 m, matching the configured stroke. The interactive `verify_limits.py` run remains pending as the formal stamp.
- 2026-10-17T23:30:00Z: Joint5 lower widened -69 to -72 (measured stop -72.6) after simulation takes 11 to 13 of session Pick cup, 17 Oct, 3 pitched the wrist to between -70.5 and -71.5 deg during the pick and failed the state_action_limits gate; both consoles restarted on the new file. Takes 1, 7, 8, 9 and 14 of the same session failed the timestamp_skew gate (take 7 also source_staleness): in each one Isaac's state and both camera images froze together for two or three frames, 60 to 200 ms, while the USB leader kept streaming, and the gate counts the leader stamp. Simulation takes now get a 0.2 s hitch allowance on the skew and source-age gates, derived from the recording purpose and written into each quality record; physical gates are unchanged. All fifteen takes of the session pass after the re-gate.
- 2026-10-18T02:41:00Z: Simulation training lane added so Isaac takes can train an ACT policy for the scene without touching the physical rules: a `lane` field on the training configuration, probe set and every manifest; the physical lane still refuses anything but qualifying data; the simulation lane accepts only simulation data, keeps curated exclusions out of training, allows `training_episode_limit` for the data-scaling study with every omitted index recorded, and writes to `docs/ludo_flagship/SIM_POLICY_LEDGER.md` only. The policy server takes `--lane`. All stamped `physical_eligible: false`. Tiny CPU sim-lane training run covered by a test; no sim policy trained yet. Implemented, unmeasured.
- 2026-10-18T02:52:00Z: Closed-loop simulation trial runner added (`synria_lerobot/sim_policy_runner.py`, `scripts/run_sim_policy_trials.py`): randomized reset, bounded approach to a start pose, policy reset, cup-lift score from the scene's published cup pose, one report per campaign marked `physical_evidence: false`. Publishes only on the sim-only `/isaac/policy_joint_targets` and `/pick_objects_randomize`; real-arm topics are refused by name. Policy safety files now carry a lane; `config/synria_sim_policy.json` is simulation only. The Isaac scene gained object pose topics, a randomize topic and a policy launch mode in the teleop repository. Covered by fake-scene tests; no trial run yet. Implemented, unmeasured.
- 2026-10-18T02:58:00Z: Data-scaling study driver added (`synria_lerobot/sim_data_scaling.py`, `scripts/run_sim_data_scaling_study.py`, template `config/synria_sim_data_scaling.json`): nested subsets by recording order through the simulation-lane trainer, optional served-checkpoint trial campaign per subset, `study.json` and `STUDY.md` rewritten after every row. Covered by a fake-trainer test and a real two-run CPU study of one step each. No study run on the recorded data yet; the dataset is still being recorded. Implemented, unmeasured.
- 2026-10-18T12:35:00Z: Pick-cup simulation study measured (`reports/sim_policy/pick_cup_17oct3/`): nine subsets of the frozen 50-take session, 20,000 steps each; held-out joint MAE falls from 0.122 rad at 5 takes to 0.059 at 45; closed-loop success in the scene over 20 randomized trials is 0 of 20 through 30 takes, 7 of 20 at 35, 1 of 20 at 40 and 45. The per-take split shows fixed-placement held-out takes saturating at 25 takes and the randomized take improving only once randomized takes enter training. The first campaign set deadlocked on holds for a state a fraction past a bound; the sim runner now publishes a recovery target (counted per trial) and every campaign was rerun under that rule, earlier results kept as superseded. Simulation only.
- 2026-10-18T13:40:00Z: Training levers added for the next sim round: optional image augmentation on training frames, server-side temporal ensembling from a configuration coefficient, checkpoint averaging with its own held-out record and receipt (`scripts/average_synria_checkpoints.py`); trial records now carry the closest and final gripper-to-cup distance from the scene's gripper pose. Isaac gained Randomize 2x and 3x buttons and a gripper pose topic. Implemented; the v2 retrain of the 45-take row and a second seed are the measurements to come.
- 2026-10-18T14:05:00Z: Recording rules for training results written into the console Help page, a help card, a one-line record-page reminder and `D1_DATASET_PROTOCOL.md`, scoped to simulation sessions and skills that declare varied placement; the pre-registered fixed-scene physical protocol is unchanged.
- 2026-10-18T14:15:00Z: The v2 retrain of the 45-take row (chunk 15, all six image transforms, ensembling coefficient 0.01) reached its first checkpoint at 73 minutes against 10 minutes for the plain baseline: augmentation runs on the CPU inside the training process when the data loader has no workers, and the GPU sat near idle. Its step-5000 held-out joint MAE is 0.046 rad against the baseline's 0.059 at the same step, not directly comparable across chunk sizes. `dataloader_workers` added to the training configuration (default 0, so every recorded run is unchanged) and documented in the runbook; the running v2 job keeps its 0. Simulation only.
- 2026-10-18T15:35:00Z: `cup_pick_and_place` added to the task registry (pick the cup up, carry it to the marked target, release it upright inside the mark, back the gripper away); the roll chain is unchanged. The Isaac scene gained a flat yellow mark laid out from the cup's spot on every reset, published as `/isaac/pick_objects/place_target/pose`, and the sim trial runner scores the new task as a placement (cup lifted at least once, then at rest within 3 cm of the mark with the gripper 6 cm clear for 1 s) while `pick_cup` keeps the lift score; every trial now records where the cup stood after the reset. Help page, help card and the dataset protocol name the task's ending. Implemented, unmeasured; no take of the new task exists yet.
- 2026-10-18T15:50:00Z: Sim trial campaigns can now be paired: the runner walks the arm to the start pose before the scene draws the layout, takes `--randomize-scale` (0.5 to 3) and `--placement-seed` (trial i seeded with seed plus i through the scene's new `/pick_objects_randomize_seeded` topic), and records the seed and the cup's start position per trial. Earlier campaigns, drawn unseeded with the arm wherever the previous trial left it, stay valid as unpaired evidence. Implemented, unmeasured; the next campaigns use it.
- 2026-10-18T16:05:00Z: Failure modes of the first study's campaigns counted (`scripts/summarize_sim_trial_failures.py`, `reports/sim_policy/pick_cup_17oct3/FAILURE_MODES.md`): of 180 current trials, 9 succeeded, 7 moved the cup without a lift, 164 left the cup untouched; no trial lifted and dropped. Those campaigns did not record the gripper pose, so reached-without-grasp and never-reached cannot be split until the next campaigns, which do. Simulation only.
- 2026-10-18T16:20:00Z: `episode_weights` added to the training configuration: frames of named episodes or ranges are drawn in proportion to a positive weight, with replacement; the set of training episodes and the held-out frames are unchanged and the manifest records the applied weights. Default null keeps uniform sampling, so every recorded run is unchanged. Covered by validation tests and a real two-step CPU run. Implemented, unmeasured.
- 2026-10-18T16:40:00Z: `scripts/run_sim_checkpoint_campaigns.py` added to serve any list of saved checkpoints in turn and run a seeded campaign on each; the study driver passes `--placement-seed` and `--randomize-scale` through. Two retrain specs prepared for the 45-take row on the baseline configuration: `reports/sim_policy/pick_cup_17oct3_w3` (randomized takes, indices 30 to 49, weighted 3 to 1) and `reports/sim_policy/pick_cup_17oct3_long` (60,000 steps). Neither has run. Simulation only.
- 2026-10-18T17:20:00Z: Approach levers added after the failure-mode count: training-time state noise and state dropout, a moving average over the joint actions of each chunk, oversampling of the frames around each take's final close (0.016 m threshold measured on the first dataset), and a gripper guard in the policy client that honours a close or an open only after three consecutive requests (simulation safety file only; the physical file is unchanged). The Help page, help card and protocol now ask for hover, straight descent with the gripper open, stop, then close. A combined `reports/sim_policy/pick_cup_17oct3_approach` spec carries every data lever for the 45-take row. Implemented, unmeasured.
- PENDING, bench weekend 2026-10-18; replace this line's prefix with the UTC time when it happens: Joint limits verified on the arm with `scripts/verify_limits.py`: `<N>`/6 joints and the `<gripper>` gripper passed, largest shortfall `<deg>` deg on `<joint>`; report `reports/limits/verification_<timestamp>.json`; `config/synria_limits.yaml` `<stamped by name on date | left unchanged>`.
- PENDING, bench weekend 2026-10-18; replace this line's prefix with the UTC time when it happens: Safety gates proven on the arm with `scripts/prove_safety_gates.py`: joint limit, velocity limit, stale observation and per-cycle step cap `<all refused | list failures>`; follower moved `<deg>` deg at most; publishers on `/joint_commands` and `/policy_joint_targets` `<counts>` before and after; report `reports/safety/gate_proof_<timestamp>.json`.
- PENDING, bench weekend 2026-10-18; replace this line's prefix with the UTC time when it happens: Physical smoke capture through the console: `<s>` s, `<N>` frames at `<rate>` Hz requested `<fps>`, wrist `<fps>` and front `<fps>` delivered, `<N>` dropped, state feed `<Hz>`; gates `<passed/failed>`; disposable dataset disposed `<yes/no>`; report `reports/smoke/physical_smoke_<timestamp>.json`.
- PENDING, bench weekend 2026-10-18; replace this line's prefix with the UTC time when it happens: First D1 session: `<session name>`, task `<task_id>`, `<N>` episodes saved, `<N>` quality-valid, `<N>` qualifying; D1 total `<N>`/100 per `scripts/d1_status.py`; dataset `<path outside git>`; summary `reports/ludo_flagship/data/<session>/session_summary.json`.
- 2026-10-18T18:00:00Z: The v2 retrain of the 45-take row completed (`reports/sim_policy/pick_cup_17oct3_v2`, 3 h 44 min for 20000 steps). Held-out joint MAE on the final checkpoint is 0.0386 rad against 0.0591 rad for the plain 45-take run, and every axis improved; the gripper MAE fell from 0.0017 m to 0.0012 m. Averaging the last four checkpoints raised the held-out error again (0.0464 rad), as it did for the plain run (0.0655 rad), so the averaged checkpoints stand or fall on the closed-loop trials. Closed-loop success is not measured yet: the paired 50-trial campaigns at placement seed 2026 started at 17:58 UTC with the gripper guard active in the simulation safety file.
- 2026-10-18T18:55:00Z: First paired campaign (seed 2026, gripper guard on): the v2 final checkpoint scored 0 of 50 with the gripper never within 13 cm of the cup and the safety client holding 16 percent of all steps for an observed state past a joint bound; the two trials without a hold did not approach either. Added `scripts/audit_dataset_limits.py` and `synria_lerobot/dataset_limits.py`: on the frozen first dataset 41 of 50 takes press an operator bound (Joint2 upper on 17, Joint3 lower on 21, Joint5 lower on 7) and 1010 frames sit past a bound within the recording tolerance, which the policy client clamps and holds on. The failure-mode table now carries the share of steps held. Implemented, unmeasured beyond the counts stated.
- 2026-10-18T19:55:00Z: Paired campaigns at seed 2026 with the gripper guard on: plain 45-take final 28 of 50, its last-four average 9 of 50, v2 final and v2 average 0 of 50 each (gripper never within 13 cm). Added a serving override that turns temporal ensembling off for simulation-lane ablations, named in the served metadata, a `--policy-config` and `--temporal-ensemble` pass-through on the campaign script, and `config/synria_sim_policy_noguard.json`. A third chain is queued behind the approach recipe to run the guard-off, ensembling-off and second-seed campaigns. Implemented, unmeasured.
- 2026-10-18T20:20:00Z: Recording rule corrected after operator review: the hover-then-descend rule of 17:20 UTC is withdrawn. A pause in a take is an ambiguous state the model imitates as a stall, and a top-down descent hides the cup from the wrist camera at the close. The rule now asks for a continuous approach from any direction that suits the cup, the gripper fully open until the cup is between the fingers, one deliberate squeeze, and one approach style per session. The training and serving levers are unchanged.
- 2026-10-18T21:30:00Z: Strategy review written at the operator's request (kept in the local handoff folder, not in the repository): twelve gaps, worst first, with fixes, and a revised path to the unchanged D1 to D5 stages. Paired campaigns so far at seed 2026: plain 45-take 10k/15k/20k checkpoints 1, 6 and 28 of 50; 35-take final 0 of 50 (7 of 20 on the earlier unseeded set); v2 0 of 50 twice. Next: the staged executor with ground-truth poses in the scene, measured on the same seeded set.
- 2026-10-18T21:40:00Z: Staged executor built (`synria_lerobot/staged_executor.py`, `synria_lerobot/arm_kinematics.py`, `config/synria_kinematics.json`, serving and campaign scripts): what, where, how and plan answered and logged per trial, inverse kinematics on the committed URDF chain validated to 0.0 mm against the scene's gripper pose, grasp strategy from the medians of the operator's 49 takes at the squeeze. A chain waits for the first chain's phase A, then runs the executor on `pick_cup` and `cup_pick_and_place` at seed 2026, 50 trials each, into `reports/sim_policy/staged_seed2026`. Implemented, unmeasured.
- 2026-10-18T22:20:00Z: Goal channels implemented through the whole policy path: a contract field (`object`, `target`; three world-frame metres each) stored as the environment-state feature, read by the recorder from one pose source per channel (simulation sessions declare the task's object and, for the place task, the mark automatically), trained as the ACT environment-state input with its own statistics, declared in the manifest, required by the server in every request and filled by the trial runner from the scene. Geometric image transforms are refused by the trainer. A goal-conditioned tiny model trained and served in the test suite. Implemented, unmeasured.
- 2026-10-18T22:25:00Z: Committed per-task placement tolerances (`config/synria_placement_tolerances.json`) as the place-radius default, and the final-distance distribution of lifted trials in every place campaign's table. Implemented, unmeasured.
- 2026-10-18T22:20:00Z: Phase A paired campaigns at seed 2026 complete (`reports/sim_policy/paired_seed2026/PAIRED.md`): plain 45-take checkpoints 0, 1, 6, 28 of 50 at 5k, 10k, 15k and 20k steps; its last-four average 9; 40 takes 4; 35 takes 0; v2 0 and 0. Measured in simulation; never physical evidence. Phase B retrains (weighted, 60000-step, second seed) started at 22:15 UTC.
- 2026-10-18T22:30:00Z: Demonstration engine built (`synria_lerobot/demo_engine.py`, `scripts/record_staged_demonstrations.py`): the staged executor drives the scene while the recorder records takes with goal channels under the contract; failures labelled and excluded. The recording session builder accepts an injected action source in the simulation lane only. Implemented, unmeasured.
- 2026-10-18T22:40:00Z: Staged executor measured in the scene on the seed 2026 placements with the guard on: `pick_cup` 50 of 50 (Wilson 93 to 100 percent), every plan feasible, no holds, no stalls, about eight seconds a trial (`reports/sim_policy/staged_seed2026`). Scripted, ground-truth poses; the ceiling of the staged design, not a learned result. The place campaign runs next.
- 2026-10-18T22:45:00Z: Added `scripts/prepare_sim_study.py`, which turns any simulation dataset into a registered probe set (held-out takes spread over the non-excluded takes), a training configuration bound to it and a study spec; the staged server now shuts down cleanly on the campaign's stop signal so the last trial's stage record is kept. Implemented, unmeasured.
- 2026-10-18T22:50:00Z: Staged executor `cup_pick_and_place` at seed 2026: 50 of 50, every plan feasible, no holds or stalls, the cup's final distance from the mark a median 0.4 cm and 90th percentile 0.7 cm against the 3 cm radius, so the planner places within the 1 cm token tolerance the games need. Scripted with ground-truth poses; the ceiling of the staged design. The demonstration corpus recording started at 22:43 UTC.
- 2026-10-18T23:58:00Z: First demonstration corpus recorded by the staged executor: `cup_pick_and_place`, 150 takes at seed 3026, 150 successes, 41172 frames, 45.6 minutes, goal channels object and target in every frame (`~/synria-sim-datasets/staged_place_01/dataset`, summary in `reports/sim_policy/staged_demos`). Gate review: 7 takes failed the timestamp-skew gate on a scene hitch and 6 the limits gate, where Joint3 sagged two degrees past its stop after an unclamped interpolation step commanded 1.4 degrees past it; all 13 are excluded from training with reasons in the exclusion log. The engine now clamps every published command to the operator bounds as the policy client does. Measured in simulation; never physical evidence.
- 2026-10-19T00:02:00Z: Correction to the entry above: 11 takes are excluded, not 13; two of the seven skew failures also failed the limits gate. 139 takes remain for training.
- 2026-10-19T08:15:00Z: First chain complete (phase B retrains, phase C paired campaigns at seed 2026, 50 trials each; `reports/sim_policy/paired_seed2026/PAIRED.md`). Second seed: 35, 40 and 45 takes score 4, 5 and 25 against the first seed's 0, 4 and 28. The 60000-step run of 45 takes scores 21, 29, 26 at 20k, 40k, 60k steps and 25 averaged; the 3-to-1 weighting of randomized takes scores 11 and 12. Reading: the 45-take plain recipe plateaus near one lift in two, the 40-to-45-take jump reproduces across seeds, longer training and weighting do not help, run-to-run noise is about seven trials of fifty. Measured in simulation; never physical evidence. Chain 2 started training the approach recipe at 08:10 UTC.
- 2026-10-19T10:55:00Z: Chain 2 done (`CHAIN2 DONE` 10:23 UTC): the combined approach recipe on the 45-take row scores 0 of 50 at 15k, 20k and averaged, gripper 20 cm from the cup, the same collapse as v2 (`reports/sim_policy/pick_cup_17oct3_approach`, campaigns in `paired_seed2026`). Chain 3 ablation A: the plain 45-take checkpoint with the gripper guard off scores 35 of 50 on the seed 2026 placements against 28 with it (`reports/sim_policy/paired_seed2026_noguard`), so the guard does not explain the baseline. Chain 3 then failed: the server refused to serve the v2 checkpoint because its historical manifest names the now-banned affine transform; serving now tolerates geometric transforms in a historical manifest while training still refuses them. The corpus chain failed on a subset size above the 131 takes available; the spec now trains 50, 100 and 131. Both reruns queued. Simulation only.
- 2026-10-19T14:05:00Z: Recovery chain done (13:56 UTC). Ablation B: v2 served without temporal ensembling 0 of 50, so v2's failure is in its training (`reports/sim_policy/paired_seed2026_noensemble`). Ablation C: the plain 45-take checkpoint at placement seed 2027 scores 23 of 50 (`reports/sim_policy/paired_seed2027`). Corpus study (`reports/sim_policy/staged_place_01`): goal-conditioned ACT on the executor's demonstrations at 50, 100 and 131 takes scores 0 of 50 each on the place task with held-out joint error 0.066, 0.034 and 0.027 rad; the 100-take policy reaches and nudges the cup in 42 trials without lifting. Measured in simulation; never physical evidence. Open-loop fit of a scripted expert's commands is not evidence of closed-loop behaviour; a chunk-motion diagnostic follows.
- 2026-10-19T14:20:00Z: Chunk-motion diagnostic on held-out frames: the 131-take corpus policy predicts chunks whose motion matches the demonstrations (median 0.475 rad against 0.467 per 30-step chunk, first action 0.040 rad from the state, squeeze commanded at 0.0225 m), so it has not collapsed toward the current state; the plain 45-take teleop policy predicts 0.113 against 0.052. The corpus policies' closed-loop failure is therefore not an open-loop regression to the state; the next session traces served actions step by step in the scene before changing the corpus or the recipe. Simulation only.
- 2026-10-19T14:40:00Z: The 131-take corpus policy with the gripper guard off scores 0 of 50 at seed 2026 (`reports/sim_policy/paired_seed2026_noguard`): closest approach 3.3 cm at the median, 2 lifted and dropped, 13 reached without a grasp, 14 nudged, 16 never reached, 638 holds for a state past a bound. The guard is not the blocker; the failure is in the squeeze and the last centimetres, and in reaching that presses the joint bounds. Measured in simulation; never physical evidence. No chain is running.

## 2026-10-20 - Command-agent work order opened

Operator authorized Phase A and Phase B on Thor in an isolated command-agent checkout. Base: 548f3a9f2f24eb1191f78765bce457f96ec1fd64 (committed console-synria-presets flagship state). Existing Thor main and local flagship checkouts remain untouched. Phase C stays parked; no hardware authority is granted.

Change Report: changed DECISIONS.md to record the Focus Rule exception and this activity ledger for isolation provenance. Tests: documentation diff inspected. Not run: code, simulator and hardware tests (no code changed). Follow-up: implement A, pre-register B; wait for operator release before 5090 simulation. Hardware safety review is required before any future physical execution.

## 2026-10-20 - Command-agent Phase A and Phase B pre-registration

Status: **implemented, unmeasured** for Phase A; **planned** for the Isaac
campaign and physical Phase C. Work ran in Thor's separate
<home>/github/physical-ai-command-agent checkout, branch command-agent.
First commit 56d6570 records the operator-approved Focus Rule exception.
Implementation: bee11ea; independent shared-file commits: CLI 220b883,
llm extra 692e657, AGENTS structure 7b5bfcb. Phase B suite and scoring
were committed before evaluation in f3005f7; no Isaac trials were run.

Change Report:
1. Added four operational command modules, strict registry contracts, ordered
   G0–G4 gates, simulation-only MoveIt service resolution, provider/external
   planners without fallback, durable audit, gate/client/adapter tests and a
   core-only CI workflow. Added the implemented-unmeasured sample plan/gate
   report, actual Thor G2 refusal, provenance, validation and baseline-failure
   ledger under reports/agents/command_agent/. Shared-file edits are separate.
2. Thor: 93 targeted tests pass with dev/vision installed and in a fresh core-only
   environment without provider/robot extras. Repository lint passes. Type checks
   pass for 87 repository source files and all 5 command package files. Final full
   regression: 2026 passed, 83 skipped, 20 failed; all 20 failing tests reproduced
   against unchanged base 548f3a9. The full run contained 92 command tests; the
   additional main-CLI integration check passed in both 93-test targeted runs.
3. Live providers, live MoveIt, Isaac and 5090 latency tests were not run: no
   qualified skill library/twin binding or operator 5090 release. Physical tests
   remain parked. Hosted CI is tracked in the validation artifact after publication.
4. Baseline failures include missing Torch/LeRobot/PyArrow and two existing console
   assertions. They are retained, not repaired in this scope. Real simulation
   bindings and the prospective Phase B run profile remain necessary. Rebase the
   three shared-file commits onto the flagship before merge. No agent run advances
   D1–D5; diagnostic sample timings are not the Phase B benchmark. Thor main's
   training artifacts and the local flagship checkout were left untouched.
5. Hardware safety review is required before robot execution, together with
   committed and accepted Phase 0B evidence, explicit operator motion authority,
   per-step confirmations, deadman/rate limits and controlled stop/hold. Phase A
   contains no physical executor or controller publication path.

### Hosted command-agent validation

The dedicated gate workflow passed 93 tests, lint and typing on Python 3.10 and
3.12 at c4db228. Evidence: reports/agents/command_agent/ci_checks.json. Broader
matrix CI has failures in unchanged recorder NumPy array-shape typing and Windows
POSIX-attribute typing; remaining jobs were still running at capture. No broad
CI success is claimed. Change Report: added hosted evidence and updated validation
and integrity hashes; inspected completed job logs; no source changed. Live
simulation, Phase B measurements and physical tests remain unrun for the recorded
reasons. The hardware safety review requirement is unchanged.

## 2026-10-20 - Operator requests command-agent merge and next step

The operator explicitly requested: document results, push and merge, then move
to the next step. Final hosted gate checks on cb29a0a pass on Python 3.10/3.12;
CPU acceptance and ROS description build pass; broad CI retains six failed
baseline matrix jobs. The 20 general-suite failures remain ledgered, with 2027
passing and 83 skipped in the completed hosted Ubuntu 3.11 job.

Change Report: updated final results and committed CI evidence; verified exact
source hashes and documentation hygiene. No source changed, so code tests were
not repeated. Existing CI failures, missing qualified twin bindings and the
unreleased 5090 remain limitations. Next: Phase B preflight and frozen-suite
runner preparation on Thor. Phase C stays parked and needs hardware safety review
and its separate authorization before any robot execution.

## 2026-10-20 - Phase A merged; Phase B static preflight implemented

PR #6 merged at d13216a91e194050898e9cc6c9a10fa2723fb76f after the operator
requested documentation, push, merge and next-step work. The isolated Thor branch
was fast-forwarded to that merge; original flagship working trees remain untouched.

Change Report:
1. Added typed campaign/qualification metadata, committed-input and safety-source
   pins, fixed case/seed scheduling and a static preflight path in the existing
   command-agent CLI. Added profile scaffold, observed host configuration, guide,
   preflight tests and CI coverage. The original registered suite is unchanged.
2. Thor core-only command-agent suite: 132 passed. Repository lint/type checks and
   package checks pass; the full regression is running and will be recorded.
3. No live Isaac, 5090, object qualification or robot run: release and qualified
   bindings remain missing. Static tests and scheduled rows are not measurements.
4. The profile stays scaffold; all six skills need task-specific reset/scoring
   evidence. Static preflight does not implement the full campaign executor.
5. Hardware safety review remains mandatory before robot execution; Phase C is parked.

### Phase B preflight source pinned and regressions retained

Preflight source commit: 8133ecd65d51cbdc03e39c3566e621241a0c9153. The scaffold
pins that source without claiming a qualified deployment. Thor full regression:
2066 passed, 83 skipped and the same 20 Phase A baseline failures; no new failed
test IDs. The core-only gate/preflight suite remains 132 passed.

Change Report: updated profile and validation with the exact code commit and
completed regression ledger; source hashes verified and no source changed.
Live simulation/5090 and physical tests remain unrun because release, frozen
deployment facts and skill qualifications are missing. Next is the real static
preflight invocation, not a campaign run. Hardware review is still required
before any physical robot execution.

### Actual Phase B static preflight retained

The real CLI inspected the committed scaffold on Thor and returned exit code 2,
ready=false, 80 scheduled rows and zero trials; no simulator was contacted. Source,
suite and host pins passed. Missing release, deployment facts, all six task
qualifications and the ROS client runtime remain blockers. The original suite was
not changed. Evidence: reports/agents/command_agent/phase_b_preflight.json.

Change Report: retained the actual static refusal and updated validation/integrity
hashes; checked committed inputs and source pins. No code tests repeated because
source was unchanged. Live simulation and physical tests remain unrun for the
recorded reasons. Hardware safety review remains required before robot execution.

### Phase B static-preflight hosted checks passed

Draft PR #7 contains the next-stage preparation. At source 194f083, dedicated
Python 3.10 and 3.12 jobs passed 132 tests plus lint/typing. The verified job
evidence is reports/agents/command_agent/phase_b_ci.json. The actual Thor
preflight remains ready=false with zero trials. No 5090 release was received.

Change Report: retained hosted results and updated validation/integrity hashes;
verified unchanged source. No source tests repeated and no simulator/robot run
was made. Phase B measurements remain planned; hardware review is still required
before any physical execution.

## 2026-10-20 - Old Thor source excluded from publishing

The operator requested verification that Thor's older repository structure and
files are not pushed. Source provenance audit passed at published head b4dc914.
Phase A changes only its 24 reviewed paths; Phase B changes only its 14 reviewed
paths. All 1246 paths that differ between old Thor and the clean GitHub base,
outside the work-order scope, retain the clean base content. Neither published
tree contains the old checkout's untracked training directory. The original
checkout and its training data remain untouched. Evidence:
reports/agents/command_agent/source_provenance_audit.json.

Change Report:
1. Retained the tree/blob audit, updated evidence hashes and this activity record.
   Disabled bare pushes and automatic tag/mirror publishing in the isolated Thor
   and temporary publishing clones; explicit branch refspecs are required.
2. Verified all tracked blobs and modes against the exact GitHub base and remote
   heads, reviewed shared-file patches and confirmed bare push dry-runs refuse.
3. Source tests were not repeated because no application code changed. No
   simulation or hardware tests apply to this repository-content audit.
4. Future commits require another scoped tree check before an explicit push;
   local configuration cannot prohibit a deliberate explicit push elsewhere.
   Phase B measurements remain planned and the 5090 remains unreleased.
5. This audit needs no hardware review; Phase C still requires its safety review
   and separate operator authorization before any robot execution.

## 2026-10-20 - Thor synchronized to authoritative GitHub main

The operator directed that GitHub leads. The old Thor checkout had unrelated
history, so it was not pulled into or merged with the GitHub history. Its entire
old main history was saved to a verified local-only bundle outside the repository.
Thor main now matches GitHub main d13216a exactly and is clean. The 4192-file,
3540146122-byte training dataset remains in place with the same path/size/mtime
fingerprint and is ignored by current GitHub rules. Local environments and other
ignored data remain in place; no git clean was used. The checkout now fetches
GitHub over HTTPS, allows only fast-forward pulls and refuses outbound pushes.
The command-agent development branch remains isolated. Evidence:
reports/agents/command_agent/source_provenance_audit.json (github_authoritative_sync).

Change Report:
1. Updated the existing provenance record, integrity manifest and activity entry;
   synchronized Thor main and configured its local pull-only safeguards.
2. Verified the backup bundle, exact remote/main commit and tree, clean checkout,
   unchanged dataset fingerprint and refusal of bare and explicit push dry-runs.
3. Runtime tests were not repeated for this checkout synchronization. Dependencies,
   simulation, the 5090 and physical hardware were not used or changed.
4. Old history stays only in a local backup; it must never be merged or pushed.
   Existing virtual environments were preserved, not migrated or revalidated.
5. This repository sync needs no hardware review; Phase C remains parked and
   requires its separate review and operator authorization before robot execution.

## 2026-10-20 - Phase B offline ledger/report path implemented

The operator requested continuation after the GitHub-authoritative Thor sync.
Added strict trial records and offline JSONL aggregation in the existing modules.
The original suite and G0-G4 are unchanged. Fixed denominators, raw G3 timing,
missing trials, infrastructure failures, object-score failures and hermetic
fixtures remain distinct. Reports never confer measured status or execution
permission. Evidence: reports/agents/command_agent/phase_b_validation.json,
offline_reporting. No real trial or simulator contact occurred.

Change Report:
1. Extended schema, harness, CLI and the existing campaign tests; updated the
   operational guide and validation record. No speculative simulator adapter added.
2. Thor core-only suite: 170 passed. CI-scoped repository lint, 87-file typing and
   five-file package typing (Linux/Windows) pass. All-files lint finds 421 issues,
   all in unchanged files identical to GitHub main. Full regression is in progress.
3. Isaac, 5090 and hardware runs remain unrun: release, runtime and qualified
   task bindings are missing. Hermetic object outcomes/timings are not measurements.
4. Freeze the updated source prospectively, retain the actual empty-ledger report,
   then qualify the real deployment; no campaign executor has been implemented.
5. Hardware review remains required before Phase C, which stays parked.

### Updated source pinned; real offline report and preflight retained

Source 958ed60 is prospectively pinned by scaffold e805cc9. Actual CLI reporting
of the committed empty ledger retains 80 missing trials, zero G3 timings and null
rates; it exits 2 and authorizes no measurement. The actual static preflight also
exits 2, with its updated source pin passing and all real deployment/release
blockers retained. Full regression: 2104 passed, 83 skipped, the same 20 baseline
failures, no new failed IDs. No real simulator was contacted.

Change Report: retained phase_b_summary.json, refreshed preflight/validation and
integrity hashes; verified suite unchanged and raw observations still empty.
The 170 core-only tests and full regression are complete; source was unchanged
since those checks. Live evaluation remains unrun for the recorded missing
runtime, qualification and GPU-release reasons. Phase C's review and separate
motion authorization remain mandatory.

### Hosted reporting-stage gates verified

Hosted run 39491862956 at 07b372f passes all 170 command-agent tests, lint and
typing on Python 3.10/3.12. Exact test counts were verified in completed job logs.
Evidence: reports/agents/command_agent/phase_b_ci.json, offline_reporting.
The operator's request to document, push, merge and proceed covers this completed
preparation stage. The actual measured campaign remains planned and blocked.

Change Report: retained hosted results and refreshed validation/integrity hashes;
source and registered suite unchanged. No source tests repeated after this
evidence-only change. The known baseline full-suite/typing failures remain
separate from green dedicated gates. No release or physical authorization was
inferred. The existing Phase C hardware review requirement remains in force.

## 2026-10-21 - Review of the 18-19 October simulation runs; limit-margin lever; GR00T provenance correction

The operator asked what went wrong across the archived 15-20 October desktop
session before continuing. Read from the entries above and the committed
reports, worst first: (1) 41 of 50 first-dataset takes press an operator bound
and the policy learns to aim there, so the client clips and holds (16 percent
of steps for v2, 638 holds for the 131-take corpus policy); (2) lower held-out
error with worse closed-loop results (v2 0.039 rad and 0 of 50 against the
plain recipe's 0.059 rad and 28 of 50; the approach recipe 0 of 50), the
same open-loop-fit trap the GR00T ledgers record; (3) goal-conditioned ACT on
the staged executor's 131 takes 0 of 50 with the step-by-step action trace
still unrun; (4) the withdrawn hover-then-descend rule predates the frozen
dataset; (5) 20 of 50 takes randomized, run-to-run noise about seven of
fifty; (6) the bench-weekend lines above remain PENDING, so no physical
evidence exists; (7) both GR00T Ludo provenance records name the PPO approach
checkpoint and carry an empty patch. Items 1 and 7 are addressed here; the
rest stay open in this order.

Change Report:
1. `synria_lerobot/act_training.py`: optional `action_limit_margin_deg` clamps
   the six joint actions of every training sample inside the operator bounds of
   `config/synria_limits.yaml` by that margin; the file must carry its operator
   signature and match the dataset's joint order; the manifest records the
   margin, file, signature and bounds. Default null; every recorded run is
   unchanged. `reports/sim_policy/pick_cup_17oct3_margin/` holds the prepared
   45-take retrain spec at 1.0 degree (planned, unrun). Runbook updated.
   `isaac/scripts/ludo_turn_executor.py` provenance now records the
   checkpoint's role, the policy server address and `git status` when dirty.
   Both GR00T eval provenance files gain a `correction` block naming the served
   policy and explaining the empty patch; no original field changed. README
   corrections list gains the entry.
2. Tests run: `tests/test_synria_act_training.py` (new validation, bounds and
   clamp test; the clamp half skips without torch) and `tests/test_dataset_limits.py`.
3. Not run: the real-trainer test (`test_synria_act_training_real.py`, needs
   the upstream trainer and torch), the retrain itself and its paired campaign
   (RTX 5090 and the Isaac scene; both on the desktop host). The pre-existing
   `test_refuses_bad_inputs` failure here is a missing `pyarrow` in this
   container, not a code fault.
4. Risks: a clamped target changes the demonstrations near the stops by up to
   one degree; held-out error is still measured against the raw actions, so a
   small bias at the bounds is expected and should be read against the
   closed-loop result, not alone. The lever treats the symptom in a frozen
   dataset; the next recording batch still keeps cups inside the reach.
5. Hardware safety review: not needed for this change; nothing here runs on the
   arm. Simulation only; never physical evidence.

### Baseline CI failures fixed on the same branch

The operator asked for the red CI (main since run 76, 2026-10-18) to be fixed
wherever convenient; fixed on this branch so the PR goes green in one place.

Change Report:
1. `synria_lerobot/recorder.py`: the decoded image is typed loosely, which the
   numpy 2.2 stubs on Python 3.10 need. `console/isaac.py`, `console/app.py`:
   the four POSIX-only calls (`getuid`, `sysconf`, `SIGKILL`, `fchmod`) carry
   `type: ignore[attr-defined]` for the Windows stubs; behaviour unchanged.
   `synria_lerobot/dataset_limits.py`: an empty dataset is refused before
   pyarrow is imported. Seven tests that need LeRobot through the readiness
   path or the dataset writer now skip without it, and `ci.yml` runs those
   seven files in the acceptance job, which installs LeRobot, so they still run
   in CI. `tests/test_checkpoint_average.py` skips its tensor test without torch.
2. Tests run here: full suite 2098 passed, 105 skipped, 0 failed (one
   collection error from `chess` not building on this container's Python
   3.13; CI installs it); `ruff`, `mypy` over the CI scope and
   `check_repo_hygiene.py` pass.
3. Not run: the Windows matrix and the acceptance job; both run on the PR.
4. Risks: none to behaviour; the type ignores are no-ops on Linux.
5. Hardware safety review: not needed.

### Windows matrix: first test run surfaced seven platform faults

With mypy passing on Windows for the first time, the Windows test stage ran and
failed seven tests; the acceptance job failed the two simulation readiness tests
because that path checks for ROS (`rclpy`) before opening sources.

Change Report:
1. `console/isaac.py`: the kill signal falls back to `SIGTERM` where `SIGKILL`
   does not exist, so the module imports everywhere; the supervisor stays
   Linux-only. `console/app.py`: the link file is secured with `os.chmod` by
   path, available on every platform. `sim_data_scaling.py`: study records
   keep posix path separators on every platform, as committed JSON should.
   Tests: the launcher fixture writes its path through `json.dumps`
   (backslashes were invalid JSON escapes); the Phase 0B fixture writes bytes
   so Windows text mode cannot add CRLF; the owner-only mode assertion applies
   on POSIX; the two supervisor signalling tests skip on Windows; the two
   simulation readiness tests also skip without `rclpy`.
2. Tests run here: the five touched files, 140 passed, 3 skipped; `ruff` and
   `mypy` over the CI scope pass.
3. Not run: the Windows matrix itself; it runs on the PR.
4. Risks: none to behaviour on Linux.
5. Hardware safety review: not needed.

## 2026-10-21 - Step trace for simulation campaigns

PR #8 merged (6d9bc0e), CI green on every job. Next open item from the review:
the step-by-step trace of the corpus policy's served actions, which the entry of
2026-10-19T14:20 named as the next session's first task and which never ran.

Change Report:
1. `synria_lerobot/sim_policy_runner.py`: optional `trace_path`; the runner
   writes one JSON Lines row per policy step (state, offered action or hold
   with reason, gripper guard, recovery, inference time, cup and gripper poses,
   cup lift, gripper-to-cup distance) and the report records the file and row
   count. `scripts/run_sim_policy_trials.py --trace`. Runbook section added.
   Default off; every recorded campaign is unchanged.
2. Tests run: `tests/test_sim_policy_runner.py` with a new trace test over the
   fake scene; `ruff` and `mypy` over the package pass.
3. Not run: a traced campaign in the Isaac scene (desktop host). The first
   target is the 131-take corpus policy at seed 2026 with the guard off, the
   0 of 50 campaign of 2026-10-19T14:40.
4. Risks: none to behaviour; a 50-trial trace is a few thousand rows.
5. Hardware safety review: not needed. Simulation only.

## 2026-10-22: Margin retrain and traced corpus campaign

Two simulation campaigns at placement seed 2026, Isaac scene in policy launch
mode with the real-arm driver skipped. Simulation lane; never physical evidence.

1. Margin retrain (`reports/sim_policy/pick_cup_17oct3_margin`): the plain
   45-take pick_cup row retrained with `action_limit_margin_deg` 1.0 (bounds
   verified 2026-10-17) scores 24 of 50 against the plain run's 28, inside one
   interval; paired, 18 both, 6 margin only, 10 plain only (exact McNemar p
   0.45). Hold events fall from 28 to 1. Held-out joint MAE 0.0568 rad mean,
   0.1132 max, gripper 0.0016 m. The margin removes the holds and does not move
   the success rate.
2. Traced corpus campaign (`reports/sim_policy/paired_seed2026_noguard`,
   `trace_simplace01_n131_20261022T052654Z.jsonl`): the 131-take corpus policy,
   guard off, place score, scores 0 of 50 again (2 lifted and dropped, 18 moved
   the cup without a lift, 12 reached without a grasp, 13 never reached, 5
   held most of the trial; 641 held steps). Finding from the trace: 46 of 50
   trials command a full close (at or above 0.016 m), first at a median
   gripper-to-cup centre distance of 3.1 cm (p10 2.5, p90 4.1). The staged
   executor's grasps sit at 2.6 cm on the same measure. Of the 21 trials whose
   closest approach is under 3 cm, 15 command a squeeze of at least 0.016 m in
   the 2 s before it; the closest any trial gets is 2.3 cm. The squeeze is
   commanded; it is timed on the approach rather than on the cup's position,
   fires before the gripper is around the cup, and after a miss the policy
   backs away and never retries. The executor closes only after reaching its
   grasp pose (`synria_lerobot/staged_executor.py`, descend to squeeze), so
   the cue the demonstrations carry is position, but every take arrives on time
   and the policy cannot tell time from position.
3. Next: a simulation-only diagnostic that refuses a close until the scene's
   gripper-to-cup distance is within the executor's grasp distance, to measure
   how much of the failure is the early close; then near-miss demonstrations
   that hold the gripper open, correct and close, which teach the position cue
   and a retry.

## 2026-10-22: Seated-grasp corpus campaign

Simulation lane; never physical evidence. Isaac scene in policy launch mode,
real-arm driver skipped, placement seed 2026, place score, guard off.

1. Corpus `staged_place_02`: 150 staged-executor takes recorded with a wrist-view
   look at the pre-grasp, a push-in seat check (centred within 6 mm, 8 mm past
   the cup's axis or a depth plateau), open-gripper corrections from seeded
   arrival offsets (112 offset takes), start-pose jitter and a squeeze held
   until the gripper width settles; 130 succeed, 122 record a correction, the
   20 failures are excluded. Study frozen with 8 held-out takes.
2. `simplace02_n122` (seed 17, 20000 steps, staged_place_01 recipe): held-out
   joint MAE 0.0375 rad mean, 0.0466 max, gripper 0.0010 m.
3. Campaign: 16 of 50 (32% [21, 46]) against the 131-take corpus policy's 0 of
   50 on the same placements; paired 16 new only, 0 old only, exact McNemar p
   3e-5. Lifted 3 cm in 38 of 50 against 2 (p 3e-11). Modes: 16 success, 11
   lifted and dropped, 11 reached the mark and not held there, 4 moved the cup
   without a lift, 4 reached without a grasp, 4 never reached; 34 failures run
   to the 30 s limit; 0.1% of steps held.
4. Finding: demonstrations that show a position-cued close, a correction and a
   firm squeeze move the learned policy from no grasps to lifting in three
   trials of four. The remaining gap is the carry and release: the policy
   reaches the mark and drifts or lets go away from it.
5. Next: inspect the 22 lifted failures' carry and release in the step trace,
   and compare against the executor's lower and release phases.

## 2026-10-22: Traced campaign of the seated-grasp policy; recovery executor

Simulation lane; never physical evidence.

1. Traced rerun of `simplace02_n122` on the same 50 placements
   (`reports/sim_policy/staged_place_02/trials_simplace02_n122_traced_20261022T211224Z.json`,
   trace beside it): 15 of 50 against 16 untraced. In 49 of 50 trials the cup
   moves 3 mm before the lift with the open gripper about 2 cm short of the
   cup's axis and 1.5 to 2.5 cm across it: the leading fingertip strikes the
   wall. The offset is a constant world bias toward -y (mean 14.7 mm, sd
   7.1); successes arrived 6 to 13 mm across, failures 15 to 30. In the
   recordings the cup moves before the lift in 69 of 150 takes with the
   gripper 6.5 mm across at the median, the push-in, never a fingertip.
   The bias's cause is not established: the recordings cover the same cup
   bearings, and the scene's gripper pose matches the kinematic centre.
2. Failure modes of the 35: 11 pushed away and never lifted; 17 lifted and
   released 3 to 6 cm from the mark (10 of them with the cup ending on its
   side); 3 carried the cup away without placing it; 3 dropped it 10 to 18 cm
   out; 1 other. No hover over 1 s. The operator, watching, saw the same
   fingertip pushes, retries without backing off, and a policy that keeps
   acting after a placement; the recordings end mid-retreat at the score and
   contain no retry.
3. Executor `staged_expert_v2`: backs out of a fingertip shove (cup moved 4 mm
   sideways, gripper more than 10 mm across the cup's planned position),
   holds after the lift to confirm the cup rose, and with `--finish-at-rest`
   ends each take back at the start pose, open and held still. Pilots on seed
   5026: pilot 7 (shove checked only at the seat) grasped shoved cups; pilot 9
   (offset measured from the moved cup) never backed out; pilot 10, 10 of 10,
   backed out once in each of the five brushing takes and in none of the
   others, peak sideways shove 5.5 to 8.7 mm against 9.5 to 16 in pilot 9.
4. Recording `staged_place_03`: 150 takes, seed 6026, offset fraction 0.7,
   brush fraction 0.3, finish at rest.

## 2026-10-22: Recovery-executor corpus and its campaign

Simulation lane; never physical evidence.

1. Corpus `staged_place_03`: 150 takes of `staged_expert_v2` at placement seed
   6026 with `--brush-fraction 0.3 --finish-at-rest`; 138 succeed, 12 end
   infeasible without a lift and are excluded. 49 successes back out after a
   fingertip shove (45 of them brushing takes), 101 record a correction, and
   all 138 hold after the lift and end at the rest pose. Median take 26.5 s,
   p90 30.9 s (staged_place_02: 18.2 and 20.0).
2. Study frozen with 8 held-out takes and one 130-take row on the
   staged_place_02 recipe; trained 20000 steps.
3. Campaign on placement seed 2026: 3 of 50 placed (6% [2, 16]) against 16
   for `simplace02_n122`, paired exact McNemar p 0.002. Lifts are unchanged,
   40 against 38 (p 0.80), and 32 of the 40 bring the cup within 3 cm of the
   mark; 47 trials run to the 30 s limit. Recorded in
   `reports/sim_policy/paired_seed2026/PAIRED.md`.
4. Open: whether the place fails on the 30 s limit (the corpus's own p90 is
   over it) or on the rest-pose return moving a placed cup. Next, a traced
   rerun of the same checkpoint, and a rerun with a longer trial limit.
5. Traced rerun of `simplace03_n130` with a 45 s trial limit on the same
   placements (`reports/sim_policy/staged_place_03/trials_simplace03_n130_traced45_20261023T014919Z.json`,
   trace beside it): 7 of 50 against 3 at 30 s, so the limit explains little.
   20 lift the cup, carry it within 0.1 to 2.9 cm of the mark and set it down
   elsewhere; 13 let go in mid-air, 12 of them after passing within 3.2 cm of
   the mark; 2 still hold it at 45 s; 6 touch it without a lift; 2 never reach.
   In 30 of 45 trials the cup slides 2 cm sideways before it is 6 cm up (median
   1.7 cm), where the executor lifts straight up 8 cm. At every re-plan the arm
   jumps (median 4.4 degrees, p90 7.7, against 3.6 and 5.6 for
   `simplace02_n122`), with the joints stepping up at each new chunk and
   drifting down through it: the chunks alternate between lowering the cup and
   rising toward the rest pose.
6. Windowed retrain `simplace03trim_n130` (`frame_windows` in the training
   configuration; 36600 of 57077 frames): 2 of 50 placed, 30 lifted, against 3
   and 40 unwindowed and 16 and 38 for `simplace02_n122`. The cut segments were
   not the cause; the next corpus is recorded with the corrected planner
   (approach budget, full release, higher retreat), without brushing arrivals
   and without the return to rest, so it differs from staged_place_02 only in
   the fixes.


## 2026-10-29: Corrected-planner corpus and its campaign

Simulation lane; never physical evidence.

1. The 23 Oct recording of `staged_place_04` failed because the chain launched
   Isaac in record mode, where the sim arm mirrors the leader on `/joint_states`
   and ignores `/isaac/policy_joint_targets`; all 136 takes timed out in the
   approach phase with no lift. Kept as
   `~/synria-sim-datasets/staged_place_04_failed_recordmode_20261023`, never
   trained on.
2. Host: NVIDIA userspace 580.196.07 was installed on 28 Oct over the loaded
   580.178.04 module; rebooted 29 Oct before any GPU work. The first Isaac
   launch after the reboot crashed at 14 s (gpu.foundation, before the first
   frame); the relaunch ran.
3. Corpus `staged_place_04` re-recorded in policy mode: 150 takes of the
   corrected planner (approach budget, full release, higher retreat) at
   placement seed 7026, no brushing arrivals, no return to rest. 119 succeed;
   22 end infeasible without a lift and 9 miss the score, all 31 excluded.
   Median take 18.6 s, p90 26.2 s. Summary
   `reports/sim_policy/staged_demos/demonstrations_cup_pick_and_place_20261029T203910Z.json`.
4. Study frozen (8 held out, one 111-take row, staged_place_02 recipe, 20000
   steps, seed 17). Held-out joint MAE 0.036 rad mean, 0.041 max, gripper
   0.0009 m; final loss 0.455, 4.86 epochs.
5. Campaign on placement seed 2026 (`reports/sim_policy/staged_place_04/trials_simplace04_n111_20261029T230754Z.json`):
   3 of 50 placed (6% [2, 16]) against 16 for `simplace02_n122`, paired exact
   McNemar p 0.004. 29 lifted, 22 of them within 3 cm of the mark at some
   point, 3 stayed; lifted trials ended a median 11.8 cm from the mark. 21
   never lifted, 15 of those never within 3 cm of the cup. 47 ran to the 30 s
   limit, no holds, guard fired on 25 steps. The incumbent stays in the
   register.
6. Reading: the cleanest corpus so far (and the best held-out error) scores
   the same as staged_place_03, so neither the return to rest nor the
   brushing arrivals explains the place failure. Checked against the
   demonstration summaries: staged_place_02 never had brushing arrivals (the
   recorder gained `--brush-fraction` after it was recorded; only
   staged_place_03 used it, 45 takes), and all three corpora carry the same
   deliberate arrival offsets and corrections at a 0.7 fraction (97, 115 and
   87 successful takes). What staged_place_03 and staged_place_04 share and
   staged_place_02 lacks is the executor of `a257ae0`: the secured hold after
   the lift in every successful take (138 and 119 against 0) and the back-out
   logic (49 and 2 back-outs). Next candidates, one at a time: record more
   takes of the staged_place_02 recipe with its own code (`83c78c3`) to test
   data scaling and the corpus draw; remove the secured hold from the current
   executor and re-record; or evaluate `simplace02_n122` and `simplace04_n111`
   with a 45 s limit on the same placements.

Change Report: added the campaign row and reading to
`reports/sim_policy/paired_seed2026/PAIRED.md`; study, trials and training
artifacts committed. Tests: none (reports only). Not run: nothing else. No
hardware was used or commanded; no robot safety review is needed.

## 2026-10-30: staged_place_02 recipe at scale, with the seat fallback

Simulation lane; never physical evidence.

1. Reading correction (commit `27faa8f`): staged_place_02 never had brushing
   arrivals; what staged_place_03 and 04 share and 02 lacks is the `a257ae0`
   executor's secured hold after the lift and its back-out logic. All three
   corpora carry the same deliberate arrival offsets and corrections.
2. Operator direction: collect more data of the recipe that places. A read-only
   git worktree of the repository at `83c78c3` (the commit that froze
   staged_place_02) supplies that recipe's recorder and executor unchanged.
3. First attempt, plain recipe, stopped after 31 takes (28 succeed, 3 abandoned)
   when the operator, watching the scene, saw the executor close around a centred
   cup and withdraw without squeezing. Measured in staged_place_02's summary: 19
   of its 20 abandoned takes failed the seat gate with the cup within 1.4 mm of
   centre, 5.5 to 8 mm deep and 12.7 to 15.8 mm up, against an 8 mm depth
   minimum and a 15 mm height floor. Kept at
   `~/synria-sim-datasets/staged_place_05_aborted_02recipe_20261030`, never trained.
4. Executor change on the worktree branch `sp02-recipe-seat-fallback`
   (`4965bdd` on `83c78c3`): when the corrections are spent and the cup is within
   6 mm of centre, at least 5 mm deep and at least 12 mm up, squeeze rather than
   give up; the check entry records `seat.fallback`. Two tests added; 18 pass.
   Pilot of 12 takes on seed 8026: 12 succeed, the fallback firing on takes 6 and
   10 (7.4 and 7.6 mm deep), both lifting.
5. Corpus `staged_place_05`: 300 takes at placement seed 8026, offset fraction
   0.7, start jitter as before; 299 succeed, 1 abandoned (take 240: 4.7 mm deep,
   12.5 mm up, under the fallback floor). Median take 18.5 s, p90 22.2 s. The
   fallback fired in 23 of the 299 successes. Summary
   `reports/sim_policy/staged_demos/demonstrations_cup_pick_and_place_20261030T023143Z.json`.
   The chain lost its working directory after relaunching Isaac and ended before
   training; the study was relaunched on its own.
6. Study frozen (`f831a45`): 8 held out, nested rows of 122 and 291 takes on the
   staged_place_02 training recipe, 20000 steps, seed 17. Held-out joint MAE
   0.0196 rad mean (0.0319 max) for 122 takes, 0.0215 (0.0364) for 291.
7. Campaigns on placement seed 2026 (`reports/sim_policy/staged_place_05/`):
   `simplace05_n122` 15 of 50 (30% [19, 44]), 36 lifted, guard on 39 steps, 35 at the
   30 s limit; paired with `simplace02_n122` (16) 11 new-only, 12 incumbent-only,
   exact McNemar p 1.0. `simplace05_n291` 20 of 50 (40% [28, 54]), 46 lifted, 27
   within 3 cm of the mark at some point and 20 staying, guard on 2 steps, 30 at
   the limit; paired with the incumbent 16 new-only, 12 incumbent-only, p 0.57;
   paired with its own 122-take row 6 and 1, p 0.125. Recorded in
   `reports/sim_policy/paired_seed2026/PAIRED.md`.
8. Reading: the recipe reproduces on a fresh corpus draw, and doubling the data
   lifts more cups (46 against 38) and places 4 more, inside the tie band. The
   register decision waits on placement seed 2027, where `simplace05_n291` and
   `simplace02_n122` run 50 trials each (`paired_seed2027/`).

Change Report: added two campaign rows and a reading to
`reports/sim_policy/paired_seed2026/PAIRED.md`; study, trials and training
artifacts committed; the recipe change lives on the worktree branch, not on this
branch. Tests: `tests/test_staged_executor.py`, `tests/test_demo_engine.py` at
`4965bdd`, 18 pass. No hardware was used or commanded; no robot safety review is
needed.

## 2026-10-30: Serving-cadence checks, and private identifiers removed

Simulation lane; never physical evidence. Nothing here is a campaign result.

1. Seed-2027 campaigns stopped by the operator after 10 trials of `simplace05_n291`
   (no report written; the incumbent's did not run). The register decision is still open.
2. `simplace05_n291` served with `--replan-every`, placement seed 2026, stopped by the
   operator: every command 2 trials, every 5 commands 7 trials, 1 placed. These traces are
   kept for their step detail. They are too few to compare with the 20 of 50 baseline.
3. Evidence, logs and scripts now carry board labels, `<lan-address>` and `<home>`
   (`physical_ai_lab/portable.py`, `scripts/check_repo_hygiene.py`). Recorded paths are expanded
   when read back. A receipt is compared with its checkpoint's manifest in portable form, since
   that manifest sits under the checkpoint's content hash; all 26 step-20000 receipts and the
   three vault copies verify. Hashes recorded in the command-agent audit reports cover files
   that changed in this scrub, so those stored values no longer match the current bytes.

Change Report: tests 2228 passed, 18 skipped, 2 failed. The same two fail without this work
(`test_synria_description_structure_is_simulation_ready`,
`test_clamp_holds_joints_inside_the_bounds_and_keeps_the_gripper`). No hardware was commanded.

## 2026-11-24: MimicGen-style cup takes, trained and scored

Simulation lane; never physical evidence.

1. `mimiccup01_merged`: ACT, the 45-take baseline's config except the dataset,
   trained 20,000 steps on 212 takes (45 teleoperated, 167 generated in the
   Isaac scene, commit `92cbe1d`). Held-out probe error at 20,000 steps is close
   to the baseline's, slightly worse on Joint2 and Joint5.
2. Paired campaign at placement seed 2026 (0.2 s command period, 0.5 s response
   timeout, start pose from the frozen human dataset): 31 of 50 lifts. The
   45-take baseline `simcup17oct3_n045` at 20,000 steps re-scored in the same
   session: 27 of 50 (28 of 50 on 2026-10-18).
3. Paired outcome: 18 both, 13 new only, 9 baseline only, 10 neither; exact
   McNemar p 0.52. Median time to lift 13.4 s against 17.6 s. A gap of 4 is
   inside the register's tie band, so the kept policy stays. The new policy
   replaces it only if it scores at least as many on placement seed 2027.
4. A first launch of this scoring on 2026-11-23 ended with the session before
   any trial report was written; this run is the complete one. Reports:
   `reports/sim_policy/mimic_cup_01/trials_*_step-000020000_*.json`.
5. 2026-11-25, placement seed 2027, same settings: `mimiccup01_merged` 44 of
   50, the 45-take baseline re-scored 26 of 50 (23 on 2026-10-19). Paired: 25
   both, 19 new only, 1 baseline only, 5 neither; exact McNemar p 0.00004.
   Median time to lift 12.6 s against 17.6 s. Over both seeds, 75 of 100
   against 53 of 100 (32 new-only, 10 baseline-only, p 0.0009). The new policy
   scored at least as many on the second seed, so under the register's rule it
   replaces `simcup17oct3_n045` as the kept `pick_cup` policy. Copy at
   `~/synria-policies/pick_cup/mimiccup01_merged-step020000/`, content hash
   checked against its record. Simulation only; no policy has run on the arm.

## 2026-11-25: Training data loader workers

Simulation lane; never physical evidence.

1. Throughput sweep (2026-11-24, measured while scoring ran): 0, 4, 8 and 12
   workers gave 61, 422, 666 and 717 samples per second on the merged cup
   dataset; 8 is the knee.
2. `simcup17oct3w8_n045`: the 45-take recipe of `simcup17oct3_n045` (seed 17,
   20,000 steps, same frozen dataset and the same 45 training episodes) with
   `dataloader_workers` 8. Training took 11 min 25 s against 42 min 18 s with
   none. Held-out probe error close to the original (Joint2 0.138 against
   0.123, Joint5 0.127 against 0.110).
3. Paired campaign at placement seed 2026: 9 of 50, against 27 of 50 for the
   original re-scored on 2026-11-24 (3 new-only, 21 original-only, exact
   McNemar p 0.0003).
4. Batch check: 40 shuffled batches (320 samples) with 0 and 8 workers were
   identical in sample indices, both camera images, states and actions. The
   workers do not change what the model sees; the gap comes from the training
   run, most likely a different random-number stream once decoding leaves the
   main process. Workers stay at 0 (the default) until a repeat run settles
   whether this is run-to-run spread of the recipe.
5. Repeat run `simcup17oct3w8r_n045`, same config and seed as item 2: 22 of
   50 at placement seed 2026. Against the original (27): 7 new-only, 12
   original-only, p 0.36. Against the first 8-worker run (9): 13 new-only, 0
   first-only, p 0.00024. The weights of the two same-seed runs differ, so GPU
   training is not reproducible, and one recipe has scored from 9 to 28 of 50
   across runs, wider than the register's 8-trial tie band. The 9 of 50 was
   run-to-run spread; no mechanism ties it to the workers. Workers stay off by
   default until the owner decides between single runs and several training
   runs per recipe.
6. Decision (owner, 2026-11-25): workers on. New study configs write
   `dataloader_workers` 8 (`scripts/prepare_sim_study.py` default, was 2); a
   config without the key still means 0. Recipes are compared over at least
   three training runs each; the two cup recipes (`simcup17oct3_n045` and
   `mimiccup01_merged`) are being repeated on that basis.

## 2026-11-25: Cup recipes over three training runs each

Simulation lane; never physical evidence.

1. Two more runs of the generated-take recipe (`mimiccup01w8_merged`,
   `mimiccup01w8r_merged`): config of `mimiccup01_merged` with
   `dataloader_workers` 8, seed 17, 20,000 steps, on the packed merged dataset
   the frozen probes are tied to. 32 min each.
2. Every run scored with 50 trials at placement seeds 2026 and 2027, period
   0.2 s, response timeout 0.5 s; the same placements in every report (within
   0.02 mm). The two 45-take runs with 8 workers were scored on seed 2027 for
   the first time.

| Recipe | Run | Seed 2026 | Seed 2027 | Total |
|---|---|---|---|---|
| 45 human + 167 generated | `mimiccup01_merged` | 31 | 44 | 75 |
| | `mimiccup01w8_merged` | 44 | 39 | 83 |
| | `mimiccup01w8r_merged` | 38 | 42 | 80 |
| | all three | 113 / 150 | 125 / 150 | 238 / 300 |
| 45 human | `simcup17oct3_n045` (re-scored) | 27 | 26 | 53 |
| | `simcup17oct3w8_n045` | 9 | 20 | 29 |
| | `simcup17oct3w8r_n045` | 22 | 26 | 48 |
| | all three | 58 / 150 | 72 / 150 | 130 / 300 |

3. Paired by placement (lifts summed over the three runs of each recipe): the
   generated-take recipe did better on 34 and worse on 2 placements at seed
   2026, better on 31 and worse on 2 at seed 2027; over all 100, 65 against 4,
   two-sided sign test p 3e-15. The weakest generated-take run (75) beats the
   strongest 45-take run (53).
4. The gain holds across training runs. `mimiccup01_merged` stays the kept
   `pick_cup` policy. The generated moves still stay within 19.2 degrees of
   bearing and 1.9 cm of radius of their source takes.

## 2026-12-01: Second set of generated cup takes

1. `scripts/record_mimic_demonstrations.py` with placement seed 7026, 200
   takes, the same source dataset and held-out episodes as `mimic_cup_01`,
   every other option at its default; scene in policy mode with no arm
   driver. A 2-take pilot (`mimic_cup_pilot02`, kept outside the repository)
   lifted both.
2. 156 of 200 lifted and are kept; 27 could not be solved for their
   placement; 17 slipped, 13 from source episode 47 and 4 from episode 45.
   The kept moves reach 34.1 degrees of bearing and 2.7 cm of radius.
3. Not yet merged with the 50-take dataset or trained. Next, on the owner's
   word: merge, train three times at 8 loader workers, score at seeds 2026
   and 2027 against 238 of 300.
   Report: `reports/sim_policy/mimic_cup_02/demonstrations_mimic_pick_cup_20261201T060653Z.json`.
- 2026-12-10T02:45:00Z: Simulation session "Cup pick and place, 9 Dec, 1" recorded in Isaac record mode: 25 takes, 20,632 frames, all labelled success by the operator. Joint2 read 101.2 to 102.7 deg at the folded rest, so 19 of 25 takes failed `state_action_limits` under the 1 deg tolerance; with the new Joint2 recording tolerance of 3 deg (see DECISIONS, 2026-12-09) all 25 pass every gate. Not yet converted or trained. Simulation lane only.
- 2026-12-10T20:15Z - Study `cup_place_9dec1` scored: four ACT policies trained on the 22 training takes of the 9 Dec simulation place session (three repeat runs and one with temporal ensembling) placed the cup in 0, 1, 1 and 0 of 50 Isaac trials, against 16 of 50 for `simplace02_n122`. Operator decision: the session is not used for training and nothing enters the policy register. Records: `reports/sim_policy/cup_place_9dec1/STUDY.md`, `FAILURE_MODES.md`, `trials_*.json`; traces on the large-file drive. Found: the policy server ignores SIGINT.
- 2026-12-13T04:41Z - Policy server stop fix: `serve_synria_policy.py` ignored SIGINT when started as a background job (`cmd &` in a script), which stalled the `cup_place_9dec1` scoring twice. It now restores the SIGINT handler and treats SIGTERM the same way. Test in `tests/test_synria_policy_server.py`.
- 2026-12-15 - Phone AR teleoperation built on branch `feat/phone-ar-teleop`: `synria_lerobot/console/phone.py`, settings `config/synria_phone_teleop.json`, console flags `--phone ios|android|demo`, Isaac supervisor policy mode for phone consoles, input provenance in take metadata and quality records. Tests with mocked HEBI and WebXR streams and a deterministic scripted-phone demo that records two LeRobot takes passing every gate. Not run with a real phone or Isaac yet; `lerobot[phone]` not installed in the recording environment.
- 2026-12-15 - Operator approved the phone extra: `pip install -e '.[phone]'` in the recording environment added hebi-py 2.11.0, teleop 0.1.5 and transforms3d 0.4.2 and changed nothing else (cryptography 41.0.7 already present). With the real `teleop` package, the console's Android server refused a request without the pairing key (403), served the page with it (200, pairing cookie set), had no loopback listener and stopped on close. A HEBI network lookup ran and saw no modules (no phone app open). No phone has connected yet.
- 2026-12-15 - Phone console brought up to just before recording on `rtx-5090-workstation`: console in simulation Android phone mode, Isaac policy scene launched from the console (launcher commit e650f2f). The first launch shut down cleanly after 27 s with no error or core dump; the second stayed up and read "Phone targets and sim arm in sync: largest joint difference 0.8 deg". Measured rates over a few seconds: phone targets about 30 Hz, `/isaac_joint_states` about 29.8 Hz, wrist camera 27 to 29 Hz, overhead camera about 29.5 Hz. From `jetson-agx-thor` (wired, same home subnet) the live Android page was refused without the pairing key (403) and served with it (200), its script loaded only with the pairing cookie, and the WebSocket was refused without the key and accepted with the cookie. Not tested: a phone on Wi-Fi and the iPhone's HEBI discovery. No take was recorded; the stack was stopped. PR #40 merged as d4fa036.
