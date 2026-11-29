# Evidence

Recorded device measurements, simulation outcomes and corrections. Device plots
use NVIDIA green; simulation plots use blue. Charts are regenerated from report
files by [plot_evidence.py](../../scripts/plot_evidence.py), with
[source hashes and data gaps](figures/sources.json).
The physical Synria bench steps planned for 2026-10-18 and their evidence files
are indexed in [BENCH_WEEKEND_2026-10-18.md](BENCH_WEEKEND_2026-10-18.md); all
of them are implemented, unmeasured until that page links a report.

## What Was Measured

| Workload | Hardware and date | Scope / record |
| --- | --- | --- |
| GR00T eager and TensorRT inference | AGX Thor 128GB, 120W, 2026-08-20 | BF16, batch 1, 100 iterations after 10 warmups; simulated dataset inputs. [Benchmark](../../reports/thor_trt_benchmark/thor_trt_benchmark.json) |
| CUDA matmul, camera grab, thermal/power probe | Orin NX, MAXN_SUPER, 2026-08-20 | 9.9-second run. [Probe](../../reports/jetson/yahboom_day_one/day_one_smoke.json), [provenance](../../reports/jetson/yahboom_day_one/provenance.json) |
| ACT policy, cup lift, data-scaling study | RTX 5090 / Isaac Sim 5.1, 2026-10-18 and 2026-10-19 | Simulation lane only. 45 teleoperated takes, 20,000 steps, 50 seeded placements: 28 of 50 lifts (seed 17), 25 of 50 (seed 23), 23 of 50 on a second placement seed; 0 of 50 at 35 takes, 4 of 50 at 40 takes; scripted executor 50 of 50. 2026-11-25: with 167 generated takes added, 31 of 50 and 44 of 50 on the second placement seed (45-take policy re-scored: 27 and 26). [generated-take trials](../../reports/sim_policy/mimic_cup_01/), [45-take trials](../../reports/sim_policy/paired_seed2026/trials_simcup17oct3_n045_step-000020000_20261018T192549Z.json), [campaign table](../../reports/sim_policy/paired_seed2026/PAIRED.md), [study](../../reports/sim_policy/pick_cup_17oct3/study.json) |
| Synria arm planning through MoveIt | rtx-5090-workstation, 2026-10-29 | Simulation planning only, using an approximate collision model in an empty scene: 50 of 50 valid joint-space goals planned; planning time median 11.6 ms, p95 12.4 ms. No robot moved. [Campaign record](../../reports/simulation/synria_moveit_planning.json) |
| Stationary SLAM resource recording | jetson-orin-nx, 2026-09-16 | Recorded device workload with the robot stationary: 300.7 s recording, board input power VDD_IN p50 11,060.7 mW during recording, slam_toolbox RSS peak 647.1 MB. No motion, drift, loop-closure or navigation result. [Session record](../../reports/slam/sessions/2026-09-16_stationary/session.json), [provenance](../../reports/slam/sessions/2026-09-16_stationary/provenance.json) |
| Stationary SLAM bag replay | jetson-orin-nx, 2026-10-30 | Recorded-data replay, not a new driven session: 100 map updates; 61 occupied and 482 free cells in the final grid; slam_toolbox RSS peak 36.3 MB, CPU 14.4 s, board input power VDD_IN p50 5.634 W. Independent map frames and a stationary input do not establish aligned map accuracy or navigation performance. [Replay record](../../reports/slam/sessions/2026-09-16_stationary/offline_replay_2026-10-30/metrics.json) |
| Ludo executor placements | RTX 5090 / Isaac Sim; post-fix runs 2026-08-19, frozen aggregate 2026-08-20 | Scripted components, PPO policy, kinematic attach and release-hold. [Run](../../reports/ludo_soak_s10/provenance.json), [separate post-fix aggregate](../../reports/ludo_stats_frozen/stats_2026-08-20T050701Z_reports_ludo_soak_s1%5B012%5D.json) |

The [evidence-scope decision](../decisions/2026-10-30-measured-evidence-scope.md)
keeps these planner, resource and simulation outcomes separate from physical skill
acceptance. The ACT result above was already committed; these rows index existing
records and add no new measurements.

## Device Results

### Thor Inference

![Recorded Thor eager and TensorRT latency ranges, medians, means and standard deviations](figures/thor_latency.png)

Eager measured **126.6 ms median / 7.9 Hz**; TensorRT measured
**101.6 ms median / 9.8 Hz**. The figure shows recorded minimum, maximum,
median, mean and standard deviation. The JSON and log describe 100 iterations
but retain no individual timing array, so a raw distribution cannot be drawn.
[JSON](../../reports/thor_trt_benchmark/thor_trt_benchmark.json),
[log](../../reports/thor_trt_benchmark/bench.log), [SVG](figures/thor_latency.svg).

![Thor preprocessing, backbone and head component medians displayed side by side](figures/thor_components.png)

Component medians are shown separately for eager and TRT. **They are not
summable into the end-to-end figure.** No stacked total is constructed.
[Source](../../reports/thor_trt_benchmark/thor_trt_benchmark.json),
[SVG](figures/thor_components.svg).

### Thor Thermal and Power Scope

![Thor raw GPU temperature samples and separately recorded rail peaks](figures/thor_thermal_power.png)

The 31 GPU temperature samples reach **42.0 C**; the benchmark record reports
no throttling observed over this run. The benchmark JSON's own throttling note
quotes a junction peak near 40.5 C, while the raw samples reach tj 42.1 C; the
chart plots the raw GPU samples and the source is left unaltered (see
[data gaps](DATA_GAPS.md)). The temperature file contains no rail
time series; only the separately recorded rail peaks can be shown.
**This is a short benchmark, not a soak test.**
[Samples](../../reports/thor_trt_benchmark/thermal_samples.json),
[peak/throttling record](../../reports/thor_trt_benchmark/thor_trt_benchmark.json),
[SVG](figures/thor_thermal_power.svg).

### Orin NX Day-One Probe

![Orin matmul percentiles, camera interval summaries, thermal summaries and rail summaries](figures/orin_day_one.png)

The figure shows recorded matmul percentiles, camera interval summaries,
temperature p50/peak and rail p50/peak. Labels round for readability; exact
values remain in the source. Raw timing, temperature and power sequences are
not retained in the JSON, so no distribution or temporal trace is inferred.
**The 9.9-second probe is not sustained validation.**
[Probe](../../reports/jetson/yahboom_day_one/day_one_smoke.json),
[device/date](../../reports/jetson/yahboom_day_one/provenance.json),
[SVG](figures/orin_day_one.svg).

## Simulation Results

![Ludo successful first-try placement errors shown separately for pre-fix and post-fix configurations](figures/ludo_placement.png)

Each point is one successful first-try placement error from
[reports/ludo_stats.csv](../../reports/ludo_stats.csv). The pre-fix and post-fix
configurations have separate axes. The figure never reads the
sentinel-bearing `closest_approach_mm` column. It excludes failed attempts and
does not mix in the separately scored GR00T lane.
Percentiles here and in the frozen records are index-based nearest-rank values:
the sorted sample at index `round(p * (n - 1))`. Linear interpolation on the
same 32 post-fix values would give p95 26.6 mm rather than 24.6 mm.
[Aggregation code](../../scripts/plot_evidence.py), [SVG](figures/ludo_placement.svg).

The historical pooled summary records **p50 19.3 mm / p95 30.1 mm** over
successful first tries across both configurations. That is a description of the
retained pooled artifact, not a new homogeneous-campaign claim; the chart shows
the blocks separately. The post-fix block records **32/36 first tries** and **35/36 turns** after the
executor's built-in single retry (3 of 36 turns succeeded on retry; 4 retries
ran across 40 attempts), with successful-error p50 **19.2 mm** and p95
**24.6 mm**.
[Pooled record](../../reports/ludo_stats_frozen/stats_2026-08-20T050701Z_reports_ludo_soak_sSTAR.json),
[post-fix record](../../reports/ludo_stats_frozen/stats_2026-08-20T050701Z_reports_ludo_soak_s1%5B012%5D.json).

**These are Isaac Sim outcomes, not physical manipulation.** The executor uses
scripted components and simulator attach/release interventions.
[Executor](../../isaac/scripts/ludo_turn_executor.py),
[limits](../../reports/NOT_CLAIMED.md).

### MoveIt 2 planning for the Synria arm, simulation only

`scripts/linux_rtx/moveit_planning_campaign.py` sends joint-space goals to
`move_group` through the MoveGroup action with `plan_only` set, after each
goal has passed `check_state_validity`. On 2026-10-29, with the headless
launch and the approximate collision model: **50 of 50** goals planned
(seed 2026, RRTConnect, 5 s budget), median planning time
**11.6 ms**, p95 12.4 ms, max 12.6 ms; trajectories of
11 to 28 points, median duration 1.95 s after time parameterization;
5 sampled goals were in self-collision and resampled before planning. The collision
model is owner-authored primitives around the arm's measured joint
kinematics and limits (the vendor meshes are not in this repository), the
scene is empty, and nothing moved: this is planner evidence, not motion
evidence. The earlier smoke test, which passed on a timeout, is removed.
[Campaign record](../../reports/simulation/synria_moveit_planning.json).

### Learned policy: ACT on teleoperated takes, simulation only

An ACT policy (LeRobot 0.6.1) trained on 45 teleoperated takes, recorded with
the real leader arm driving the Isaac Sim follower, lifts the cup (3 cm for 1 s)
on **28 of 50** seeded placements at 20,000 steps; a second training seed gives
25 of 50 and a second placement seed 23 of 50. The same recipe on 35 and 40
takes gives 0 of 50 and 4 of 50. Adding 167 takes generated in the scene from
the teleoperated ones (MimicGen-style replays to new cup placements) lifts 31
of 50 and 44 of 50 on the second placement seed, against 27 and 26 for the
45-take policy re-scored in the same session (2026-11-25). The scripted staged
executor lifts 50 of 50 on the same placements. Every trial file carries `lane: simulation` and
`physical_evidence: false`; no learned policy has run on the physical arm.
[45-take trials](../../reports/sim_policy/paired_seed2026/trials_simcup17oct3_n045_step-000020000_20261018T192549Z.json),
[scripted trials](../../reports/sim_policy/staged_seed2026/trials_staged_expert_pick_cup_20261018T221650Z.json),
[campaign table](../../reports/sim_policy/paired_seed2026/PAIRED.md),
[data-scaling study](../../reports/sim_policy/pick_cup_17oct3/study.json).

### Learned policy: placing the cup on its mark, simulation only

On the harder task of placing the cup on its mark (place score, 3 cm), with the
same 50 seeded placements (seed 2026) for every row: goal-conditioned ACT on
131 flawless scripted demonstrations placed **0 of 50** and lifted 2. On 122
demonstrations that keep deliberate off-target arrivals and their corrections,
it placed **16 of 50** and lifted 38 (paired exact McNemar p 3e-5). The same
recipe at 291 demonstrations placed 20 of 50 and lifted 46, inside the noise
against 16 (paired p 0.57). Corpora that add back-outs and a return to rest
placed 3 of 50. The scripted executor places 50 of 50. A second placement seed
(2027) is still to run before either corpus size is adopted. No learned policy
has run on the physical arm.
[Paired campaigns](../../reports/sim_policy/paired_seed2026/PAIRED.md),
[corrections corpus](../../reports/sim_policy/staged_place_02/),
[291-take study](../../reports/sim_policy/staged_place_05/).

## What the Corrections Revealed

![GR00T Ludo raw apparent success of 1 out of 20 corrected to 0 out of 20 because no grasp, lift or release occurred](figures/gr00t_correction.png)

The old geometric rule accepted a cup already near an adjacent target. The
recorded apparent success had **30.4 mm target error**, but `grasped`,
`lifted` and `released` were all false. The corrected result is **0/20**.
The figure uses simulator event records, not physical object-success ground
truth. The old and corrected rules are deliberately not compared on a shared
metric axis.
[Corrected sidecar](../../reports/ludo_groot17_eval01/session_summary_corrected.json),
[raw summary](../../reports/ludo_groot17_eval01/session_summary.json),
[SVG](figures/gr00t_correction.svg).

The target was not observable in that GR00T run's constant instruction or
rendered observation. It is not a fair goal-conditioned placement comparison.
[Investigation and correction](../notes/groot17_eval01_findings_2026-08-20.md).

The earlier **128 ms / 7.8 Hz TensorRT attribution is also retracted**. It was
a torch.compile baseline; the TRT stage failed on missing `matplotlib`.
The recovered benchmark is the Thor result above. Numeric parity was not
recorded for it; it was measured on 2026-11-28 for checkpoint-40000 on
JetPack 7.2.2: pass, lowest cosine 0.99996 over 20 observations
([results](../../reports/thor_trt_parity_2026-11-28/RESULTS.md)).
[Correction record](../notes/instrumentation_pass_2026-08-19.md),
[benchmark](../../reports/thor_trt_benchmark/thor_trt_benchmark.json).

## What Is Not Established

Autonomous real-arm pick/place, physical object-success ground truth, and
sustained thermal/safety validation.
These exclusions are stated in [NOT_CLAIMED](../../reports/NOT_CLAIMED.md).

## Media: What the Camera and Geometry Show

### G3 Perception Overlay

[Watch the existing G3 demo](../../reports/g3_session_01/g3_demo.mp4).

This first-party composition shows a simulated wrist view with ER-2 cup-fix
round-trip/age overlays and ACT control phase. It illustrates observation timing
and camera framing, not physical-arm success. Vendor robot geometry is depicted.
The view can be visually ambiguous without the associated records.
[Video](../../reports/g3_session_01/g3_demo.mp4),
[sidecar](../../reports/g3_session_01/sidecar.jsonl),
[frame metadata](../../reports/g3_session_01/frames_meta.jsonl).

### Gate Inputs

![Negative gate-input example with the view dominated by gripper and table](../../reports/gate_audit/grasp_s145_e0_vFalse.png)

Negative-verdict example: this simulated view is dominated by the gripper/table;
it does not supply a clear view of the cup. This is evidence about what the gate
was shown, not proof that a physical object was absent.
[Source image](../../reports/gate_audit/grasp_s145_e0_vFalse.png),
[gate audit record](../SYNRIA_EXPERIMENT_LEDGER.md).

![Positive gate-input example showing the red cup near the gripper](../../reports/gate_audit/grasp_s148_e13_vTrue.png)

Positive-verdict example: the red cup is visible near the simulated gripper.
The input image alone does not establish a stable grasp or completed placement.
[Source image](../../reports/gate_audit/grasp_s148_e13_vTrue.png).
Both images are first-party captures depicting vendor geometry.

### Gripper Clearance

![Existing analytical comparison of maximum and commanded gripper opening around a cup](../../reports/synria_gripper_clearance.png)

This first-party schematic compares the modeled cup clearance at maximum and
commanded jaw opening. It is geometry context, not a contact or task-success
measurement. Read it with the audit's retained amendments.
[Source image](../../reports/synria_gripper_clearance.png),
[amended grasp audit](../../reports/synria_grasp_audit.md).

### Remaining Media and Scenes

The [media assessment](MEDIA_INVENTORY.md) and
[file-by-file catalog](media_inventory.csv) cover existing tracked training and
evaluation media, gate images, scene layers and Mermaid views. Unreviewed
episodes are labelled as such. Vendor scenes and geometry are context, not
performance evidence; their dependencies are now obtained separately.
[Asset provenance](../VENDOR_ASSET_REMOVAL.md).

Raw corpora, checkpoints, per-run frame dumps, per-frame metadata and per-run
videos are not distributed and are not under LFS; the tracked records per run
are provenance, session summary and turns. See
[Data availability](../../README.md#hardware-and-environment).

## Reproduce the Presentation

```bash
python -m pip install matplotlib==3.10.9
python scripts/plot_evidence.py
python scripts/inventory_evidence_media.py
```

Run from the repository root. These scripts read existing files only: no device
probes, benchmarks, training or new measurements. PNG/SVG outputs and source
hashes are under `docs/evidence/figures/`.
[Chart script](../../scripts/plot_evidence.py),
[inventory script](../../scripts/inventory_evidence_media.py),
[missing-data record](DATA_GAPS.md).

## Provenance views

Current canonical records remain at their reviewed paths. The historical [publication amendment manifest](provenance/provenance-amendments.json) identifies its earlier source commit and preserves read-only views of that source. Those views do not replace subsequent canonical records or their append-only journal.
