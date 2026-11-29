# Synria cell twin in OpenUSD: layouts, validator and Kit extension

Date: 2026-11-28. Board: rtx-5090-workstation (NVIDIA GeForce RTX 5090,
driver 580.196.07). Status: **measured, simulation only**. Nothing here was
run on the physical arm.

## What was built

- A layered cell stage, `isaac/usd/scenes/synria_cell_twin/cell.usda`. The
  root sublayers `layouts.usda`, `cameras_lights.usda`, `table_props.usda` and
  `robot.usda`. The robot and the three props (cup, die, tray) come in by
  reference, not copies. Two variant sets: `layout` on `/World/Props` (50
  seeded variants) and `lighting` on `/World/Lights` (`studio`, `dim`,
  `overhead_rect`). Every layer says `metersPerUnit = 1`, Z up.
- The arm is the first-party primitive URDF
  (`ros2_ws/src/synria_arm_description/urdf/synria_6dof_arm.urdf`) converted
  to a PhysX articulation: 9 rigid links, one collider each, posed at URDF zero
  with the fingers open. It is an approximation of the arm, not the vendor
  geometry. Built by `isaac/scripts/cell_twin_build.py`.
- A seeded layout generator, `isaac/scripts/cell_twin_layouts.py`. Layout `i`
  uses seed `2026 + i`. The cup, die and tray are placed by rejection
  sampling inside the reach band used by the training task (0.15 m to 0.35 m
  from the arm base, within 70 degrees of straight ahead) with 1 cm clearance
  between footprints. Rebuilding gives byte-identical layers.
- A validator, `exts/embodiededge.cell_twin/embodiededge/cell_twin/twin.py`,
  with six checks per layout: `required_prims`, `layout_applied`,
  `meters_per_unit`, `robot_link_colliders` (every rigid link has its own
  enabled collider, all 9 expected links present), `props_in_reach` and
  `no_interpenetration_t0` (separating-axis test on the oriented bounding box
  of every collider, at the authored pose; pairs are prop-prop, prop-robot,
  prop-table/floor and robot-table/floor).
- A Kit extension, `exts/embodiededge.cell_twin`: a panel that opens the cell,
  picks a layout and a lighting variant, runs the validator and shows pass or
  fail per check. The same validator code runs in plain Python with
  `usd-core`.

## Results

| Measure | Result | Record |
|---|---|---|
| Seeded layouts generated and validated, plain OpenUSD (usd-core 0.26.11) | **50 of 50 pass**, every check 50 of 50; deepest box overlap 0.000 mm (props resting on the table touch it); at most 9 sampling attempts per layout | [`layouts_usdcore.json`](layouts_usdcore.json) |
| Same 50 layouts validated inside Isaac Sim 6.1 (USD 0.25.11) | **50 of 50 pass** in each of two full runs | [`isaac_measure_run1.json`](isaac_measure_run1.json), [`isaac_measure_run2.json`](isaac_measure_run2.json) |
| Extension from a clean headless launch | loads and runs: found with only `--ext-folder exts` added, not enabled before, enabled in 0.017 s, panel window built, cell opened through the extension in 0.221 s, **50 of 50 layouts pass** through its validator entry point (0.365 s for all 50, lighting variant rotated) | [`extension_smoke.json`](extension_smoke.json) |
| Stage load, cold (first `open_stage` in a fresh Isaac Sim process, to the first app update after loading) | **median 0.152 s** over 3 processes (0.248, 0.152, 0.139 s); the `open_stage` call alone median 0.096 s | runs 1 to 3 |
| Stage load, warm (close and reopen in the same process, 6 per process) | **median 0.057 s** over 18 samples (0.053 to 0.119 s); `open_stage` alone median 0.042 s | runs 1 to 3 |
| PhysX check of the t = 0 state | in each layout 30 app updates ran 30 to 32 physics steps (0.50 to 0.53 s simulated); every prop moved 0.000 mm (150 readings), so no prop was pushed out of an overlap | run 1 |
| Screenshots | 52 per run: one per layout (studio lighting, front camera, 640 by 360, 16 RTX subframes) and the two other lighting variants on `layout_001`, 6 s for all 52 | [`contact_sheet.jpg`](contact_sheet.jpg); full PNGs on `/mnt/backup/omniverse_twin/renders_run1/` |
| Screenshot check | the projected cup position shows cup-blue pixels in 49 of 52 images; the 3 misses (layouts 002, 021, 030) are the cup hidden behind the forearm, checked by eye. The cup position of a different layout (control) is clear in 52 of 52, so no image is a stale frame | run 1 |

Isaac Sim 6.1.0-rc.26, Kit 110.3.0, Python 3.12.3. The venv has warp-lang
1.19.0 installed (pinned before this work), but Kit loads its own Warp 1.16.0
from `omni.warp.core`; nothing in this work uses Warp. App start, not part of
the stage load figures, was 8.4 to 8.8 s in the measurement runs and 12.1 s
in the extension run.

## A bug the twin found, and the check added for it

The first measurement run rendered every layout after the first with the
same prop positions. Cause, traced with
[`physx_writeback_probe.py`](physx_writeback_probe.py)
([record](physx_writeback_probe.json)): replicator's `orchestrator.step`
plays and stops the timeline, and on stop PhysX writes each rigid body's pose
back to the edit target, the root layer `cell.usda` in memory. That local
opinion is stronger than the layout variant, so every later variant switch
kept the old pose. Validator results from that run were computed on the
stale poses and are not used here. Two changes:

- `select_variants` now removes prop pose opinions from the root and session
  layers before it switches layout (`clear_pose_overrides`). No file of the
  cell authors a prop pose outside the variants, so those opinions are always
  transient. The probe, rerun with the fix, shows the next switch landing on
  the variant again.
- A sixth check, `layout_applied`, fails when a prop's pose does not come
  from the selected layout variant. In runs 1 and 2 a deliberately authored
  root-layer override made it fail as expected and clearing made it pass
  (`stale_override_control` in the run records). `tests/test_cell_twin.py`
  shows each of the six checks failing on a broken stage.

The same write-back would hit the panel if someone pressed Play in the GUI
and then switched layouts; the fix covers it because the panel goes through
`select_variants`.

## Failures and gaps in the runs

- Run 3 stopped with `[Fatal] [omni.rtx] Out of resource descriptors!` 57 s
  in, during the validator and PhysX section, after its stage loads and
  renders were written; the process hung and was killed. A separate GPU job
  from another project started on the same card at about that time. The cause
  was not established. Run 3 contributes its 7 stage-load samples only.
- Renders are not bit-identical between runs (0 of 52 matching sha256 between
  runs 1 and 2). Not investigated; the images agree by eye.
- In 49 of 50 layouts the left finger moved 1.16 mm in the PhysX check. It
  starts at its 0.025 m joint limit and settles under its drive. Not
  investigated; it is a robot-internal motion, not a prop overlap.
- An earlier extension run (before this report's runs) hung for more than
  2 minutes in `SimulationApp.close()` after its work was done. The scripts
  now write their record first and hard-exit if close takes more than 90 s.
  Whether the watchdog fired in the recorded runs was not logged.

## What was not measured

- The panel was built headless and driven through its Python entry point.
  Nobody clicked through it in a windowed Isaac Sim session.
- Isaac Sim 6.2. The spec named 6.2; these runs used 6.1 because the 6.2
  install was in use by another job.
- Reachability by inverse kinematics. "In reach" is the radius and angle band
  of the training task, not an IK solve on this arm model.
- Exact collision geometry. The overlap test uses oriented bounding boxes, so
  for the cup mesh and the cylinder links a pass means no overlap and a fail
  could be a near miss. Robot self-collision pairs are not checked.
- The arm pose. The twin uses URDF zero, not the training rest pose, which is
  defined on the vendor model whose joint zero differs from this URDF.
- Anything on the physical cell: real table size, prop positions and camera
  poses were not measured against the bench.
- Synthetic data generation from these layouts.

## Reproduce

From the repository root (`~/github/physical-ai-jetson-robotics` or a
worktree):

```bash
# static layers and the 50 layouts, any Python with usd-core and numpy
uv run --no-project --with usd-core --with numpy python isaac/scripts/cell_twin_build.py
uv run --no-project --with usd-core --with numpy python isaac/scripts/cell_twin_layouts.py \
    --count 50 --seed 2026 --out reports/omniverse_twin/layouts_usdcore.json

# extension from a clean launch, then the in-app measurement (Isaac Sim 6.1)
OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.1/venv/bin/python \
    isaac/scripts/cell_twin_ext_smoke.py --out reports/omniverse_twin/extension_smoke.json
OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.1/venv/bin/python \
    isaac/scripts/cell_twin_measure.py --repeats 7 \
    --out reports/omniverse_twin/isaac_measure_run1.json \
    --render-dir /mnt/backup/omniverse_twin/renders_run1
```

To use the panel in a windowed Isaac Sim, add `--ext-folder <repo>/exts`,
enable `embodiededge.cell_twin` in the extension manager, then press "Open
cell" and "Run validator".

Logs and full-size renders stay on `/mnt/backup/omniverse_twin/`.
