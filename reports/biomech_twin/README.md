# MyoArm, a musculoskeletal arm, from MuJoCo into Omniverse

**Status (2026-11-28, rtx-5090-workstation): measured.** MyoSuite's MyoArm
plays in Omniverse (Isaac Sim 5.1, PhysX) from a motion recorded in MuJoCo.

- **Skeleton: exact.** With each multi-hinge body converted to a chain of
  revolute joints, all 52 links match MuJoCo to 0.0009 mm and 0.05 degrees
  over 601 frames.
- **Driven motion: runs, less accurately than MuJoCo.** With the same PD
  gains in both simulators, Isaac tracks the motion at 9.4 degrees RMS over
  all joints, against 3.6 for MuJoCo.
- **Muscles and joint couplings: not converted.**

Getting there took seven changes to the MJCF before import. The importer
alone drops the arm, mis-weighs the body, locks the shoulder, and turns
two-hinge bodies into spherical joints. Those joints are wrong by up to 53
degrees and make the arm diverge within 20 ms.

Isaac Sim 6.0, the version the plan named, could not run: its source build
on this workstation points at a removed package cache. This used the Isaac
Sim 5.1 release build and its MJCF importer (2.5.13).

## Model and licence

| Item | Value |
|---|---|
| Model | MyoArm (`myoarm_r`): torso scaffold with the right arm, 38 hinge joints, 63 muscles, 67 spatial tendons, 11 joint couplings, 52 bodies |
| Source | MyoHub/myo_sim, commit 5cd36ee (2026-11-10), loaded with `myo_sim.load_spec` |
| Licence | Apache-2.0, read from the repository's LICENSE before use. No model files are committed here. |
| MuJoCo | 3.17.0, 2 ms step |
| Isaac Sim | 5.1.0 release build, `isaacsim.asset.importer.mjcf` 2.5.13, PhysX, 2 ms step |

## Method

All scripts are in `isaac/biomech_twin/`, run in order by `run_all.sh`.
Large outputs (USD, recordings) stay in `/mnt/backup/biomech/run5`. The
records cited here are in `records/`, with the SHA-256 of every input and
output in `records/provenance.json`. An earlier clean run of the first
stages (run4) gave the same numbers.

1. `export_myoarm.py`: the composed model as one MJCF, reloading to the same
   model (largest difference 4.9e-7, from MuJoCo's six-digit XML writer),
   plus `myoarm_r_skeletal.xml` without muscles and tendons.
2. `record_motion.py`: 6 s of seeded, smooth muscle excitations in MuJoCo
   (seed 0; elbow flexors boosted, since otherwise the elbow never leaves its
   stop). Joint angles and body poses at 100 Hz: 601 frames, 37 of 38 joints
   moving more than 0.05 rad.
3. `import_mjcf.py`: MJCF to USD in Isaac Sim, with an inventory.
4. `audit_usd.py`: mass, inertia and drives of the USD against the MJCF.
5. `split_hinges.py`: the fix for multi-hinge bodies (below).
6. `clip_motion.py`: the recording clipped to the joint limits, for the
   kinematic comparison (below).
7. `mujoco_pd.py`, `isaac_playback.py`, `compare.py`: replay and comparison,
   every link relative to the fixed root body. Gains are a 10 Hz, critically
   damped PD tracker per joint, from each joint's inertia, identical in both
   simulators (`records/gains.json`).
8. `map_motion.py`: the diagnosis of the spherical-joint error.

## What converts

| MuJoCo | In the USD | Status |
|---|---|---|
| 52 bodies | 52 rigid links (plus 14 light links from the chain fix); masses and inertias match | converted |
| 38 hinge joints | 38 revolute joints under MuJoCo's names (chain file) | converted |
| Joint ranges, damping, armature | limits, drive damping, `physxJoint:armature` | converted |
| 63 muscles (actuators) | nothing | **not converted** |
| 67 spatial tendons | full file: 67 PhysX spatial tendons (67 roots, 420 attachments, 67 leaves); 300 attachment relationships refused because the names contain hyphens; wrapping surfaces become fixed points | **not usable**; the replay uses the skeleton |
| 11 joint couplings (shoulder rhythm) | nothing | **not converted** |
| Drives | all written with `maxForce` 0, which allows no torque | raised to 1e4 N m at run time |
| Convert time | 1.88 s full model, 2.03 s chain; stage open 0.74 s | measured |

## The seven changes the importer needed

In `export_myoarm.py` (1 to 6) and `split_hinges.py` (7), each checked
against MuJoCo after the change:

1. **`<frame>` flattened.** The arm is attached inside a frame; the importer
   skips frames and everything in them, without an error.
2. **Defaults written out.** Class defaults are not read: ellipsoids and
   cylinders become spheres, and joints without a `type` are not joints.
3. **Mesh paths.** An absolute `meshdir` is appended to the output path, and
   a second `<mesh>` on the same file collides with the first.
4. **Explicit `<inertial>`.** Bodies that take mass from geometry import
   with zero mass (`neck`, `head` with 2.1 kg, `lunate_r`, `capitate_r`).
5. **Binary `.msh` meshes removed.** The decorative scene backdrop aborts
   the import; it is not part of the arm.
6. **Shoulder limit clamped** from 3.142 to 3.1415 rad. PhysX refuses a
   spherical-joint limit beyond pi and the joint then cannot move.
7. **One revolute joint per hinge.** A body with several hinges becomes a
   chain of bodies at the same frame, one hinge each, the inserted links at
   0.1 g (1.3 g in all). MuJoCo confirms the chain reproduces every body pose
   over the whole motion exactly (0 mm). Without this, the importer makes
   one spherical joint per multi-hinge body, see below.

## Results

### Kinematic replay (joint angles written, PhysX computes link poses)

| Conversion | Max position error | Max orientation error | Record |
|---|---|---|---|
| Importer's spherical joints, recorded angles | 519 mm | 53.0 deg | `results_as_recorded_angles.json` |
| Spherical joints, angles mapped to rotation vectors | 469 mm | 51.3 deg | `results_mapped_angles.json` |
| Revolute chain, recorded angles | 10.1 mm | 1.94 deg | `results_chain_driven.json` (its kinematic part) |
| **Revolute chain, angles within limits** | **0.0009 mm** | **0.047 deg** | `results_chain_kinematic.json` |

The 10 mm left with raw angles is not conversion error. MuJoCo's joint
limits are soft and the recording goes up to 4.8 degrees past them on 23
joints; PhysX limits are hard and clamp. With the recording clipped to the
limits (`clip_motion.py`, poses recomputed by MuJoCo), every link matches.
The 0.047 degrees include a constant 0.018 degree offset on the neck.

**Why spherical joints fail.** On the shoulder (`humphant1_r`, two hinges)
Isaac's rotation equals `exp(q1 a1 + q2 a2)`, a rotation vector over the
joint axes, to 0.000 degrees; MuJoCo's is `R(a1, q1) R(a2, q2)`. Mapping the
angles fixes the three-hinge scapula (3.6 to 0.14 degrees) but not two-hinge
bodies: their sequential rotation has a component along the missing third
axis, up to 58 degrees at the shoulder (`records/mapping_residual.json`).
Moved one at a time, 34 of 38 joints already matched to 0.016 mm. The other
four lie on the two bodies with non-orthogonal axes (thumb CMC, index MCP;
up to 2.1 mm and 2.3 degrees).

### Stability

| Conversion | Gravity on, drives off |
|---|---|
| Importer's spherical joints | NaN by the second 10 ms frame (13 rad after 10 ms) |
| Revolute chain | stable over 6 s |

Record: `records/passive_stability.json`.

### Driven replay (PD on every joint, gravity on, 6 s)

RMS tracking error against the recorded angles, same gains in both:

| Joint | Range in motion (deg) | Isaac Sim (deg) | MuJoCo (deg) |
|---|---|---|---|
| shoulder_rot_r | 133 | 32.4 | 8.3 |
| pro_sup_r | 103 | 27.6 | 4.0 |
| elbow_flexion_r | 137 | 21.0 | 4.7 |
| flexion_r (wrist) | 49 | 14.1 | 2.2 |
| deviation_r (wrist) | 39 | 11.8 | 2.5 |
| All 38 joints | | 9.4 (median joint 4.3) | 3.6 (median joint 2.1) |

Full table: `records/results_chain_driven.json`. The worst joints are in the
shoulder and forearm, where MuJoCo's 11 couplings tie the shoulder girdle to
the arm and PhysX has none.

### Couplings as PhysX mimic joints (tried, not established)

All 11 couplings are linear (`q1 = c1 q2`, `records/couplings.json`), which
a PhysX mimic joint can express. `add_couplings.py` writes them as
`PhysxMimicJointAPI` in an override layer on the chain USD. With them, the
arm diverges within 20 ms, passive or driven, and with either gearing sign
(`records/mimic_coupling_attempt.json`); the same chain without them is
stable. So whether the couplings explain the driven gap is not established.
Candidates to test next: the 0.1 g chain links under constraint, and mimic
joints spanning the chain links between leader and follower.

## Not established

- Muscle-driven motion in Omniverse, and any muscle or tendon force model.
- Driven accuracy close to MuJoCo, and the joint couplings in PhysX: as
  mimic joints they make the arm diverge (see above).
- Isaac Sim 6.0's importer (it wraps NVIDIA's `mujoco-usd-converter`), or
  Newton's.
- Visual fidelity: sites, wrapping surfaces and materials were not checked.
