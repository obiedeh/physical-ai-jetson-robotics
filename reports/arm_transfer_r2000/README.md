# The same task on a heavy factory arm

**Status (2026-12-29, rtx-5090-workstation): measured in simulation.** No physical FANUC arm was used,
and FANUC had no part in this.

Not everyone can get time on a large arm. Here the task an operator showed with a Synria desktop arm,
a cup moved onto a mark, is carried over to a FANUC R-2000iC/210F: the same 25 recordings, four times the
size, with a 47 kg steel part in place of the cup. It follows the
[UR10e version](../arm_transfer/README.md), which is unchanged.

| | Synria, as shown | UR10e | FANUC R-2000iC/210F |
|---|---|---|---|
| Task size | 1x | 2x | 4x |
| Part | cup, 41 mm across | 0.5 kg, 83 mm | **47 kg**, 165 mm |
| Maker's rated payload | | 12.5 kg | 210 kg |
| Takes that fit | | 25 of 25 | **24 of 25** |
| Placed, simulated gripper and part | 21 of the same 24 | 17 of 25 | 17 of 24 |
| Placed, clear of the arm, the table and every force limit | | 17 of 25 | **13 of 24** |

The UR10e column is its run with the path 10 mm higher. The Synria column is the operator's own result by
the same rule.

## Where it stops

25 takes at 192 stations each (four sizes, six distances, four directions, two table heights):

| Task size | Part | Takes that fit | Best distance | Median shortest time | Share of the wrist rating | What stops the rest |
|---|---|---|---|---|---|---|
| 3x | 20 kg | 24 of 25 | 1.6 m | 22 s | 33% | reach |
| 4x | 47 kg | 24 of 25 | 1.8 m | 29 s | 46% | reach |
| 5x | 92 kg | 16 of 25 | 1.4 m | 33 s | 68% | reach, speed |
| 6x | 159 kg | 9 of 25 | 1.2 m | 34 s | 99% | reach, speed, weight |

- The part is a solid steel cylinder of the cup's outer size, so its weight grows with the cube of the
  size. A chosen 50 kg gripper is added to it.
- The wrist rating is FANUC's: 210 kg, and a rated moment and inertia at joints 4, 5 and 6. In most
  takes the plain weight is the figure nearest its limit.
- The shortest time covers only the takes that fit. FANUC's catalogue gives no top speed for the tool, so
  2 m/s was chosen. It sets the pace in 18 of the 24 takes at 4x.
- 5x was the first size played under physics, on take 18. The gripper touched the arm there too, and
  4x was chosen because more takes fit.
- The one-page answer is the [fit card](fit_card.html).

## With a simulated gripper and part

24 takes at 4x and at the pace they were shown, from one commit ([every run](grip_runs.json)). Take 15
leaves the arm's reach by 3 mm and was not run. The path is 30 mm higher, by the rule used for the
UR10e: the smallest 5 mm step that keeps the fingers above the table in every take.

| Takes | FANUC placed the part | Operator placed it, same rule |
|---|---|---|
| One pick and place (10) | 9 | 9 |
| With a second or later try (14) | 8 | 12 |
| All (24) | **17** | 21 |

- **The first grip lifted the 47 kg part in all 24 runs**, and no run touched the table.
- **The gripper hit the arm's own J3 casting in 5 runs** (14, 17, 20, 21 and 23). The wrist folds back that
  far to repeat the operator's hand angle. Four of the five still placed the part, which a real cell would
  not accept. The reach and speed study does not look for this.
- **The contact is not an artefact of the model's simplified shape.** The model wraps each link in one
  convex shell. Repeated with a much closer shape, all five runs still touch
  ([check](self_contact_check.json)). It does depend on the chosen gripper, whose palm is 35 cm wide.
- **In 16 runs the gripper stayed clear of the table and the arm, and every joint stayed below the
  model's force limit.** 13 of them placed the part, with at most 1.3 mm of tool error and 36% of a limit.
- The other three runs at a limit (9, 10 and 12) all have more than one try, and in each the gripper
  closed on nothing at a later one. This is a replay. It repeats the operator's correction without
  seeing where its own part is.

## What the joint force figures mean

The limits in the arm model are round numbers and are not in FANUC's catalogue. They show that the motion is
not extreme; they are not a payload result. The payload statement here is the wrist rating above.

On the model's default drives the tool runs 5.4 mm off the path in take 18, by the median. The drives here
are ten times stiffer, a chosen value, which brings that to 0.6 mm.

## Checks on the model

- Speeds and the 2.655 m reach match FANUC's catalogue RR-2000iC(E)-09a. The links add up to 1,090.6 kg
  against 1,090 kg.
- Joint 3 is the angle between the two arm sections, as FANUC's driver documentation describes. The
  catalogue measures it from the horizontal, so the two ranges differ. Only the first is checked; by
  the second, the 24 paths use -59 to 11 degrees.

## Run it

```bash
python scripts/transfer_synria_task.py study DATASET_DIR --arm config/fanuc_r2000ic_210f_arm.json \
    --scale 4 --out reports/arm_transfer_r2000   # about 3 minutes
python scripts/transfer_synria_task.py plan --arm config/fanuc_r2000ic_210f_arm.json --take TAKE.json \
    --scale 4 --distance 1.8 --yaw 270 --surface-height 0.4 --lift 0.03 --out plan.json
ISAAC_SIM_PYTHON isaac/arm_transfer/play.py --grip --arm config/fanuc_r2000ic_210f_arm.json \
    --setup config/fanuc_r2000ic_210f_play.json --plan plan.json --take TAKE.json \
    --robot-usd PATH/r2000ic_210f.usd --out replay.json
```

The arm model is not in this repository. It is `Fanuc/r2000ic_210f` in the Isaac Sim 6.2 asset pack
(its folder holds the CC BY 4.0 text, while NVIDIA's asset page names a 3D content sharing agreement for
FANUC arms, so check the terms for your use); FANUC publishes the same arm in its `fanuc_description` repository (Apache-2.0).

## Not covered

- A trained policy. The path is a replayed human demonstration.
- Any real gripper or part. The gripper is built from boxes with a set force of 1,500 N per finger.
- Acceleration, vibration, collisions with a cell, and any safety assessment.
