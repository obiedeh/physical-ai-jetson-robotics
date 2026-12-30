# From the Synria arm to a larger arm

**Status (2026-12-28, rtx-5090-workstation): measured in simulation.** No physical UR10e was used.

A plant wants to know whether a robot could do a job before paying for one. Here an operator
shows the task by hand on a small arm. The gripper's path is then carried over to a larger arm,
which answers four questions: can it follow, where should it stand, how fast could it go, and
where does it stop working. The example arm is a Universal Robots UR10e.

The answer for the recorded cup task is the [fit card](fit_card.html). [Videos of the simulated arm](../../VIDEOS.md) show three of the takes.

## Results

25 takes of one cup pick and place session, 112 stations each (four sizes, seven distances,
four directions):

| Task size | Best distance | Task turned by | Takes that fit | Median shortest time | What stops the rest |
|---|---|---|---|---|---|
| 1x | 0.5 m | 0 deg | 25 of 25 | 19 s | |
| 2x | 0.9 m | 180 deg | 25 of 25 | 27 s | |
| 3x | 0.6 m | 270 deg | 18 of 25 | 38 s | speed, reach |
| 4x | 0.9 m | 180 deg | 6 of 25 | 40 s | reach, speed, work surface |

The median hand-shown time was 54 s over all 25 takes. The shortest time covers only the takes
that fit. At 2x, the hand's own top speed sets the pace in 24 of 25 takes, not a joint.

Two of those takes were then played on the simulated UR10e at 2x, driven by the motors in its
model with gravity on:

| Take | Pace | Time | Largest tool error | Highest joint speed | Highest joint torque | Contacts |
|---|---|---|---|---|---|---|
| 12, the middle one | as shown | 62.4 s | 0.56 mm | 33% of limit | 28% of limit | 0 |
| 12, the middle one | 1.86 times faster | 33.5 s | 0.73 mm | 61% | 37% | 0 |
| 20, the hardest | as shown | 59.3 s | 0.64 mm | 59% | 31% | 0 |

Contacts are the arm's links against each other and against the work surface. A control run with
the surface raised 0.35 m into the path did record contacts, so the count of zero is not a
detector that never fires.

## With a simulated gripper and part

The runs above only carry the part's recorded position along. Here a plain two-finger gripper
closes when the operator closed, and the part is a solid body held by friction alone. All 25
takes were played at 2x and at the pace they were shown, from one commit
([every run](grip_runs.json)).

| Takes | UR10e placed the part | Operator placed it, same rule | Arm reached a torque limit |
|---|---|---|---|
| One pick and place (11) | 10 | 10 | 7 |
| With a second or later try (14) | 8 | 12 | 12 |
| All (25) | **18** | 22 | **19** |

- **The first grip lifted the part in all 25 runs.** Three of the seven misses are takes where the
  operator's own cup did not end on the mark.
- **The table contact is the main finding.** In 20 of 25 runs a finger touches the table, and 19 of
  those reach a joint torque limit; no other run does. In all 20 the operator's own fingertips
  were 1.5 to 3.5 mm below the table's height in the recording, by the arm's joint angles. The
  larger arm repeats that contact with far more force. Six runs placed the part without reaching
  a limit. The next section carries the path higher.
- **Contact costs accuracy.** The five runs with no table contact stay within 1 mm of the path. The
  others leave it by 0.9 to 25 mm, and by 102 mm in take 9.
- **The other four misses all have more than one try.** The arm repeats the operator's correction,
  but by then the part is not where the operator's was. This is a replay; it does not see the part.
- In takes 1, 13, 19 and 24 the scene was reset after recording began. The part starts from where
  it stood after the reset.
- Placed means picked up at least once, let go, upright within 10 degrees and within 60 mm of the
  mark (the cup mark's 30 mm tolerance, scaled).
- The gripper is built from boxes and is not any maker's: 140 mm opening, 125 N per finger. The
  part is a 0.5 kg cylinder of the cup's scaled size, 83 mm across and 140 mm tall, friction 0.6.
  All of these are chosen, not measured, and none was varied.
- `replay_grip_take18.json` is the middle one-try take by speed, a rule set before the runs. It
  places the part, touches the table and reaches a torque limit.

## The same runs carried 10 mm higher

The whole path is raised by one amount for every take (`plan --lift 0.01`). The amount follows a
rule set before the runs: the smallest 5 mm step that keeps the gripper's fingers above the table in
every planned take. Everything else is the same ([every run](grip_runs_lift10.json)).

| All 25 takes | As shown | 10 mm higher |
|---|---|---|
| A finger touches the table | 20 | **0** |
| Arm reaches a torque limit | 19 | **5** |
| Placed the part | 18 | 17 |
| Placed the part below every torque limit | 6 | **17** |

- **One placement was lost.** In take 16 the operator held the part near its top and never touched the
  table. Held 10 mm higher still, the part turned over in the fingers in mid-air. Lifting only the
  takes that need it was not tried.
- **The five runs still at a limit all have more than one try**, and none of them placed the part.
  The arm meets a part that is not where the operator's was. In take 24 its own links also touch.
- The lift is for this gripper, size and table. It is not a general allowance.

## Why the path and not the joint angles

Both arms have six joints, but the links differ, so the same angles put the gripper somewhere
else. The path of the gripper is what the operator showed, so that is what is kept.

## How it is judged

- The path is smoothed over nine samples, scaled about the middle of the task, and set down in
  front of the arm level with its base. Orientation is kept.
- A take fits when the arm stays within 2 mm and 1 degree of the path, uses at most 80% of every
  speed limit at the recorded pace, and keeps its links 3 cm above the surface (7 cm link radius,
  chosen).
- Limits are the maker's: 120 and 180 degrees per second at the joints, and about 1 m/s for the
  tool. The elbow range is held to 160 degrees.
- The shortest time is the same motion played faster until one speed reaches 80%. A programmer
  would also cut the operator's pauses, so a real cycle could be shorter.
- Up to 40 random starts find the ways the arm can reach the first pose. A station that fails
  here is a strong sign, not a proof, that it cannot work.

## Run it

```bash
python scripts/transfer_synria_task.py study DATASET_DIR --out reports/arm_transfer   # 2 to 3 minutes
python scripts/transfer_synria_task.py plan --take reports/arm_transfer/take_typical.json \
    --scale 2 --distance 0.9 --yaw 180 --out plan.json
ISAAC_SIM_PYTHON isaac/arm_transfer/play.py --plan plan.json \
    --take reports/arm_transfer/take_typical.json --robot-usd PATH/ur10e.usd --out replay.json
```

The robot model is not in this repository; get it from the maker or the Isaac Sim asset pack.
For the gripper runs, write the takes with `takes`, plan each, add `--grip` to `play.py`, and total
them with `tally`. Another six-joint arm needs its own file like `config/ur10e_arm.json`.

## Files

- `study.json`, `study_rows.csv`: totals, and all 2,800 rows behind them.
- `take_typical.json`, `take_hardest.json`: the two takes, ranked by speed used at the 2x station.
- `replay_typical_*.json`, `replay_hardest_*.json`, `replay_grip_take18.json`: physics runs, one
  row in four; each names the full recording's hash.
- `grip_runs.json`, `grip_runs_lift10.json`: totals and every run with the gripper, as shown and
  carried 10 mm higher.

## Not covered

- Any real gripper or part. The grip runs use one chosen gripper, weight and friction.
- Collisions with a machine, guards or people, and any safety assessment.
- Joint acceleration limits, which the maker does not publish.
- The takes come from a real leader arm driving a simulated Synria, not the physical follower.
