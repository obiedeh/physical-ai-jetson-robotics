# A trained policy's motion on larger arms

**Status (2026-12-30, rtx-5090-workstation): measured in simulation.** No physical UR10e or FANUC arm was
used, and neither maker had a part in this.

The [UR10e](../arm_transfer/README.md) and [FANUC](../arm_transfer_r2000/README.md) reports carry over motion an
operator showed by hand. Here the motion comes from a policy trained on the simulated Synria arm. The policy
does not run on the larger arms: its recorded attempts are replayed there, scaled.

**This is a pick-up task, not the pick and place of the other two reports.** Do not compare the counts.

| 100 attempts, one cup position each | Synria, the policy itself | UR10e, 2x, 0.5 kg | FANUC R-2000iC/210F, 4x, 47 kg |
|---|---|---|---|
| Arm can follow the motion | | 100 | 98 |
| Lifted and held | **77** | 82 | 80 |
| Of the 77 the policy lifted | 77 | **75** | **73** |
| Of the 23 the policy missed | 0 | 7 | 7 |
| Lifted with no contact with arm or table and no joint at its force limit | | 81 | 73 |

Lifted and held is the policy's own rule, scaled: 3 cm times the size above the table for 1 s without a break.

## What it shows

- **The motion carries over.** Of the 77 attempts the policy lifted, the UR10e lifted 75 and the FANUC 73.
- **The misses carry over too.** 16 of the 23 attempts the policy missed also failed on both arms. A larger arm
  does not repair a policy.
- **The 7 extra lifts belong to the gripper, not the policy.** They are the same 7 on both arms (8, 9, 10, 27, 39,
  74 and 75). On the Synria the cup rose at most 21 mm. The larger arms use a simple box gripper and a solid part,
  which hold a grip the Synria's fingers lost or never had.
- **In two attempts the part rose but never reached the needed height, on both arms** (25 and 68). The FANUC cannot follow two more (22 and 53): it leaves
  the path by 2 to 3 mm at the edge of its reach.
- **The gripper hit the FANUC's own arm in 7 runs**, as it did in 5 of the 24 hand-shown takes. No run touched
  the table.
- 9 attempts on each arm ask for more than 80% of a speed limit. They were still played at the recorded pace.

## How it was done

- Policy `mimiccup01n1_merged`, step 20000, trained on 45 operator takes and 167 generated from them in the scene.
  All 100 attempts of its scored campaigns of 2026-12-29 are used (placement seeds 2026 and 2127).
- `scripts/transfer_synria_task.py policy-takes` resamples the measured arm angles from about 5 Hz to 15 Hz on
  their own time stamps. The gripper follows the policy's command. The last pose is held 1.5 s so a hold can be judged.
- The gripper command starts part closed while the fingers open from the start pose. It counts as open until the
  policy first asks for open.
- One task centre serves all 100 attempts, so the cup is in a different place each time, as the policy faced it.
- The stations are the published ones. The path is 10 mm higher on the UR10e and 25 mm higher on the FANUC, by the
  published rule: the smallest 5 mm step that keeps the fingers above the table.
- These rules were written down before any fit or physics run.

Every attempt: [UR10e](runs_ur10e.json), [FANUC](runs_r2000.json). The policy's trial reports are not in this
repository yet; both files name them by SHA-256.

## Not shown

- The policy choosing its motion on a larger arm. It saw only the Synria scene and never the larger part.
- A correction when something goes wrong: the replay does not see the part.
- A real gripper, a real part, or a physical arm of any size.
