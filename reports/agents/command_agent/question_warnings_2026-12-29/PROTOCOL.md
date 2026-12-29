# Warnings in the confirmation question: protocol

Status when committed: **planned**. Date: 2026-12-29. The commands did not exist at this commit.

## Question

In the previous test one person confirmed 4 of 10 wrong plans and agents confirmed 2 plans with a step the
operator had not asked for (`../read_back_2026-12-28/RESULTS.md`). If the question names what the plan
leaves out, adds or cannot do, are wrong plans refused more often, and at what cost to right ones?

## What is tested

- `agents/command_agent/request_cues.py` reads the operator's sentence with loose cues per skill and
  selects fixed warnings, shown before the unchanged read-back. It never sees the context or the planner's
  text, never lets a plan pass and never says that a plan is complete.
- **Old wording:** the read-back alone. **New wording:** warnings, when there are any, then the read-back.
- The cues were tuned on the 162 commands already in this repository. On those that the intent rules cannot
  read, every dropped or added step was named and 1 of 74 right plans got a needless warning. That is a
  development check, not a result. An earlier vocabulary fell from 42 of 42 to 7 of 40 on unseen wording.

## Commands

`suite.json`: 60 new cases (20 one-skill, 20 multi-step, 20 unsupported), written after this commit by a
separate agent without access to this repository, committed as received. For each unsupported request the
writer also gives the plan a careless robot would propose. Labels are not changed; doubtful ones are listed
and counted as received. Only cases the intent rules cannot read are used, since only those are asked.

No planner is run: the wording does not change which plans are asked about, and wrong plans come from the
labels (one step dropped, added or replaced) and the writer's careless plans. Results therefore say nothing
about how often a model proposes such a plan.

## Measurements

1. **Warnings, by computer:** every single-step edit of every labelled plan, the right plans, and the
   careless plans.
2. **A person:** `scripts/score_warnings.py quiz`, 28 pairs drawn by seed 20261229 with no sentence
   repeated: 14 in each wording, of which 6 right and 8 wrong (3 dropped, 1 added, 1 replaced, 3
   unsupported). The draw does not look at whether a warning appears. The person is told the task and one
   example, not how many are wrong. More people use the same quiz under another reader name and are
   reported separately.
3. **Agents:** two sets of pairs, each read in the old wording by one agent and in the new wording by
   another. Agents did better than the person last time, so they can show a new problem but not that an
   omission is easier for people to see.

## Targets

| Measure | Target |
|---|---|
| Dropped steps that are named | at least 80 percent |
| Added steps that are named | at least 80 percent |
| Right plans with no warning | at least 80 percent |
| Careless plans for unsupported requests that get any warning | at least 60 percent |
| Person: wrong plans refused | more with the new wording than with the old |
| Person: right plans confirmed with the new wording | at least 5 of 6 |
| Agents: wrong plans confirmed with the new wording | no more than with the old |

Eight wrong pairs per wording give a direction and not a rate. The first person is the project owner, who
knows the previous result; the old wording in the same quiz is there because of that.
