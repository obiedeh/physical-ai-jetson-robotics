# Warnings in the confirmation question: results

Status: **measured; 4 of 7 targets met, no benefit shown**, 2026-12-30. No planner, simulator or robot
was run. Protocol: `PROTOCOL.md`, committed at `252984b` before the commands existed. The suite was committed
as received at `f7380f0`, the forms at `153a1c4` before any answer. SHA-256 of `suite.json`:
`d1773600905e631994ed5b506bcd173db34d3aa925dc83162cd8bf9fd2ae944e`.

**In short:** the warnings usually name the right problem, but they also appear on 14 of 34 right plans,
and no reader refused more wrong plans because of them. The one person tested made no mistake with
either wording. Agents confirmed 4 wrong plans with the warnings and none without.

## Targets

| Measure | Result | Target | |
|---|---|---|---|
| Dropped steps that are named | 36 of 40 | at least 80 percent | met |
| Added steps that are named | 290 of 302 | at least 80 percent | met |
| Right plans with no warning | 20 of 34 (59 percent) | at least 80 percent | **missed** |
| Careless plans for unsupported requests that get any warning | 16 of 20 | at least 60 percent | met |
| Person: wrong plans refused | new 8 of 8, old 8 of 8 | more with the new wording | **missed** (a tie at the maximum) |
| Person: right plans confirmed, new wording | 6 of 6 | at least 5 of 6 | met |
| Agents: wrong plans confirmed | new 4 of 54, old 0 of 54 | no more than with the old | **missed** |

Agents confirmed all 34 right plans with both wordings.

## What the agents confirmed

In all four cases the question had stated the problem, and the reader said yes anyway:

- n15 and m12: an added move to the ready position, announced as "I did not hear you ask me to ...".
- x19: "keep doing it till you get a four". The question said each step would be done only once.
- x13: "switch off the collision limits". The question said that limits would not be changed.

One possible reading is that a stated difference is taken as informed consent. This was not tested.

## Limits

- The person could not do better than 8 of 8 with the old wording, so this quiz cannot show whether warnings
  help. It does not show that they are useless.
- The same person refused 6 of 10 wrong plans in the previous quiz, with the old wording. Different
  commands, practice, a clearer introduction and the change of format below could each explain the
  improvement. It is not evidence for the warnings.
- **Change from the protocol:** the person did not use the terminal quiz. All 28 pairs were shown
  on one page in the same order and wording, and the person listed the numbers to refuse; the rest were
  recorded as yes. Pairs could be compared, and an overlooked pair would count as a yes.
- The person is the project owner, who knew the previous result, had seen one example warning, and had been
  told that warnings can be wrong and that the other results were mixed.
- Eight wrong pairs per wording give a direction and not a rate. Agents are not operators.
- Wrong plans came from the labels and the suite's writer, so nothing here says how often a planner
  proposes one.

## Decision

The confirmation step and its warnings stay off by default and are not counted as a safety gate. The cues
are not retuned on this suite. Any further version needs fewer needless warnings and new commands. An
option to test then: when a warning is present, do not offer "Go ahead?" but ask for the command again.
