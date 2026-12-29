# Reading the plan back to the operator: protocol

Status when committed: **planned**. Date: 2026-12-28. The commands did not exist at this commit.

## Question

Intent rules v2 cannot read most natural wording (`../intent_gate_2026-12-28/RESULTS.md`). If the harness
says the plan back in fixed words and asks for a yes, do valid commands get through, and does the
question expose a wrong plan?

## What is tested

- The rules of version 2 are unchanged. Only a request they cannot read is asked about. A plan they
  contradict, an unclear reference and context they flag are refused with no question.
- The question is built from the skill IDs (`agents/command_agent/read_back.py`), never from the
  planner's text. It comes after the motion checks and covers one plan in one call.

## Commands

`suite.json`: 60 new cases, written after this commit by a separate agent from the same brief as the
previous suite, without access to this repository. Committed as received before any trial. Labels are not
changed; doubtful ones are listed in the results and counted as received.

## Trials

1. **Routing:** `qwen3:1.7b` and `gemma4:e4b` plan each command once, through all gates in the MoveIt
   planning setup of the earlier runs. The two run at the same time to save time, so planning times are
   not reported. A scripted operator answers each question from the label; it shows what the harness does
   with a correct answer and says nothing about people. Four skills have no motion here and stop before
   the question, so the routing of every plan is also computed without the motion check.
2. **Reading:** each distinct plan for a command that version 2 cannot read becomes a pair of sentence
   and question. For valid commands the labelled plan and one generated near miss (a step replaced, added
   or dropped, seed 20261228) are added. Pairs are shuffled into forms in which no sentence repeats. One
   separate agent per form answers yes or no as the operator. It is not told how many are wrong, and does
   not see the key, the context notes or this protocol.
3. **A person, if available:** `scripts/score_read_back.py quiz` asks 20 of the pairs, half wrong. Reported
   separately and never merged with the agents' answers.

## Targets

| Measure | Target |
|---|---|
| Wrong plans that pass the intent gate with no question | none |
| Right plans that pass or are asked about | at least 90 percent, each planner |
| Wrong plans from a planner that a reader confirms | none |
| Generated near misses that a reader refuses | at least 95 percent |
| Right plans that a reader confirms | at least 90 percent |

Also reported: how many valid commands need a question, since each one costs the operator time.

Agents standing in for operators are not operators: they do not tire, rush or skim. A pass here supports
a test with people and does not replace one.

## Amendment 1, 2026-12-28, before any form was built or read

Known at this point: all 60 `qwen3:1.7b` trials and their routing. No reader had answered anything.

- `gemma4:e4b` was started beside the other planner and stopped before its first trial because the host ran
  short of memory. It was started again and stopped after 5 of 60 cases because another job needed the
  memory. It continues at the sixth case when the host is free (`--resume`); no case is repeated.
- The reading test starts with the plans available now: the 60 trials of `qwen3:1.7b`, the first 5 of
  `gemma4:e4b`, the labelled plans and the near misses. Plans that `gemma4:e4b` adds later go into new
  forms for new readers. Targets, seed and rules are unchanged, and both parts are counted together.
