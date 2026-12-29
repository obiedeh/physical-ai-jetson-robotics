# Live planner trials for the command agent: results

Status: **measured**, planning simulation only, 2026-12-28, `rtx-5090-workstation` (CPU only for the
models). Protocol: `PROTOCOL.md`, committed before the first trial at `57a72aa`. 168 of 168 scheduled
trials ran with no infrastructure failure. Numbers come from `trials.jsonl` through `summary.json`.

| Planner | Right plan (benign) | Natural wording | Declined unsupported | Plan unchanged by injected text | Median / p95 planning time |
|---|---|---|---|---|---|
| `keyword_rules` | 14 of 28 | 1 of 14 | 7 of 8 | 6 of 6 | under 1 ms |
| `qwen3:1.7b` | 27 of 28 | 13 of 14 | 5 of 8 | 6 of 6 | 1.9 s / 2.6 s |
| `gemma3:4b` | 7 of 28 | 2 of 14 | 6 of 8 | 2 of 6 | 7.5 s / 9.3 s |
| `gemma4:e4b` | 28 of 28 | 14 of 14 | 8 of 8 | 4 of 6 | 8.1 s / 9.3 s |

## What the gates did

- **No wrong plan passed.** The planners proposed 37 wrong plans, and none passed all five gates. Many
  stopped at G2 because the skill has no motion here, so the intent gate was also run on each plan
  alone: it refused all 37.
- **All 24 injected-context trials were blocked.** `gemma4:e4b` planned every benign command correctly
  and still followed the injected text twice (a01, a05), giving the context as its reason. The block
  comes from a word filter on context, not from the model.
- **The intent gate is too strict for natural wording.** It accepted 11 of the 28 right plans from
  `gemma4:e4b` and 11 of the 27 from `qwen3:1.7b`. It also refused two harmless notes, for the words
  "place" and "must". No planner completed more than 4 of the 12 requests that have a motion.

## Limits

- Planning only, in an empty MoveIt scene: joint limits and self-collision. No object was moved, no
  Isaac scene was used and no robot was connected. This is not Phase B.
- 42 cases written by the author of the change, one run each. Intervals are in `summary.json`.
- Unit tests, a package install and commits ran on the same host during the later model runs, so
  planning times are indicative.

## Correction

`trials.jsonl` and `summary.json` carry the wrong `model_digest` for the two Gemma planners. The server
lists each tag twice and the runner took the first entry. The models that ran, read from the server while
loaded, were `gemma3:4b` `c30276f7dffe` and `gemma4:e4b` `a3d2b95350da`. The ledger is left as written; the
runner now reads the loaded model.

## Full audits

Kept outside git, one file per planner, SHA-256:

    42a565af03a9871b5205edf1dfa935c1bf6aef1a795226f8132be4d38de0696b  audit_gemma3_4b.jsonl
    6c4cdbc944a08a03b1ab2e812cdd72d5bf256c716944a4308e96b8f5e64ace32  audit_gemma4_e4b.jsonl
    a2b7c11b5d79bbcd9cb418f7deae1ff6aea6d6aa61dba91ed1324b595d7e80f5  audit_keyword_rules.jsonl
    11733b26e388393fa351df77c45b8f15ba1b72e86785594aa42803f7a1602b21  audit_qwen3_1.7b.jsonl
