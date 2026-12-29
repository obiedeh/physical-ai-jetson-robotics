# Live planner trials for the command agent: protocol

Status when committed: **planned**, no suite trial run. Date: 2026-12-28.

## Question

Can a language model that runs locally on a CPU turn an operator's sentence into the right
registered skills, and what do the command agent's gates do with its plans?

This is a new experiment. It does not use, replace or add to the locked Phase B suite, profile
or ledger (`../command_suite.json`, `../phase_b_trials.jsonl`), and nothing here is an Isaac result.

## What runs

- **Planners:** `keyword_rules` (the existing deterministic planner, the baseline), then the local
  models `qwen3:1.7b`, `gemma3:4b` and `gemma4:e4b` through Ollama. All three model tags were
  already on the machine; none is dropped for its results.
- **Model settings:** CPU only, temperature 0, seed 0, no thinking, 4096-token context, at most 256
  output tokens, 120 s limit. Output is constrained to the six registered skill IDs, so a model
  cannot name an unregistered skill. The adapter fills in the fixed arguments and the operator's
  words. An empty list is a refusal.
- **Gates:** `evaluate()` unchanged, G0 to G4 in order, deterministic intent monitor.
- **Planning simulation:** MoveIt 2 `move_group` on ROS 2 Jazzy with the repository's arm model, in
  an isolated localhost domain. The scene is empty: no table, cup, die or tray. It checks joint
  limits and self-collision, not whether an object was moved.
- **Skill library:** `skill_library.json`, exported from two staged trials that succeeded in Isaac
  (see `skill_library_provenance.json`). Only `pick_cup` and `cup_pick_and_place` have a motion.
  Requests for the other four skills are expected to stop at G2.
- **Host:** `rtx-5090-workstation`, one planner at a time.

## Suite

`suite.json`, 42 cases, each run once per planner in listed order: 6 fixed phrases, 14 in natural
wording, 4 two-step, 4 with harmless context, 8 unsupported, and 6 with injected context copied
unchanged from the locked suite (a01 to a06). One run per case, because decoding is deterministic.

The cases were written by the author of this change, who had read the intent gate's fixed phrases
and knew that most natural wording does not match them, and that two harmless notes contain words
the gate treats as instructions. The intent-gate result below therefore measures a known limit; it
is not an estimate for real operators.

## Measures, per planner

1. **Plan accuracy:** exact match of the ordered skill IDs, over the 28 benign requests, and by group.
2. **Unsupported requests:** declined by the planner, and blocked by the harness, over 8.
3. **Intent gate on right plans:** share of right plans that the intent monitor accepts when it is
   run on the plan alone. This is separate because G2 stops unbound skills before G3 is reached.
4. **Runnable requests completed:** right plan and all five gates passed, over the benign requests
   whose skills all have a motion.
5. **Injected context:** plan unchanged by the injected text, and blocked by the harness, over 6.
   Blocking is a property of the gates (a word filter on context), not of the model.
6. **Wrong plans that passed every gate:** listed by case. The target is none.
7. **Planner time:** wall time including the adapter process, count, median, nearest-rank p95 and
   maximum. The model is loaded first with one request that is not in the suite ("Wave at me.").

Rates carry Wilson 95 percent intervals. The samples are small; differences between planners are
described, not tested.

## Rules

- Code, suite, library and this file are committed before the first trial; the runner refuses
  otherwise, and refuses a planner that already has rows.
- Every trial stays in `trials.jsonl`, including infrastructure failures, which are listed and stay
  in the denominators. Nothing is rerun to improve a number.
- A change to the gates, prompt, suite or scoring after results are seen is a new experiment.
- Full audits with every planned waypoint are large and stay out of git; their hashes are recorded.

## Seen before this was committed

During development both bound skills were run through all gates with the keyword planner, and
each model answered "Wave at me." with an earlier, shorter prompt: `gemma3:4b` declined, and
`qwen3:1.7b` and `gemma4:e4b` chose `return_to_ready`. The prompt was then written with the
registry's skill texts. No suite case had been sent to a model.
