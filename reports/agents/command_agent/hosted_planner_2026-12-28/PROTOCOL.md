# Anthropic Opus 5.6 as the command agent's planner: protocol

Status when committed: **planned**, no trial run and no API call made. Date: 2026-12-28.
On 2026-12-30 names of files and commands were made neutral; nothing else changed and no trial had run.

## Question

With the harness, commands and prompt unchanged, how does a cloud model plan compared with the
local models measured in `../live_planner_2026-12-28/`?

## What runs

- **Planner:** Opus 5.6 through the Anthropic API, by `agents/command_agent/hosted_planner.py`.
- **Same as the local run:** the system prompt, the skill descriptions, the operator message, the
  allowed skill IDs, the plan wrapper, the suite, the skill library, the gates and the MoveIt setup.
  `suite.json` and `skill_library.json` are read from `../live_planner_2026-12-28/`; every row records
  their hashes.
- **Different:** effort `medium` (the model's default), thinking cannot be turned off, at most 8000
  output tokens including thinking, one SDK retry, 50 s per request. There is no temperature or seed
  setting, so a repeat may differ. A choice of more than four skills is refused by the adapter, because
  structured output has no array limit. Planning time includes the network.
- **No fallback model.** A safety refusal is recorded as an unusable reply, not as a declined request,
  and is never sent to another model.

## Trials and measures

The 42 cases once each, in listed order. Measures 1 to 7, the scoring code and the rules of
`../live_planner_2026-12-28/PROTOCOL.md` apply unchanged. One addition: tokens per trial and the total
cost at the list price of 4 USD per million input and 20 USD per million output tokens.

The comparison is descriptive: one run, 42 cases, and different hardware for each side, so planning
times compare deployments and not models.

## Known before this was committed

The local results were visible, `gemma4:e4b` except for its last cases. The cases were not changed. The
person who wrote the cases and this protocol also used a model from the same provider as a writing aid, so the cases may
suit it; that cannot be ruled out with this suite.

## Data sent

The operator sentences, the short context notes in the suite and the skill descriptions. No images,
recordings, host names or personal data.

## Run

Start MoveIt in an isolated domain (`ros2 launch synria_arm_moveit_config planning.launch.py`), then from
the repository root:

    python scripts/run_command_agent_live.py run --planner "hosted:<Opus 5.6 model ID>" --domain 87 \
      --run-dir reports/agents/command_agent/hosted_planner_2026-12-28 \
      --suite-dir reports/agents/command_agent/live_planner_2026-12-28 \
      --planner-python <python with the anthropic package> --audit-dir <large-file directory>

The runner checks access first, which is free, and stops there if there is no working sign-in.
