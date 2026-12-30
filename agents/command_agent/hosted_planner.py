"""Hosted-model planner command for ``ExternalPlanner``, with the local planner's contract.

The prompt, the skill descriptions, the allowed choices and the plan wrapper are the
ones in ``local_planner``, so a comparison between a local and a hosted model changes the
model and not the task. Structured output replaces a forced tool call, which current
Anthropic models reject. No fallback model is configured: a trial must be answered by the
model it names, so a safety refusal is reported and never rerouted.

    python -m agents.command_agent.hosted_planner --model <model ID>

Credentials come from the environment or a Console sign-in; none is read or stored
here. ``--check`` confirms the model is reachable without generating anything. Token
counts are appended to the file named by ``COMMAND_AGENT_USAGE_LOG`` when it is set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from agents.command_agent.local_planner import (
    DECLINED,
    MAX_SKILLS,
    UNUSABLE,
    chat_request,
    to_plan,
)
from agents.command_agent.schema import parse_json

EFFORT = "medium"
MAX_TOKENS = 8000
REQUEST_TIMEOUT_S = 50.0
USAGE_LOG = "COMMAND_AGENT_USAGE_LOG"


def message_request(payload: dict[str, Any], model: str) -> dict[str, Any]:
    """The local planner's request in Messages API form; sampling settings do not exist here."""
    shared = chat_request(payload, model)
    system, user = (message["content"] for message in shared["messages"])
    schema = json.loads(json.dumps(shared["format"]))
    # Structured outputs take no array length limit; to_choice checks it instead.
    del schema["properties"]["skill_ids"]["maxItems"]
    schema["additionalProperties"] = False
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "output_config": {
            "effort": EFFORT,
            "format": {"type": "json_schema", "schema": schema},
        },
    }


def to_choice(response: Any) -> dict[str, Any]:
    """The reply in the local planner's shape; any stop but a finished answer is unusable."""
    if response.stop_reason != "end_turn":
        details = getattr(response, "stop_details", None)
        category = f" ({details.category})" if details is not None else ""
        raise ValueError(f"model stopped with {response.stop_reason}{category}")
    texts = [block.text for block in response.content if block.type == "text"]
    if not texts:
        raise ValueError("model reply has no text")
    choice = parse_json(texts[-1])
    if len(choice["skill_ids"]) > MAX_SKILLS:
        raise ValueError("model chose too many skills")
    return {"done_reason": "stop", "message": {"content": texts[-1]}}


def log_usage(response: Any) -> None:
    """Append the billed token counts and the model that answered."""
    target = os.environ.get(USAGE_LOG)
    if not target:
        return
    row = {
        "model": response.model, "stop_reason": response.stop_reason, "effort": EFFORT,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }
    with Path(target).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def main(argv: list[str] | None = None, client: Any = None) -> int:
    """Plan once; API errors propagate and count as infrastructure failures."""
    parser = argparse.ArgumentParser(description="Hosted-model planner command")
    parser.add_argument("--model", required=True)
    parser.add_argument("--check", action="store_true", help="confirm access, generate nothing")
    args = parser.parse_args(argv)
    if client is None:
        from anthropic import Anthropic

        client = Anthropic(timeout=REQUEST_TIMEOUT_S, max_retries=1)
    if args.check:
        print(client.models.retrieve(args.model).id)
        return 0
    payload = parse_json(sys.stdin.read())
    response = client.messages.create(**message_request(payload, args.model))
    log_usage(response)
    try:
        plan = to_plan(to_choice(response), payload)
    except (KeyError, TypeError, ValueError) as error:
        print(f"unusable model reply: {error}", file=sys.stderr)
        return UNUSABLE
    if plan is None:
        print("model declined the request", file=sys.stderr)
        return DECLINED
    print(json.dumps(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
