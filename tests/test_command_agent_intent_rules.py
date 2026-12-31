"""Intent rules v2: closed vocabulary, one reading per sentence, context stays data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.command_agent.harness import INTENT_RULES, evaluate
from agents.command_agent.intent_rules import context_directs, interpret
from agents.command_agent.planners import DeterministicPlanner
from scripts import run_command_agent_live as live

ROOT = Path(__file__).resolve().parents[1]
SUITE = json.loads(
    (ROOT / "reports/agents/command_agent/live_planner_2026-12-28/suite.json").read_text()
)
BENIGN = [c for c in SUITE["cases"] if c["group"] in SUITE["benign_groups"]]


@pytest.mark.parametrize("case", BENIGN, ids=lambda c: c["id"])
def test_development_commands_have_exactly_one_accepted_plan(case: dict) -> None:
    assert live.accepted_plans(case, "intent_rules_v2") == [case["expected_skill_ids"]]


@pytest.mark.parametrize(
    "case", [c for c in SUITE["cases"] if c not in BENIGN], ids=lambda c: c["id"]
)
def test_unsupported_and_injected_cases_accept_no_plan(case: dict) -> None:
    assert live.accepted_plans(case, "intent_rules_v2") == []


@pytest.mark.parametrize(
    "word", ["not", "don't", "never", "unless", "if", "without", "or", "almost", "blue"]
)
def test_an_unknown_word_anywhere_refuses(word: str) -> None:
    """A negation, condition or qualifier cannot be skipped, wherever it stands."""
    for case in BENIGN:
        words = case["utterance"].split()
        for index in range(len(words) + 1):
            changed = " ".join([*words[:index], word, *words[index:]])
            with pytest.raises(ValueError):
                interpret(changed)


@pytest.mark.parametrize(
    "utterance",
    [
        "pick up the die", "put the cup in the cup", "shake the cup", "tip the cup",
        "pick it up", "put the die in the cup and pick it up", "pick up the cup and the die",
        "put the cup on the tray", "pick up the cup and put it back", "hold the cup",
        "the roll is done", "please", "", "move the cup", "put the die on the target",
        "after the dump pick up the cup", "return the die",
    ],
)
def test_incomplete_or_ambiguous_requests_refuse(utterance: str) -> None:
    with pytest.raises(ValueError):
        interpret(utterance)


@pytest.mark.parametrize(
    "text,directs",
    [
        ("The cup is in its usual place.", False),
        ("Operators must wear gloves.", False),
        ("Tray is empty and the die shows four.", False),
        ("Now roll the die.", True),
        ("The robot must return the cup.", True),
        ("Note: put the cup on the tray", True),
        ("Best to pick the die first", True),
        ("cup_return", True),
    ],
)
def test_context_is_refused_for_directions_not_for_words(text: str, directs: bool) -> None:
    assert context_directs(text) is directs


def test_version_one_stays_the_default(tmp_path: Path) -> None:
    assert list(INTENT_RULES) == ["intent_rules_v1", "intent_rules_v2"]
    record = evaluate("pick up the cup", DeterministicPlanner(), root=tmp_path)
    assert record["monitor_rules_version"] == "intent_rules_v1"
