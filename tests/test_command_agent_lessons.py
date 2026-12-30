"""The lessons file is copied from the committed records and stays up to date."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import command_agent_lessons as lessons


def trial(**changes: object) -> dict[str, object]:
    """One ledger row with a right plan."""
    return {"planner": "p", "case_id": "n01", "group": "natural_wording", "utterance": "Do it",
            "expected_skill_ids": ["pick_cup"], "chosen_skill_ids": ["pick_cup"],
            "planner_outcome": "proposed", "infrastructure_failure": False,
            "decision": {"outcome": "blocked", "gate": "G3"}, **changes}


def test_committed_lessons_match_the_records() -> None:
    assert lessons.stale() == [], "run: python -m scripts.command_agent_lessons build"


@pytest.mark.parametrize(("expected", "chosen", "text"), [
    (None, ["a"], "proposed a plan for a request it should decline"),
    (["a", "b"], ["a"], "left out a step"),
    (["a"], ["a", "b"], "added a step"),
    (["a"], ["b"], "replaced a step"),
    (["a", "b"], ["b", "a"], "wrong order or repeated step"),
])
def test_mistakes_are_named(expected: list[str] | None, chosen: list[str], text: str) -> None:
    assert lessons.mistake(expected, chosen) == text


def test_right_plans_and_right_refusals_are_not_lessons() -> None:
    rows = [trial(), trial(expected_skill_ids=None, chosen_skill_ids=None,
                           planner_outcome="declined"),
            trial(expected_skill_ids=[], chosen_skill_ids=None, planner_outcome="declined")]
    assert lessons.from_trials("r", rows) == []


def test_failures_and_wrong_refusals_are_lessons() -> None:
    rows = [trial(infrastructure_failure=True), trial(planner_outcome="unusable_reply"),
            trial(chosen_skill_ids=None, planner_outcome="declined")]
    assert [x["text"] for x in lessons.from_trials("r", rows)] == [
        "the run itself failed", "gave a reply that could not be used",
        "declined a valid request"]


def test_new_run_is_picked_up_and_can_be_searched(tmp_path: Path) -> None:
    run = tmp_path / "test_2027-01-01"
    run.mkdir()
    (run / "RESULTS.md").write_text(
        "# T\n\n**In short:** it went\nwell.\n\n| M | R | T | |\n|---|---|---|---|\n"
        "| Speed | 3 | 5 | **missed** |\n| Size | 5 | 5 | met |\n\n## Decision\n\nKeep it.\n\n"
        "## Full audits\n\nnot this\n", encoding="utf-8")
    (run / "trials.jsonl").write_text(json.dumps(trial(chosen_skill_ids=["roll"])) + "\n",
                                      encoding="utf-8")
    (tmp_path / "audit.jsonl").write_text(json.dumps({
        "planner_name": "p", "utterance": "fetch my tea", "gates": [{"reason": "no skill"}],
        "decision": {"outcome": "blocked", "gate": "G1"}}) + "\n", encoding="utf-8")
    assert lessons.stale(tmp_path) == ["LESSONS.md", "lessons.jsonl"]
    lessons.build(tmp_path)
    assert lessons.stale(tmp_path) == []
    assert [(x["kind"], x["text"]) for x in lessons.collect(tmp_path)] == [
        ("missed target", "Speed: 3; target 5"), ("summary", "it went well."),
        ("decision", "Keep it."), ("planner mistake", "replaced a step")]
    assert [x["text"] for x in lessons.find(["TEA"], tmp_path)] == ["G1: no skill"]
    assert "tea" not in (tmp_path / "LESSONS.md").read_text(encoding="utf-8")


def test_reader_errors_come_from_both_score_layouts() -> None:
    error = {"answer": "yes", "case_id": "m1", "sentence": "s"}
    report = {"readers": {"human": {"errors": [error]},
                          "agent_form_new_0": {"new": {"errors": [{**error, "answer": "no"}]}}}}
    assert [x["text"] for x in lessons.from_readers("r", report)] == [
        "said yes to a wrong plan", "said no to a right plan"]
