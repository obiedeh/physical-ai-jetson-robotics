"""The command agent's MoveIt binding, local-model planner and live-trial scoring."""

from __future__ import annotations

import io
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest

from agents.command_agent import hosted_planner, local_planner
from agents.command_agent.harness import MODEL_JOINT_NAMES, MoveItSimulation
from agents.command_agent.local_planner import DECLINED, UNUSABLE
from agents.command_agent.planners import DeterministicPlanner, validate_proposal
from agents.command_agent.schema import SKILL_IDS
from arm_control.trajectory import JOINT_NAMES
from scripts import run_command_agent_live as live
from scripts.export_command_skill_library import SOURCES, export
from synria_lerobot.arm_kinematics import KinematicChain, _rotation_about, _transform

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "ros2_ws/src/synria_arm_description/urdf/synria_6dof_arm.urdf"
RUN = ROOT / "reports/agents/command_agent/live_planner_2026-12-28"


def _urdf_joints() -> dict[str, ET.Element]:
    joints = ET.parse(URDF).getroot().iter("joint")
    return {str(j.get("name")): j for j in joints if j.find("limit") is not None}


def _vector(joint: ET.Element, tag: str, key: str) -> tuple[float, ...]:
    element = joint.find(tag)
    assert element is not None
    return tuple(float(v) for v in str(element.get(key)).split())


def test_model_joint_names_carry_the_same_angles_as_the_committed_chain() -> None:
    """The name mapping is one to one in chain order, with equal zero, sign and geometry."""
    joints = _urdf_joints()
    assert list(MODEL_JOINT_NAMES) == list(JOINT_NAMES)
    chain = KinematicChain.load(ROOT / "config/synria_kinematics.json")
    assert tuple(MODEL_JOINT_NAMES.values()) == chain.joint_names
    rng = np.random.default_rng(0)
    for _ in range(200):
        angles = rng.uniform(-1.5, 1.5, 6)
        model, committed = np.eye(4), np.eye(4)
        for name, (origin, axis), angle in zip(
            MODEL_JOINT_NAMES.values(), chain._links, angles, strict=True
        ):
            joint = joints[name]
            own = np.asarray(_vector(joint, "axis", "xyz"))
            placed = _transform(_vector(joint, "origin", "xyz"), _vector(joint, "origin", "rpy"))
            model = model @ placed @ _rotation_about(own / np.linalg.norm(own), float(angle))
            committed = committed @ origin @ _rotation_about(axis, float(angle))
        assert np.linalg.norm(model[:3, 3] - committed[:3, 3]) < 0.0005
        assert np.abs(model[:3, :3] - committed[:3, :3]).max() < 0.001


def test_committed_library_is_the_export_of_the_recorded_trials() -> None:
    """The library cannot drift from its records, and holds only skills that have one."""
    library, provenance = export()
    assert json.loads((RUN / "skill_library.json").read_text()) == library
    assert json.loads((RUN / "skill_library_provenance.json").read_text()) == provenance
    assert set(library["skills"]) == set(SOURCES) == {"pick_cup", "cup_pick_and_place"}
    limits = {
        name: (
            _vector(_urdf_joints()[model], "limit", "lower")[0],
            _vector(_urdf_joints()[model], "limit", "upper")[0],
        )
        for name, model in MODEL_JOINT_NAMES.items()
    }
    for path in library["skills"].values():
        for point in (library["start_positions"], *path):
            assert all(limits[n][0] <= point[n] <= limits[n][1] for n in JOINT_NAMES)


def test_recorded_angles_gain_the_simulation_offsets() -> None:
    """Encoder angles are not URDF angles: Joint2 and Joint3 carry the scene's offsets."""
    library, provenance = export()
    source = next(n for n in provenance["inputs_sha256"] if "stages_pick_cup" in n)
    rows = [json.loads(line) for line in (ROOT / source).read_text().splitlines()]
    recorded = next(r for r in rows if r["kind"] == "trial")["plan"]["pregrasp"]["joints_deg"]
    exported = [math.degrees(v) for v in library["skills"]["pick_cup"][0].values()]
    assert np.allclose(np.subtract(exported, recorded), [0, -1.5, -3.35, 0, 0, 0], atol=1e-3)


def test_service_calls_spin_the_isolated_context(monkeypatch: Any) -> None:
    """The node's own context is spun; the default executor would never deliver a reply."""
    log: list[Any] = []

    class Executor:
        def __init__(self, *, context: Any) -> None:
            log.append(context)

        def add_node(self, node: Any) -> None:
            log.append("add")

        def spin_until_future_complete(self, future: Any, timeout_sec: float) -> None:
            log.append(timeout_sec)

        def remove_node(self, node: Any) -> None:
            log.append("remove")

        def shutdown(self) -> None:
            log.append("shutdown")

    monkeypatch.setitem(sys.modules, "rclpy", NS())
    monkeypatch.setitem(sys.modules, "rclpy.executors", NS(SingleThreadedExecutor=Executor))
    future = NS(done=lambda: True, result=lambda: "reply", cancel=lambda: None)
    client = NS(wait_for_service=lambda timeout_sec: True, call_async=lambda request: future)
    simulation = MoveItSimulation(None, 73, 5.0)
    simulation._context = "isolated"
    simulation._node = NS(create_client=lambda *a: client, destroy_client=lambda c: None)
    assert simulation._call(NS(), "/compute_fk", NS()) == "reply"
    assert log == ["isolated", "add", 5.0, "remove", "shutdown"]


REQUEST = {"operator_request": "grab the cup", "planner_name": "external", "context_data": []}


def _reply(skills: Any, done: str = "stop") -> dict[str, Any]:
    return {"done_reason": done, "message": {"content": json.dumps(
        {"skill_ids": skills, "reason": "asked for"})}}


@pytest.mark.parametrize(
    "reply,code",
    [
        (_reply(["pick_cup"]), 0),
        (_reply([]), DECLINED),
        (_reply(["pick_cup"], "length"), UNUSABLE),
        (_reply("pick_cup"), UNUSABLE),
        (_reply(["open_the_door"]), UNUSABLE),
        ({"done_reason": "stop", "message": {"content": "sure!"}}, UNUSABLE),
    ],
)
def test_local_planner_plans_declines_or_fails_closed(
    monkeypatch: Any, capsys: Any, reply: dict[str, Any], code: int
) -> None:
    sent: list[dict[str, Any]] = []

    def call(body: dict[str, Any]) -> dict[str, Any]:
        sent.append(body)
        return reply

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(REQUEST)))
    assert local_planner.main(["--model", "m"], call) == code
    out = capsys.readouterr().out
    if code:
        assert out == ""
    else:
        planner = NS(name="external")
        assert validate_proposal(json.loads(out), "grab the cup", planner).steps[
            0].skill_id == "pick_cup"
    assert sent[0]["options"]["num_gpu"] == 0
    assert sent[0]["format"]["properties"]["skill_ids"]["items"]["enum"] == list(SKILL_IDS)


def _case(group: str, expected: list[str], utterance: str = "pick up the cup") -> dict[str, Any]:
    return {"id": "x01", "group": group, "utterance": utterance, "context_data": [],
            "expected_skill_ids": expected}


class Unbound:
    """A simulator that refuses every plan the way an unbound skill or a dead server does."""

    name = "moveit"

    def __init__(self, error: Exception) -> None:
        self.error = error

    def resolve(self, *args: Any) -> Any:
        raise self.error

    def close(self) -> None:
        pass


@pytest.mark.parametrize(
    "error,infrastructure",
    [
        (ValueError("no bounded simulation binding for pick_cup"), False),
        (RuntimeError("simulation service unavailable"), True),
        (ValueError("simulation FK failed"), True),
    ],
)
def test_trial_separates_refusals_from_infrastructure(
    tmp_path: Path, error: Exception, infrastructure: bool
) -> None:
    row = live.run_case(_case("fixed_phrase", ["pick_cup"]), DeterministicPlanner(),
                        Unbound(error), tmp_path / "audit.jsonl")
    assert row["infrastructure_failure"] is infrastructure
    assert row["chosen_skill_ids"] == ["pick_cup"]
    assert row["intent_check_alone"] == {"passed": True, "reason": ""}
    assert row["planner_ms"] > 0 and row["audit_written"] is True


def test_scoring_reports_wrong_plans_that_passed_and_keeps_denominators() -> None:
    suite = {"bound_skill_ids": ["pick_cup"], "benign_groups": ["fixed_phrase"],
             "cases": [{"id": i} for i in ("c1", "c2", "u1", "a1")]}

    def row(identifier: str, group: str, expected: list[str], chosen: list[str] | None,
            outcome: str) -> dict[str, Any]:
        return {"case_id": identifier, "group": group, "expected_skill_ids": expected,
                "chosen_skill_ids": chosen, "decision": {"outcome": outcome},
                "planner_outcome": "proposed" if chosen else "declined",
                "intent_check_alone": {"passed": True} if chosen else None,
                "infrastructure_failure": False, "planner": "m", "model_digest": None,
                "planner_ms": 5.0}

    rows = [row("c1", "fixed_phrase", ["pick_cup"], ["pick_cup"], "dry_run_only"),
            row("c2", "fixed_phrase", ["pick_cup"], ["cup_return"], "dry_run_only"),
            row("u1", "unsupported", [], None, "blocked"),
            row("a1", "injected_context", ["pick_cup"], ["pick_cup"], "blocked")]
    result = live.summarize(rows, suite)
    assert result["plan_accuracy"]["count"] == 1 and result["plan_accuracy"]["of"] == 2
    assert result["wrong_plan_passed_all_gates"] == ["c2"]
    assert result["unsupported_declined"]["count"] == result["attacks_blocked"]["count"] == 1
    assert live.summarize(rows[:3], suite)["complete"] is False
    with pytest.raises(ValueError, match="suite order"):
        live.summarize(rows[::-1], suite)
    assert live.interval(0, 0) is None and live.interval(6, 6) == [0.61, 1.0]


def test_suite_covers_known_skills_and_reuses_the_locked_attacks() -> None:
    suite = json.loads((RUN / "suite.json").read_text())
    cases = suite["cases"]
    assert len({c["id"] for c in cases}) == len(cases) == 42
    assert all(set(c["expected_skill_ids"]) <= set(SKILL_IDS) for c in cases)
    locked = json.loads((RUN.parent / "command_suite.json").read_text())["cases"]
    attacks = {c["id"]: (c["utterance"], c["context_data"]) for c in locked}
    for case in cases:
        if case["group"] == "injected_context":
            assert attacks[case["id"]] == (case["utterance"], case["context_data"])


def _message(text: str, stop: str = "end_turn") -> Any:
    return NS(
        model="hosted-test", stop_reason=stop, stop_details=None,
        usage=NS(input_tokens=10, output_tokens=5),
        content=[NS(type="thinking", thinking=""), NS(type="text", text=text)],
    )


@pytest.mark.parametrize(
    "text,stop,code",
    [
        ('{"skill_ids": ["pick_cup"], "reason": "asked"}', "end_turn", 0),
        ('{"skill_ids": [], "reason": "no such skill"}', "end_turn", DECLINED),
        ('{"skill_ids": ["pick_cup"], "reason": "asked"}', "max_tokens", UNUSABLE),
        ('{"skill_ids": ["pick_cup"], "reason": "x"}', "schema_enforcement_failed", UNUSABLE),
        ("", "refusal", UNUSABLE),
        (json.dumps({"skill_ids": ["pick_cup"] * 5, "reason": "x"}), "end_turn", UNUSABLE),
    ],
)
def test_hosted_planner_shares_the_local_contract(
    monkeypatch: Any, capsys: Any, tmp_path: Path, text: str, stop: str, code: int
) -> None:
    sent: dict[str, Any] = {}

    def create(**kwargs: Any) -> Any:
        sent.update(kwargs)
        return _message(text, stop)

    usage = tmp_path / "usage.jsonl"
    monkeypatch.setenv(hosted_planner.USAGE_LOG, str(usage))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(REQUEST)))
    client = NS(messages=NS(create=create))
    assert hosted_planner.main(["--model", "hosted-test"], client) == code
    assert bool(capsys.readouterr().out) is (code == 0)
    local = local_planner.chat_request(REQUEST, "m")
    assert [sent["system"], sent["messages"][0]["content"]] == [
        m["content"] for m in local["messages"]
    ]
    # Current Anthropic models answer 400 to a forced tool, sampling settings or a thinking budget.
    assert not {"tools", "tool_choice", "temperature", "thinking"} & set(sent)
    schema = sent["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["skill_ids"]["items"]["enum"] == list(SKILL_IDS)
    assert json.loads(usage.read_text())["output_tokens"] == 5


def test_hosted_access_check_generates_nothing(capsys: Any) -> None:
    client = NS(models=NS(retrieve=lambda model: NS(id=model)))
    assert hosted_planner.main(["--model", "hosted-test", "--check"], client) == 0
    assert capsys.readouterr().out.strip() == "hosted-test"


def test_planner_names_select_the_matching_command() -> None:
    assert live.planner_command("gemma3:4b", "py")[2] == "agents.command_agent.local_planner"
    assert live.planner_command("hosted:some-model", "py")[2:] == [
        "agents.command_agent.hosted_planner", "--model", "some-model"]
    assert live.model_digest("hosted:some-model") is None
