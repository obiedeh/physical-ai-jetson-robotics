"""The command agent's MoveIt binding: joint names, recorded skill paths and ROS spinning."""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np

from agents.command_agent.harness import MODEL_JOINT_NAMES, MoveItSimulation
from arm_control.trajectory import JOINT_NAMES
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
