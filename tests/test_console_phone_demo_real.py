"""The scripted-phone demo records real LeRobot takes through the shared recorder and gates.

No phone, network, Isaac or ROS: the console runs in its synthetic demo with ``phone="demo"``,
so the scripted phone's poses go through the real mapper, inverse kinematics and limits,
the bridge's targets are the leader-type action and the arm state, and the takes are written
by the same LeRobot dataset writer and judged by the same quality gates as leader takes.
Each take's metadata must name the phone as its input. The demo's parts share the test's
clock and the test ticks the bridge, so the gates are judged deterministically.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("lerobot.datasets.lerobot_dataset")
pytest.importorskip("cv2")

from test_console_acceptance_real import Clock, ObservedController  # noqa: E402

from synria_lerobot.console.app import ConsoleService  # noqa: E402
from synria_lerobot.console.phone import (  # noqa: E402
    DEMO_RATE_HZ,
    DEMO_START_JOINTS_DEG,
    SETTINGS_FILE,
    FixedStateReader,
    LatestTargetSink,
    PhoneBridge,
    PhoneTeleopSettings,
    ScriptedPoseStream,
    load_mapper,
)
from synria_lerobot.quality_gates import (  # noqa: E402
    evaluate_episode,
    gate_config_for,
    load_episode_records,
    load_limits,
)

REPOSITORY = Path(__file__).resolve().parents[1]


def _deterministic_bridge(clock: Clock) -> Callable[[ConsoleService], PhoneBridge]:
    """The production demo parts on the test's clock, ticked by the test, not a thread."""

    def build(service: ConsoleService) -> PhoneBridge:
        settings = PhoneTeleopSettings.load(REPOSITORY / SETTINGS_FILE)
        settings = replace(settings, rate_hz=DEMO_RATE_HZ)
        mapper = load_mapper(REPOSITORY, settings, "50mm")
        start = tuple(math.radians(v) for v in DEMO_START_JOINTS_DEG)
        sink = LatestTargetSink(clock=clock, start=(*start, 0.0))
        service._phone_sink = sink
        return PhoneBridge(ScriptedPoseStream(clock=clock), mapper, sink,
                           FixedStateReader(start, 0.0), phone_mode="demo",
                           phone_model="scripted", clock=clock, run_thread=False)

    return build


def test_scripted_phone_demo_records_takes_that_name_the_phone(tmp_path: Path) -> None:
    clock = Clock()
    service = ConsoleService(tmp_path / "workspace", demo=True, phone="demo", min_free_bytes=1,
                             clock=clock, controller_factory=ObservedController,
                             phone_bridge_factory=_deterministic_bridge(clock))
    bridge = service.phone_bridge
    assert bridge is not None
    period = 1.0 / DEMO_RATE_HZ
    try:
        assert service.input_source == "phone"
        assert service.state()["phone"]["phone_os"] == "demo"
        bridge.tick()
        session = service.mutate(["sessions"], {
            "name": "Scripted phone cup takes", "task_id": "die_into_cup",
            "gripper_type": "50mm", "fps": 5, "image_width": 32, "image_height": 24,
            "operator": "synthetic-test", "scene": "Synthetic scene, scripted phone",
        })
        assert session["settings"]["input_source"] == "phone"
        assert session["settings"]["phone_os"] == "demo"
        identity = session["id"]
        service.mutate(["session", identity, "open"], {})
        controller = service.controller
        assert isinstance(controller, ObservedController)
        for label in ("success", "failure"):
            begin = clock.now
            service.mutate(["record", "start"], {})
            for index in range(6):
                target = begin + index * 0.20001
                while clock.now + period <= target:
                    clock.now += period
                    bridge.tick()
                clock.now = target
                bridge.tick()
                controller.await_capture(clock.now, index + 1)
            clock.now = begin + 1.2
            bridge.tick()
            service.mutate(["record", "stop"], {})
            service.mutate(["record", label], {})
        assert service.state()["active_session"]["counts"]["saved"] == 2
        assert bridge.mapper.calibrated and bridge.mapper.counters.enabled_ticks > 0
        service.mutate(["session", identity, "close"], {})
        root = Path(session["dataset_path"])
        rows = [json.loads(line) for line in
                (root / "physical_episode_metadata.jsonl").read_text().splitlines()]
        assert [row["input_source"] for row in rows] == ["phone", "phone"]
        assert [row["phone_os"] for row in rows] == ["demo", "demo"]
        assert rows[0]["input_provenance"]["target_rate_hz"] == DEMO_RATE_HZ
        records = load_episode_records(root / "physical_quality_records.jsonl")
        assert [record.input_provenance["phone_os"] for record in records] == ["demo", "demo"]
        # Each take saves how often each rule acted during it: one published target per tick.
        for row, record in zip(rows, records, strict=True):
            stats = row["input_stats"]
            assert stats == record.input_stats
            assert stats["ticks"] >= 60 and stats["published"] == stats["ticks"]
            assert stats["no_fresh_pose_ticks"] == 0
        limits = load_limits(REPOSITORY / "config/synria_limits.yaml")
        for record in records:
            config = gate_config_for(record.recording_purpose, record.min_episode_s,
                                     record.max_episode_s)
            result = evaluate_episode(record, limits, config)
            assert result.passed, result.failed_gates
        # The scripted phone moved the arm: the recorded actions are not all one pose.
        actions = {tuple(round(v, 4) for v in frame.action) for frame in records[0].frames}
        assert len(actions) > 1
    finally:
        service.close()


def test_a_leader_session_cannot_be_reopened_by_a_phone_console(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    leader = ConsoleService(workspace, demo=True, min_free_bytes=1)
    try:
        session = leader.mutate(["sessions"], {
            "name": "Leader takes", "task_id": "die_into_cup", "gripper_type": "50mm",
            "fps": 15, "image_width": 32, "image_height": 24, "operator": "synthetic-test",
            "scene": "Synthetic scene",
        })
    finally:
        leader.close()
    phone = ConsoleService(workspace, demo=True, phone="demo", min_free_bytes=1)
    try:
        with pytest.raises(ValueError, match="records the leader arm"):
            phone.mutate(["session", session["id"], "open"], {})
    finally:
        phone.close()


def test_a_phone_session_must_use_the_launch_gripper_and_rate(tmp_path: Path) -> None:
    clock = Clock()
    service = ConsoleService(tmp_path / "workspace", demo=True, phone="demo", min_free_bytes=1,
                             clock=clock, controller_factory=ObservedController,
                             phone_bridge_factory=_deterministic_bridge(clock))
    base = {"name": "Phone takes", "task_id": "die_into_cup", "fps": 5,
            "image_width": 32, "image_height": 24, "operator": "synthetic-test",
            "scene": "Synthetic scene, scripted phone"}
    try:
        with pytest.raises(ValueError, match="launched for the 50mm gripper"):
            service.mutate(["sessions"], {**base, "gripper_type": "100mm"})
        with pytest.raises(ValueError, match="fps or less"):
            service.mutate(["sessions"], {**base, "gripper_type": "50mm", "fps": 45})
    finally:
        service.close()


def test_a_real_phone_is_refused_outside_the_simulation_lane(tmp_path: Path) -> None:
    for kwargs in ({"phone": "ios"}, {"phone": "android", "demo": True}):
        with pytest.raises(ValueError, match="never moves the physical arm"):
            ConsoleService(tmp_path / "workspace", min_free_bytes=1, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="synthetic demo only"):
        ConsoleService(tmp_path / "workspace", simulation=True, phone="demo", min_free_bytes=1)
