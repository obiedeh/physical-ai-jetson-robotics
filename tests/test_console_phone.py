"""Phone AR teleoperation: mapping, both phone streams, the hardened server, the bridge.

Every device and network seam is faked: the HEBI group, the ``teleop`` package, uvicorn
and ROS. The mapper runs on the committed kinematic chain and operator limits, so the
tests check the real inverse kinematics and clamping that phone takes use.
"""

from __future__ import annotations

import asyncio
import json
import math
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from synria_lerobot.console import phone as phone_module
from synria_lerobot.console.phone import (
    DEMO_START_JOINTS_DEG,
    PAIRING_COOKIE,
    SETTINGS_FILE,
    FixedStateReader,
    HebiPoseStream,
    LatestTargetSink,
    PairingGate,
    PhoneBridge,
    PhoneSample,
    PhoneTeleopSettings,
    ScriptedPoseStream,
    SimTargetPublisher,
    WebXRPoseStream,
    lan_address,
    load_mapper,
    parse_hebi_feedback,
    parse_webxr_message,
    quaternion_wxyz_to_matrix,
    rotate_toward,
)

REPOSITORY = Path(__file__).resolve().parents[1]
LAN_ADDRESS = ".".join(("192", "168", "4", "20"))  # built here so no literal is tracked
START = tuple(math.radians(v) for v in DEMO_START_JOINTS_DEG)


def settings() -> PhoneTeleopSettings:
    """The committed settings."""
    return PhoneTeleopSettings.load(REPOSITORY / SETTINGS_FILE)


def mapper(**overrides: Any) -> Any:
    """A mapper on the committed chain and limits, started at the demo pose."""
    loaded = settings()
    if overrides:
        loaded = PhoneTeleopSettings(**{**vars(loaded), **overrides})
    built = load_mapper(REPOSITORY, loaded, "50mm")
    built.reset(START, 0.01)
    return built


def sample(position: tuple[float, float, float] = (0.0, 0.0, 0.0), *, enabled: bool = True,
           gripper: int = 0, received: float = 0.0, rotation: np.ndarray | None = None
           ) -> PhoneSample:
    """A phone sample in the calibrated frame (identity calibration rotation)."""
    return PhoneSample(np.asarray(position, dtype=float),
                       np.eye(3) if rotation is None else rotation, enabled, gripper, received)


# ---- settings and helpers ----------------------------------------------------------------


def test_committed_settings_load_and_refuse_an_unlisted_phone_model() -> None:
    loaded = settings()
    assert loaded.rate_hz == 30.0
    assert loaded.camera_offset("iphone_14_pro") == (0.0, -0.02, 0.04)
    with pytest.raises(ValueError, match="no camera offset"):
        loaded.camera_offset("unknown_phone")


def test_settings_refuse_an_inverted_workspace_box() -> None:
    bad = PhoneTeleopSettings(**{**vars(settings()), "workspace_min_m": (0.1, 0.0, 0.0),
                                 "workspace_max_m": (0.0, 0.1, 0.1)})
    with pytest.raises(ValueError, match="workspace box"):
        bad.validate()


def test_quaternion_conversion_rejects_zero_and_nan_like_arkit_before_tracking() -> None:
    assert quaternion_wxyz_to_matrix([0, 0, 0, 0]) is None
    assert quaternion_wxyz_to_matrix([math.nan, 0, 0, 1]) is None
    quarter = quaternion_wxyz_to_matrix([math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])
    assert quarter is not None
    assert np.allclose(quarter @ [1, 0, 0], [0, 1, 0])


def test_rotate_toward_caps_the_turn() -> None:
    turned = rotate_toward(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), math.radians(10))
    assert math.isclose(math.degrees(math.acos(turned @ [1, 0, 0])), 10.0, abs_tol=1e-6)
    assert np.allclose(rotate_toward(np.array([1.0, 0, 0]), np.array([1.0, 0.01, 0]), 1.0),
                       np.array([1.0, 0.01, 0]) / np.linalg.norm([1.0, 0.01, 0]))


# ---- mapping -----------------------------------------------------------------------------


def test_the_first_target_repeats_the_starting_state_exactly() -> None:
    built = mapper()
    assert built.target()[:6] == pytest.approx(START)
    assert built.step(None, 0.0)[:6] == pytest.approx(START)


def test_released_button_holds_and_the_press_latches_without_moving() -> None:
    built = mapper()
    held = built.step(sample((0.3, 0.3, 0.3), enabled=False), 0.0)
    assert held[:6] == pytest.approx(START)
    latched = built.step(sample((0.3, 0.3, 0.3)), 0.0)
    assert latched[:6] == pytest.approx(START)
    assert built.calibrated and built.enabled


def test_phone_forward_moves_the_end_effector_along_robot_x() -> None:
    built = mapper()
    built.step(sample((0.0, 0.0, 0.0)), 0.0)
    before = built.status()["end_effector_m"]
    # Calibrated phone +y is its top edge, so robot +x; 5 mm is under one tick's speed limit.
    built.step(sample((0.0, 0.005, 0.0), received=0.03), 0.03)
    after = built.status()["end_effector_m"]
    assert after[0] - before[0] == pytest.approx(0.005, abs=0.0015)
    assert abs(after[1] - before[1]) < 0.0015 and abs(after[2] - before[2]) < 0.0015


def test_phone_right_edge_moves_the_end_effector_along_robot_minus_y() -> None:
    built = mapper()
    built.step(sample(), 0.0)
    before = built.status()["end_effector_m"]
    built.step(sample((0.005, 0.0, 0.0), received=0.03), 0.03)
    after = built.status()["end_effector_m"]
    assert after[1] - before[1] == pytest.approx(-0.005, abs=0.0015)


def test_a_large_jump_is_speed_limited_per_tick() -> None:
    built = mapper()
    built.step(sample(), 0.0)
    before = np.array(built.status()["end_effector_m"])
    built.step(sample((0.0, 0.0, 0.10), received=0.03), 0.03)
    after = np.array(built.status()["end_effector_m"])
    limit = built.settings.linear_speed_m_s / built.settings.rate_hz
    assert np.linalg.norm(after - before) <= limit + 0.002
    assert built.counters.speed_limited == 1


def test_targets_outside_the_workspace_box_are_clamped() -> None:
    built = mapper()
    built.step(sample(), 0.0)
    for tick in range(1, 80):
        built.step(sample((0.0, 0.0, 1.0), received=tick * 0.03), tick * 0.03)
    assert built.counters.workspace_clamps > 0
    assert built.status()["end_effector_m"][2] <= built.settings.workspace_max_m[2] + 0.003


def test_every_target_stays_inside_the_operator_joint_limits() -> None:
    built = mapper()
    built.step(sample(), 0.0)
    for tick in range(1, 120):
        t = tick * 0.03
        target = built.step(sample((0.3 * math.sin(t), 0.3 * math.cos(t), 0.2), received=t), t)
        for value, (low, high) in zip(target[:6], built.bounds, strict=True):
            assert low - 1e-9 <= value <= high + 1e-9


def test_joint_steps_are_capped_per_tick() -> None:
    built = mapper(joint_speed_rad_s=math.radians(6.0))
    built.step(sample(), 0.0)
    before = np.array(built.target()[:6])
    built.step(sample((0.0, 0.008, 0.0), received=0.03), 0.03)
    step = np.abs(np.array(built.target()[:6]) - before)
    assert step.max() <= math.radians(6.0) / 30.0 + 1e-9
    assert built.counters.joint_capped == 1


def test_an_unreachable_target_holds_the_last_solution() -> None:
    built = mapper()
    built.step(sample(), 0.0)
    built.chain = _UnreachableChain(built.chain)
    held = built.step(sample((0.0, 0.004, 0.0), received=0.03), 0.03)
    assert held[:6] == pytest.approx(START)
    assert built.counters.ik_holds == 1


def test_a_stale_pose_counts_as_released() -> None:
    built = mapper()
    built.step(sample(), 0.0)
    stale = built.step(sample((0.0, 0.004, 0.0), received=0.0), 1.0)
    assert stale[:6] == pytest.approx(START)
    assert not built.enabled and built.counters.stale_releases == 1


def test_gripper_buttons_open_and_close_within_the_stroke() -> None:
    built = mapper()
    for tick in range(60):
        built.step(sample(enabled=False, gripper=1, received=tick * 0.03), tick * 0.03)
    assert built.target()[6] == pytest.approx(0.025)
    for tick in range(60, 120):
        built.step(sample(enabled=False, gripper=-1, received=tick * 0.03), tick * 0.03)
    assert built.target()[6] == pytest.approx(0.0)


def test_recalibrate_captures_the_frame_again_on_the_next_press() -> None:
    built = mapper()
    built.step(sample(), 0.0)
    built.recalibrate()
    assert not built.calibrated
    turned = phone_module.rotation_z(math.pi / 2)
    built.step(sample(rotation=turned, received=0.03), 0.03)
    assert built.calibrated and np.allclose(built._calibration, turned)


class _UnreachableChain:
    """The real chain, except that no target can be solved."""

    def __init__(self, chain: Any) -> None:
        self._chain = chain

    def forward(self, joints: Any, lane: str) -> Any:
        return self._chain.forward(joints, lane)

    def solve_ik(self, *args: Any, **kwargs: Any) -> None:
        return None


# ---- iPhone: HEBI Mobile I/O ---------------------------------------------------------------


class _Bank:
    def __init__(self, values: dict[int, int]) -> None:
        self.values = values

    def has_int(self, channel: int) -> bool:
        return channel in self.values

    def get_int(self, channel: int) -> int:
        return self.values[channel]


class _Module:
    def __init__(self, position: Any, quaternion: Any, buttons: dict[int, int]) -> None:
        self.ar_position = position
        self.ar_orientation = quaternion
        self.io = type("IO", (), {"b": _Bank(buttons)})()


def test_hebi_feedback_maps_b1_to_enable_and_b2_b3_to_the_gripper() -> None:
    packet = [_Module(np.array([0.1, 0.2, 0.3]), np.array([1.0, 0, 0, 0]), {1: 1, 2: 0, 3: 1})]
    parsed = parse_hebi_feedback(packet, (0.0, -0.02, 0.04), 5.0)
    assert parsed is not None and parsed.enabled and parsed.gripper == -1
    assert parsed.position_m == pytest.approx([0.1, 0.22, 0.26])
    assert parsed.received_s == 5.0
    opening = parse_hebi_feedback([_Module([0, 0, 0], [1, 0, 0, 0], {2: 1})], (0, 0, 0), 0.0)
    assert opening is not None and opening.gripper == 1 and not opening.enabled


def test_hebi_feedback_without_a_pose_or_packet_is_no_sample() -> None:
    assert parse_hebi_feedback(None, (0, 0, 0), 0.0) is None
    assert parse_hebi_feedback([_Module(None, None, {})], (0, 0, 0), 0.0) is None
    assert parse_hebi_feedback([_Module([0, 0, 0], [0, 0, 0, 0], {})], (0, 0, 0), 0.0) is None


class _Group:
    """A fake HEBI group that returns one packet, then nothing."""

    def __init__(self) -> None:
        self.calls = 0

    def get_next_feedback(self, timeout_ms: int = 0) -> Any:
        self.calls += 1
        if self.calls == 1:
            return [_Module([0.0, 0.0, 0.0], [1.0, 0, 0, 0], {1: 1})]
        return None


def test_hebi_stream_reads_on_a_worker_and_reports_a_missing_app() -> None:
    stream = HebiPoseStream((0, 0, 0), group_factory=_Group, clock=lambda: 7.0)
    try:
        for _ in range(200):
            if stream.latest() is not None:
                break
            asyncio.run(asyncio.sleep(0.005))
        latest = stream.latest()
        assert latest is not None and latest.enabled and latest.received_s == 7.0
        assert stream.status()["connected"] and stream.status()["mode"] == "ios"
    finally:
        stream.close()
    missing = HebiPoseStream((0, 0, 0), group_factory=lambda: None, retry_s=0.01)
    try:
        for _ in range(100):
            if "not found" in missing.status()["state"]:
                break
            asyncio.run(asyncio.sleep(0.005))
        assert "not found" in missing.status()["state"] and not missing.status()["connected"]
    finally:
        missing.close()


# ---- Android: teleop WebXR -----------------------------------------------------------------


def test_webxr_message_maps_move_to_enable_and_a_b_to_the_gripper() -> None:
    pose = np.eye(4)
    pose[:3, 3] = [0.1, 0.0, 0.0]
    parsed = parse_webxr_message(pose, {"move": True, "reservedButtonA": True},
                                 (0.0, 0.0, 0.0), 2.0)
    assert parsed is not None and parsed.enabled and parsed.gripper == 1
    closing = parse_webxr_message(pose, {"reservedButtonB": True}, (0, 0, 0), 2.0)
    assert closing is not None and closing.gripper == -1 and not closing.enabled
    assert parse_webxr_message(np.zeros((3, 3)), {}, (0, 0, 0), 0.0) is None


class _FakeTeleop:
    """Stands in for teleop.Teleop: records its bind and exposes its app and callback."""

    instances: list[_FakeTeleop] = []

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self._Teleop__app = object()
        self.callbacks: list[Any] = []
        _FakeTeleop.instances.append(self)

    def subscribe(self, callback: Any) -> None:
        self.callbacks.append(callback)


class _FakeServer:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


def test_webxr_stream_binds_the_lan_address_with_a_launch_certificate_and_pairing_key(
        tmp_path: Path) -> None:
    pytest.importorskip("cryptography")
    served: dict[str, Any] = {}
    server = _FakeServer()

    def serve(app: Any, address: str, port: int, cert: Path, key: Path) -> _FakeServer:
        served.update(app=app, address=address, port=port, cert=cert, key=key)
        return server

    stream = WebXRPoseStream((0, 0, 0), tmp_path / "certs", address=LAN_ADDRESS,
                             teleop_factory=_FakeTeleop, serve=serve, clock=lambda: 3.0)
    teleop = _FakeTeleop.instances[-1]
    assert (teleop.host, teleop.port) == (LAN_ADDRESS, 4443)
    assert served["address"] == LAN_ADDRESS and isinstance(served["app"], PairingGate)
    assert stream.url == f"https://{LAN_ADDRESS}:4443/?k={stream.key}"
    for path in (served["cert"], served["key"]):
        if sys.platform != "win32":  # POSIX file modes only
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "BEGIN CERTIFICATE" in served["cert"].read_text()
    assert len(stream.fingerprint) == 64
    assert stream.latest() is None and not stream.status()["connected"]
    teleop.callbacks[0](np.eye(4), {"move": True})
    latest = stream.latest()
    assert latest is not None and latest.enabled and latest.received_s == 3.0
    assert stream.status()["connected"]
    stream.close()
    assert server.stopped


def test_lan_address_refuses_loopback_and_public_addresses() -> None:
    assert lan_address(probe=lambda: LAN_ADDRESS) == LAN_ADDRESS
    for bad in ("127.0.0.1", "0.0.0.0", "8.8.8.8"):
        with pytest.raises(ValueError, match="no private LAN address"):
            lan_address(probe=lambda bad=bad: bad)


def _call(gate: PairingGate, scope: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    """Run the gate once; return what it sent and whether the app was reached."""
    sent: list[dict[str, Any]] = []
    reached: list[bool] = []

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        reached.append(True)
        await send({"type": "http.response.start", "status": 200, "headers": []})

    async def receive() -> dict[str, Any]:
        return {"type": "http.request"}

    async def send(event: dict[str, Any]) -> None:
        sent.append(event)

    gate.app = app
    asyncio.run(gate(scope, receive, send))
    return sent, bool(reached)


def test_pairing_gate_refuses_requests_without_the_key() -> None:
    key = "k" * 32
    gate = PairingGate(None, key)
    sent, reached = _call(gate, {"type": "http", "path": "/", "query_string": b"", "headers": []})
    assert not reached and sent[0]["status"] == 403
    sent, reached = _call(gate, {"type": "http", "path": "/", "query_string": b"k=wrong",
                                 "headers": []})
    assert not reached and sent[0]["status"] == 403
    sent, reached = _call(gate, {"type": "websocket", "path": "/ws", "query_string": b"",
                                 "headers": []})
    assert not reached and sent == [{"type": "websocket.close", "code": 1008}]


def test_pairing_gate_sets_a_secure_cookie_from_the_link_and_then_accepts_it() -> None:
    key = "k" * 32
    gate = PairingGate(None, key)
    sent, reached = _call(gate, {"type": "http", "path": "/", "query_string": f"k={key}".encode(),
                                 "headers": []})
    assert reached
    cookie = dict(sent[0]["headers"])[b"set-cookie"].decode()
    assert cookie.startswith(f"{PAIRING_COOKIE}={key};")
    assert "Secure" in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    header = (b"cookie", f"other=1; {PAIRING_COOKIE}={key}".encode())
    _, reached = _call(gate, {"type": "websocket", "path": "/ws", "query_string": b"",
                              "headers": [header]})
    assert reached


# ---- sinks and the bridge ------------------------------------------------------------------


class _FakePublisher:
    def __init__(self, count: int) -> None:
        self.count, self.closed, self.offered = count, False, []
        self.target_topic = "/isaac/policy_joint_targets"

    def publisher_count(self) -> int:
        return self.count

    def offer(self, action: tuple[float, ...]) -> None:
        self.offered.append(action)

    def close(self) -> None:
        self.closed = True


def test_sim_target_publisher_refuses_a_topic_another_node_already_drives() -> None:
    busy = _FakePublisher(2)
    with pytest.raises(RuntimeError, match="other publisher"):
        SimTargetPublisher(publisher_factory=lambda: busy, sleep=lambda _: None)
    assert busy.closed
    alone = _FakePublisher(1)
    publisher = SimTargetPublisher(publisher_factory=lambda: alone, sleep=lambda _: None)
    publisher.offer((0.0,) * 7)
    assert alone.offered and publisher.topic == "/isaac/policy_joint_targets"


def test_the_sim_target_topic_can_never_be_a_real_arm_topic() -> None:
    from synria_lerobot.sim_policy_runner import require_sim_only_topic

    assert require_sim_only_topic(phone_module_target()) == phone_module_target()
    for topic in ("/joint_states", "/joint_commands", "/policy_joint_targets"):
        with pytest.raises(ValueError, match="real arm"):
            require_sim_only_topic(topic)


def phone_module_target() -> str:
    """The topic the console records phone takes from."""
    from synria_lerobot.console.isaac import PHONE_TARGET_TOPIC

    return PHONE_TARGET_TOPIC


def test_bridge_starts_from_the_twin_then_publishes_mapped_targets() -> None:
    now = [0.0]
    sink = LatestTargetSink(clock=lambda: now[0])
    stream = _ListStream()
    bridge = PhoneBridge(stream, mapper(), sink, FixedStateReader(START, 0.01),
                         phone_mode="ios", phone_model="iphone_14_pro",
                         clock=lambda: now[0], run_thread=False)
    first = bridge.tick()
    assert first is not None and first[:6] == pytest.approx(START)
    stream.value = sample((0.0, 0.0, 0.0), received=0.0)
    bridge.tick()
    now[0] = 0.03
    stream.value = sample((0.0, 0.004, 0.0), received=0.03)
    moved = bridge.tick()
    assert moved is not None and moved[:6] != pytest.approx(START)
    assert sink.leader().read().joint_positions_rad == pytest.approx(moved[:6])
    provenance = bridge.provenance()
    assert provenance["input_source"] == "phone" and provenance["phone_os"] == "ios"
    assert provenance["camera_offset_m"] == [0.0, -0.02, 0.04]
    status = bridge.status()
    assert status["mapper"]["enabled"] and status["published"] == 3
    bridge.close()
    assert stream.closed


def test_bridge_waits_for_the_twin_state_before_publishing() -> None:
    class Silent:
        def read(self) -> Any:
            raise RuntimeError("No state sample received")

        def close(self) -> None:
            pass

    sink = LatestTargetSink()
    unstarted = load_mapper(REPOSITORY, settings(), "50mm")
    bridge = PhoneBridge(_ListStream(), unstarted, sink, Silent(), phone_mode="android",
                         phone_model="generic", run_thread=False)
    assert bridge.tick() is None and "Waiting for the twin" in str(bridge.error)
    assert sink.sent == 0


def test_bridge_refuses_an_unknown_phone_mode() -> None:
    with pytest.raises(ValueError, match="phone mode"):
        PhoneBridge(_ListStream(), mapper(), LatestTargetSink(), FixedStateReader(START, 0.0),
                    phone_mode="windows", phone_model="generic", run_thread=False)


def test_scripted_phone_drives_the_mapper_inside_limits_without_any_device() -> None:
    clock = [0.0]
    stream = ScriptedPoseStream(clock=lambda: clock[0])
    built = mapper()
    for tick in range(300):
        clock[0] = tick / 30.0
        target = built.step(stream.latest(), clock[0])
        for value, (low, high) in zip(target[:6], built.bounds, strict=True):
            assert low - 1e-9 <= value <= high + 1e-9
    assert built.calibrated and built.counters.enabled_ticks > 200
    assert np.linalg.norm(np.array(built.target()[:6]) - START) > 0.01
    assert stream.status()["mode"] == "demo"


class _ListStream:
    """A pose stream whose next sample the test sets."""

    def __init__(self) -> None:
        self.value: PhoneSample | None = None
        self.closed = False

    def latest(self) -> PhoneSample | None:
        return self.value

    def status(self) -> dict[str, Any]:
        return {"mode": "test", "connected": self.value is not None}

    def close(self) -> None:
        self.closed = True


# ---- review fixes: restarts, rest pose, per-take counters, mixed inputs -------------------


class _Switchable:
    """A twin state reader the test can silence and restart at a new pose."""

    def __init__(self, joints: tuple[float, ...]) -> None:
        self.joints: tuple[float, ...] | None = joints

    def read(self) -> Any:
        if self.joints is None:
            raise RuntimeError("No state sample received")
        return FixedStateReader(self.joints, 0.01).read()

    def close(self) -> None:
        pass


def test_after_an_isaac_restart_the_bridge_starts_from_the_new_twin_state() -> None:
    now = [0.0]
    twin = _Switchable(START)
    sink = LatestTargetSink(clock=lambda: now[0])
    stream = _ListStream()
    bridge = PhoneBridge(stream, mapper(), sink, twin, phone_mode="ios",
                         phone_model="generic", clock=lambda: now[0], run_thread=False)
    stream.value = sample((0.0, 0.0, 0.0), received=0.0)
    bridge.tick()
    for step in range(1, 10):
        now[0] = step * 0.03
        stream.value = sample((0.0, 0.004 * step, 0.0), received=now[0])
        bridge.tick()
    twin.joints = None  # Isaac stopped
    sent = sink.sent
    assert bridge.tick() is None and sink.sent == sent and not bridge.mapper.ready
    restarted = tuple(v + 0.05 for v in START)
    twin.joints = restarted
    stream.value = None
    first = bridge.tick()
    assert first is not None and first[:6] == pytest.approx(restarted)


def test_a_rest_pose_outside_the_box_does_not_move_while_the_phone_is_still() -> None:
    built = mapper(workspace_min_m=(-0.52, -0.25, 0.30), workspace_max_m=(-0.05, 0.25, 0.45))
    assert built._ee_position[2] < 0.30  # the start pose is below the narrowed box
    start = built.target()
    built.step(sample((0, 0, 0), received=0.0), 0.0)
    for tick in range(1, 20):
        assert built.step(sample((0, 0, 0), received=tick / 30), tick / 30)[:6] \
            == pytest.approx(start[:6], abs=1e-6)


def test_bridge_counters_count_ticks_without_a_fresh_pose() -> None:
    now = [0.0]
    bridge = PhoneBridge(_ListStream(), mapper(), LatestTargetSink(clock=lambda: now[0]),
                         FixedStateReader(START, 0.01), phone_mode="android",
                         phone_model="generic", clock=lambda: now[0], run_thread=False)
    before = bridge.counters_snapshot()
    for step in range(5):
        now[0] = step * 0.03
        bridge.tick()
    after = bridge.counters_snapshot()
    assert after["no_fresh_pose_ticks"] - before["no_fresh_pose_ticks"] == 5
    assert after["published"] - before["published"] == 5


def test_merge_refuses_datasets_driven_by_different_inputs(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPOSITORY / "scripts"))
    try:
        import merge_sim_datasets
    finally:
        sys.path.pop(0)
    roots = []
    for name, source in (("leader", None), ("phone", "phone")):
        root = tmp_path / name
        root.mkdir()
        (root / "physical_contract.json").write_text("{}")
        row = {"episode_index": 0} if source is None else {"episode_index": 0,
                                                           "input_source": source}
        (root / "physical_episode_metadata.jsonl").write_text(json.dumps(row) + "\n")
        roots.append(root)
    assert merge_sim_datasets.input_sources(roots[0]) == {"leader_arm"}
    with pytest.raises(SystemExit, match="different inputs"):
        merge_sim_datasets.main(["--base", str(roots[0]), "--extra", str(roots[1]),
                                 "--output", str(tmp_path / "out"), "--repo-id", "local/x"])
