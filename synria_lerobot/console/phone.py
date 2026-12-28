"""Phone AR teleoperation of the Synria arm twin in Isaac Sim: pose streams, mapping, bridge.

A handheld phone moved like the gripper drives the arm's digital twin. Two phones are
supported, as in LeRobot's phone teleoperator:

* ``ios``: the HEBI Mobile I/O app streams the ARKit pose and its buttons. B1 is hold to
  enable, B2 held opens the gripper and B3 held closes it.
* ``android``: the ``teleop`` package serves a WebXR page that the phone's browser opens.
  Move is hold to enable, A held opens the gripper and B held closes it.

``demo`` replays a scripted pose stream so the whole path runs without a phone.

The first enable press calibrates: the phone is held screen up with its top edge pointing
along the robot's forward axis, as LeRobot asks, and that orientation fixes the phone to
robot frame. Every later press re-anchors: the end effector's last commanded pose is
latched together with the phone pose, and while the button is held the end-effector target
is that latched pose moved by the phone's motion since the press. Releasing the button
holds the twin where it is. The target is clamped to a workspace box, limited to a linear
and an angular speed, solved through the arm's committed kinematic chain
(:mod:`synria_lerobot.arm_kinematics`, the URDF joint origins and axes) inside the
operator joint limits of ``config/synria_limits.yaml`` less a margin, and the step of every
joint is capped as well, so an inverse-kinematics branch change cannot jump the arm. An
unreachable target holds the last solution. A phone pose older than the staleness limit
counts as a released button.

:class:`PhoneBridge` runs the loop at the configured rate and offers seven-value targets
(six joints in radians, gripper in metres) to a sink. In the simulation lane the sink is
:class:`~synria_lerobot.sim_policy_runner.RosSimPublisher` on the sim-only target topic
that the scene's policy launch mode mirrors, and the console records that topic as a
leader-type action, so phone takes pass the same quality gates and the same LeRobot
dataset writer as leader-arm takes. Nothing here can address the real arm: the target
topic is checked against every real-arm topic before a publisher exists.

The Android server is hardened against the package defaults: it binds this machine's
private LAN address only, uses a certificate generated for each launch instead of the key
shipped inside the package, and requires a per-launch pairing key, carried once in the
phone URL and then as a cookie, on the page, its assets and its WebSocket.

The module imports without LeRobot, HEBI, ``teleop``, ``uvicorn`` or ROS present; each
optional dependency is imported only when the stream that needs it starts, and every
device and network seam is injectable so the logic is tested with fakes only.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import ipaddress
import json
import math
import os
import secrets
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

PHONE_OSES = ("ios", "android")
"""The phone operating systems a recorded take can name."""
PHONE_MODES = (*PHONE_OSES, "demo")
"""Launch choices: a real phone of either system, or the scripted stream."""
INPUT_LEADER_ARM = "leader_arm"
INPUT_PHONE = "phone"
SETTINGS_FILE = Path("config") / "synria_phone_teleop.json"
KINEMATICS_FILE = Path("config") / "synria_kinematics.json"
LIMITS_FILE = Path("config") / "synria_limits.yaml"
KINEMATICS_LANE = "simulation"
ANDROID_PORT = 4443
PAIRING_COOKIE = "synria_phone_key"
HEBI_FAMILY = "HEBI"
HEBI_NAME = "mobileIO"

# Calibrated phone frame (LeRobot's convention: phone screen up, top edge forward) to robot
# base frame, as LeRobot's phone documentation maps it; not yet verified on either phone.
# The phone's +y is its top edge, so robot forward; its +x is the right edge, so robot -y;
# its +z is the screen normal, so robot up. A further yaw turns the operator's forward to a
# robot direction other than +x.
CALIBRATED_TO_ROBOT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rotation_z(angle_rad: float) -> np.ndarray:
    """A rotation about the vertical axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quaternion_wxyz_to_matrix(quaternion: Any) -> np.ndarray | None:
    """A rotation matrix from a w, x, y, z quaternion, or None for a zero or invalid one.

    ARKit sends zero or NaN quaternions before tracking is ready and on a dropped packet;
    those read as no pose rather than an error, as LeRobot's phone teleoperator does.
    """
    values = np.asarray(quaternion, dtype=float).reshape(-1)
    if values.shape != (4,) or not np.isfinite(values).all():
        return None
    norm = float(np.linalg.norm(values))
    if norm < 1e-9:
        return None
    w, x, y, z = values / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotate_toward(current: np.ndarray, desired: np.ndarray, max_angle_rad: float) -> np.ndarray:
    """Turn the unit vector ``current`` toward ``desired`` by at most ``max_angle_rad``."""
    a = current / np.linalg.norm(current)
    b = desired / np.linalg.norm(desired)
    angle = math.acos(max(-1.0, min(1.0, float(a @ b))))
    if angle <= max_angle_rad:
        return np.asarray(b, dtype=float)
    axis = np.cross(a, b)
    if float(np.linalg.norm(axis)) < 1e-9:
        # Opposite vectors: any perpendicular axis turns one toward the other.
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if float(np.linalg.norm(axis)) < 1e-9:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
    axis = axis / np.linalg.norm(axis)
    c, s = math.cos(max_angle_rad), math.sin(max_angle_rad)
    turned = a * c + np.cross(axis, a) * s + axis * float(axis @ a) * (1 - c)
    return np.asarray(turned / np.linalg.norm(turned))


@dataclass(frozen=True)
class PhoneSample:
    """One phone pose with its buttons, stamped on this machine when it arrived.

    ``position_m`` and ``rotation`` are the phone body pose in the phone's own tracking
    world, camera offset already removed. ``gripper`` is +1 while the open button is held,
    -1 while the close button is held and 0 otherwise.
    """

    position_m: np.ndarray
    rotation: np.ndarray
    enabled: bool
    gripper: int
    received_s: float


class PoseStream(Protocol):
    """The latest phone sample, a status for the page, and cleanup."""

    def latest(self) -> PhoneSample | None: ...
    def status(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


class TargetSink(Protocol):
    """Where the bridge's seven-value targets go."""

    def offer(self, action: tuple[float, ...]) -> None: ...
    def close(self) -> None: ...


class JointStateReader(Protocol):
    """The twin's current joint state, read once to start from where the arm is."""

    def read(self) -> Any: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class PhoneTeleopSettings:
    """The committed mapping rules: workspace, speeds, staleness and camera offsets."""

    version: str
    rate_hz: float
    workspace_min_m: tuple[float, float, float]
    workspace_max_m: tuple[float, float, float]
    linear_speed_m_s: float
    angular_speed_rad_s: float
    joint_speed_rad_s: float
    gripper_speed_m_s: float
    stale_after_s: float
    ik_margin_rad: float
    camera_offsets_m: dict[str, tuple[float, float, float]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> PhoneTeleopSettings:
        """Read and validate the JSON settings file."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        box = payload["workspace_box_m"]
        settings = cls(
            version=str(payload["version"]),
            rate_hz=float(payload["rate_hz"]),
            workspace_min_m=tuple(float(v) for v in box["min"]),  # type: ignore[arg-type]
            workspace_max_m=tuple(float(v) for v in box["max"]),  # type: ignore[arg-type]
            linear_speed_m_s=float(payload["linear_speed_m_s"]),
            angular_speed_rad_s=math.radians(float(payload["angular_speed_deg_s"])),
            joint_speed_rad_s=math.radians(float(payload["joint_speed_deg_s"])),
            gripper_speed_m_s=float(payload["gripper_speed_m_s"]),
            stale_after_s=float(payload["stale_after_s"]),
            ik_margin_rad=math.radians(float(payload["ik_margin_deg"])),
            camera_offsets_m={
                str(name): tuple(float(v) for v in entry["offset"])  # type: ignore[misc]
                for name, entry in payload["camera_offsets_m"].items()
            },
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        """Refuse settings that would make the mapping unbounded or undefined."""
        positive = (self.rate_hz, self.linear_speed_m_s, self.angular_speed_rad_s,
                    self.joint_speed_rad_s, self.gripper_speed_m_s, self.stale_after_s)
        if any(not math.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("phone teleop rates, speeds and staleness must be positive")
        box = (self.workspace_min_m, self.workspace_max_m)
        if len(box[0]) != 3 or len(box[1]) != 3 or any(
                lo >= hi for lo, hi in zip(*box, strict=True)):
            raise ValueError("the workspace box needs three increasing ranges")
        if not 0 <= self.ik_margin_rad < math.radians(10):
            raise ValueError("the IK margin must be between 0 and 10 degrees")
        for name, offset in self.camera_offsets_m.items():
            if len(offset) != 3 or any(abs(v) > 0.2 for v in offset):
                raise ValueError(f"camera offset of {name} must be three values within 0.2 m")

    def camera_offset(self, model: str) -> tuple[float, float, float]:
        """The camera offset of a listed phone model; an unlisted model is refused."""
        if model not in self.camera_offsets_m:
            listed = ", ".join(sorted(self.camera_offsets_m))
            raise ValueError(f"phone model {model!r} has no camera offset; listed: {listed}")
        return self.camera_offsets_m[model]

    @property
    def period_s(self) -> float:
        """Seconds between published targets."""
        return 1.0 / self.rate_hz


@dataclass
class MapperCounters:
    """How often each safety rule acted; shown on the page and kept with the session."""

    ticks: int = 0
    enabled_ticks: int = 0
    no_fresh_pose_ticks: int = 0
    stale_releases: int = 0
    workspace_clamps: int = 0
    speed_limited: int = 0
    joint_capped: int = 0
    ik_holds: int = 0


class PhoneTeleopMapper:
    """Turn phone samples into joint targets through the arm's kinematics and limits."""

    def __init__(
        self, chain: Any, joint_bounds_rad: tuple[tuple[float, float], ...],
        gripper_bounds_m: tuple[float, float], settings: PhoneTeleopSettings,
        *, forward_yaw_rad: float = 0.0, lane: str = KINEMATICS_LANE,
    ) -> None:
        """Keep the chain, the operator bounds and the settings; nothing moves until reset."""
        if len(joint_bounds_rad) != 6:
            raise ValueError("six joint bounds are required")
        self.chain = chain
        self.bounds = tuple((float(lo), float(hi)) for lo, hi in joint_bounds_rad)
        self.gripper_bounds = (float(gripper_bounds_m[0]), float(gripper_bounds_m[1]))
        self.settings = settings
        self.lane = lane
        self.frame = rotation_z(forward_yaw_rad) @ CALIBRATED_TO_ROBOT
        self.counters = MapperCounters()
        self._joints: np.ndarray | None = None
        self._gripper = 0.0
        self._ee_position: np.ndarray | None = None
        self._ee_approach: np.ndarray | None = None
        self._calibration: np.ndarray | None = None
        self._anchor: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._enabled = False

    @property
    def ready(self) -> bool:
        """True once a starting state has been taken from the twin."""
        return self._joints is not None

    @property
    def calibrated(self) -> bool:
        """True once the first enable press fixed the phone to robot frame."""
        return self._calibration is not None

    @property
    def enabled(self) -> bool:
        """True while the enable button is held on a fresh stream."""
        return self._enabled

    def reset(self, joints_rad: tuple[float, ...], gripper_m: float) -> None:
        """Start from the twin's current state; the first target repeats it exactly."""
        joints = np.asarray(joints_rad, dtype=float)[:6]
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("the starting state needs six finite joint angles")
        self._joints = joints
        low, high = self.gripper_bounds
        self._gripper = min(high, max(low, float(gripper_m)))
        self._refresh_end_effector()
        self._anchor = None
        self._enabled = False

    def unready(self) -> None:
        """Forget the starting state: the twin went silent, so restart from its next state."""
        self._joints = None
        self._ee_position = self._ee_approach = None
        self._anchor = None
        self._enabled = False

    def recalibrate(self) -> None:
        """Forget the phone to robot frame; the next enable press captures it again."""
        self._calibration = None
        self._anchor = None
        self._enabled = False

    def _refresh_end_effector(self) -> None:
        """The commanded end-effector pose is the forward kinematics of the last target."""
        assert self._joints is not None
        matrix = self.chain.forward(self._joints, self.lane)
        self._ee_position = np.asarray(matrix[:3, 3], dtype=float)
        self._ee_approach = np.asarray(matrix[:3, 2], dtype=float)

    def target(self) -> tuple[float, ...]:
        """The current seven-value target: six joints, then the gripper."""
        if self._joints is None:
            raise RuntimeError("the mapper has no starting state yet")
        return (*(float(v) for v in self._joints), float(self._gripper))

    def _calibrated_pose(self, sample: PhoneSample) -> tuple[np.ndarray, np.ndarray]:
        """The phone pose in its calibrated frame (rotation only; positions are deltas)."""
        assert self._calibration is not None
        inverse = self._calibration.T
        return inverse @ np.asarray(sample.position_m, dtype=float), inverse @ sample.rotation

    def step(self, sample: PhoneSample | None, now_s: float) -> tuple[float, ...]:
        """Advance one period and return the target to publish."""
        if self._joints is None:
            raise RuntimeError("the mapper has no starting state yet")
        settings = self.settings
        dt = settings.period_s
        self.counters.ticks += 1
        fresh = sample is not None and 0 <= now_s - sample.received_s <= settings.stale_after_s
        if not fresh:
            self.counters.no_fresh_pose_ticks += 1
        if sample is not None and not fresh and self._enabled:
            self.counters.stale_releases += 1
        enable = bool(fresh and sample is not None and sample.enabled)
        if fresh and sample is not None and sample.gripper:
            low, high = self.gripper_bounds
            self._gripper = min(high, max(low, self._gripper
                                          + sample.gripper * settings.gripper_speed_m_s * dt))
        if not enable:
            self._enabled = False
            self._anchor = None
            return self.target()
        assert sample is not None
        if self._calibration is None:
            self._calibration = np.asarray(sample.rotation, dtype=float).copy()
        position, rotation = self._calibrated_pose(sample)
        if not self._enabled or self._anchor is None:
            # Rising edge: latch the commanded pose, not the measured one, so the drive's
            # lag never creeps into the next motion.
            assert self._ee_position is not None and self._ee_approach is not None
            self._anchor = (position, rotation, self._ee_position.copy(),
                            self._ee_approach.copy())
            self._enabled = True
            self.counters.enabled_ticks += 1
            return self.target()
        self.counters.enabled_ticks += 1
        phone_position, phone_rotation, ee_position, ee_approach = self._anchor
        desired = ee_position + self.frame @ (position - phone_position)
        turned = self.frame @ (rotation @ phone_rotation.T) @ self.frame.T
        desired_approach = turned @ ee_approach
        # The box is widened to take in the pose latched at the press, so an arm resting
        # outside it (the folded rest pose) never moves while the phone is still; it can
        # move back in, never further out.
        box_low = np.minimum(self.settings.workspace_min_m, ee_position)
        box_high = np.maximum(self.settings.workspace_max_m, ee_position)
        clamped = np.clip(desired, box_low, box_high)
        if not np.allclose(clamped, desired):
            self.counters.workspace_clamps += 1
        assert self._ee_position is not None and self._ee_approach is not None
        move = clamped - self._ee_position
        limit = settings.linear_speed_m_s * dt
        distance = float(np.linalg.norm(move))
        limited = False
        if distance > limit:
            move *= limit / distance
            limited = True
        goal_position = self._ee_position + move
        goal_approach = rotate_toward(self._ee_approach, desired_approach,
                                      settings.angular_speed_rad_s * dt)
        if not np.allclose(goal_approach, desired_approach / np.linalg.norm(desired_approach)):
            limited = True
        if limited:
            self.counters.speed_limited += 1
        solution = self.chain.solve_ik(
            goal_position, goal_approach, self._joints, self.lane, self.bounds,
            margin_rad=settings.ik_margin_rad, max_iterations=60,
        )
        if solution is None:
            self.counters.ik_holds += 1
            return self.target()
        delta = np.asarray(solution.joints_rad, dtype=float) - self._joints
        cap = settings.joint_speed_rad_s * dt
        largest = float(np.max(np.abs(delta)))
        if largest > cap:
            delta *= cap / largest
            self.counters.joint_capped += 1
        self._joints = self._joints + delta
        self._refresh_end_effector()
        return self.target()

    def status(self) -> dict[str, Any]:
        """Plain facts for the page."""
        return {
            "ready": self.ready, "calibrated": self.calibrated, "enabled": self._enabled,
            "end_effector_m": (None if self._ee_position is None
                               else [round(float(v), 4) for v in self._ee_position]),
            "gripper_m": round(float(self._gripper), 4),
            "counters": vars(self.counters).copy(),
        }


def load_mapper(repository: Path, settings: PhoneTeleopSettings, gripper_type: str,
                *, forward_yaw_rad: float = 0.0) -> PhoneTeleopMapper:
    """Build the mapper from the committed chain and the operator limits."""
    from synria_lerobot.arm_kinematics import KinematicChain
    from synria_lerobot.quality_gates import load_limits

    chain = KinematicChain.load(repository / KINEMATICS_FILE)
    limits = load_limits(repository / LIMITS_FILE)
    if gripper_type not in limits.gripper_limits_m:
        raise ValueError(f"no gripper limits for {gripper_type}")
    return PhoneTeleopMapper(chain, limits.joint_limits_rad, limits.gripper_limits_m[gripper_type],
                             settings, forward_yaw_rad=forward_yaw_rad)


# ---- pose streams ------------------------------------------------------------------------


class ScriptedPoseStream:
    """A deterministic phone for the demo and the tests: no device, no network.

    The enable button is held from 0.5 s; the phone traces a slow 4 cm circle with a gentle
    rise and fall and a small wrist turn, closes the gripper for two seconds of every eight
    and opens it for the next two.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        """Start the script at the first read."""
        self._clock = clock
        self._start: float | None = None
        self._closed = False

    def latest(self) -> PhoneSample | None:
        """The scripted pose at this instant."""
        if self._closed:
            return None
        now = self._clock()
        if self._start is None:
            self._start = now
        t = now - self._start
        phase = 2 * math.pi * t / 8.0
        position = np.array([0.04 * math.sin(phase), 0.04 * (1 - math.cos(phase)),
                             0.02 * math.sin(phase / 2)])
        rotation = rotation_z(0.2 * math.sin(phase))
        cycle = t % 8.0
        gripper = -1 if 2.0 <= cycle < 4.0 else 1 if 4.0 <= cycle < 6.0 else 0
        return PhoneSample(position, rotation, t >= 0.5, gripper, now)

    def status(self) -> dict[str, Any]:
        """The demo is always connected."""
        return {"mode": "demo", "connected": not self._closed, "url": None,
                "hint": "Scripted phone: no device or network is used"}

    def close(self) -> None:
        """Stop producing samples."""
        self._closed = True


def parse_hebi_feedback(feedback: Any, camera_offset: tuple[float, float, float],
                        received_s: float) -> PhoneSample | None:
    """One HEBI Mobile I/O feedback packet as a phone sample, or None without a pose.

    B1 is the enable button, B2 opens and B3 closes the gripper. The ARKit pose is the
    camera's; the camera offset, given in the phone's body frame, is removed so the pose
    is the phone's centre.
    """
    if feedback is None:
        return None
    try:
        module = feedback[0]
    except (IndexError, TypeError):
        return None
    ar_position = getattr(module, "ar_position", None)
    ar_orientation = getattr(module, "ar_orientation", None)
    if ar_position is None or ar_orientation is None:
        return None
    rotation = quaternion_wxyz_to_matrix(ar_orientation)
    position = np.asarray(ar_position, dtype=float).reshape(-1)
    if rotation is None or position.shape != (3,) or not np.isfinite(position).all():
        return None
    buttons: dict[int, int] = {}
    bank = getattr(getattr(module, "io", None), "b", None)
    if bank is not None:
        for channel in (1, 2, 3):
            try:
                if bank.has_int(channel):
                    buttons[channel] = int(bank.get_int(channel))
            except (AttributeError, TypeError, ValueError):
                continue
    gripper = (1 if buttons.get(2) else 0) - (1 if buttons.get(3) else 0)
    return PhoneSample(position - rotation @ np.asarray(camera_offset, dtype=float),
                       rotation, bool(buttons.get(1)), gripper, received_s)


class HebiPoseStream:
    """The iPhone through the HEBI Mobile I/O app, found by HEBI's network lookup.

    The lookup and the feedback reads run on a worker thread, so a phone that is not yet
    open never blocks the console; the page shows what the worker waits for.
    """

    def __init__(
        self, camera_offset: tuple[float, float, float], *,
        group_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic, retry_s: float = 2.0,
    ) -> None:
        """Start the worker; ``group_factory`` replaces the HEBI lookup in tests."""
        self._offset = camera_offset
        self._group_factory = group_factory or _hebi_group
        self._clock = clock
        self._retry_s = retry_s
        self._lock = threading.Lock()
        self._latest: PhoneSample | None = None
        self._state = "Looking for HEBI Mobile I/O on the network"
        self._error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="synria-phone-hebi", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        """Find the app, then read feedback until closed; a lost app is looked for again."""
        while not self._stop.is_set():
            try:
                group = self._group_factory()
            except Exception as error:  # noqa: BLE001
                self._set_state("HEBI lookup failed", str(error))
                self._stop.wait(self._retry_s)
                continue
            if group is None:
                self._set_state("HEBI Mobile I/O not found: open the app on the iPhone on "
                                "the same Wi-Fi", None)
                self._stop.wait(self._retry_s)
                continue
            self._set_state("Connected to HEBI Mobile I/O", None)
            while not self._stop.is_set():
                try:
                    feedback = group.get_next_feedback(timeout_ms=500)
                except TypeError:
                    feedback = group.get_next_feedback()
                except Exception as error:  # noqa: BLE001
                    self._set_state("HEBI feedback failed", str(error))
                    break
                sample = parse_hebi_feedback(feedback, self._offset, self._clock())
                if sample is not None:
                    with self._lock:
                        self._latest = sample

    def _set_state(self, state: str, error: str | None) -> None:
        """Keep the words the page shows."""
        with self._lock:
            self._state, self._error = state, error

    def latest(self) -> PhoneSample | None:
        """The newest sample, however old; the mapper judges staleness."""
        with self._lock:
            return self._latest

    def status(self) -> dict[str, Any]:
        """Connection words for the page."""
        with self._lock:
            return {"mode": "ios", "connected": self._state.startswith("Connected"),
                    "state": self._state, "error": self._error, "url": None,
                    "hint": "Open HEBI Mobile I/O on the iPhone; it is found on the Wi-Fi. "
                            "Hold B1 to move, B2 to open and B3 to close the gripper."}

    def close(self) -> None:
        """Stop the worker."""
        self._stop.set()
        self._thread.join(3.0)


def _hebi_group() -> Any:
    """Look the phone up by its default family and name, as LeRobot does."""
    import hebi  # type: ignore[import-not-found]

    lookup = hebi.Lookup()
    time.sleep(2.0)
    return lookup.get_group_from_names([HEBI_FAMILY], [HEBI_NAME])


def parse_webxr_message(pose: Any, message: dict[str, Any],
                        camera_offset: tuple[float, float, float],
                        received_s: float) -> PhoneSample | None:
    """One ``teleop`` callback as a phone sample: Move enables, A opens, B closes."""
    matrix = np.asarray(pose, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    rotation = matrix[:3, :3]
    gripper = ((1 if message.get("reservedButtonA") else 0)
               - (1 if message.get("reservedButtonB") else 0))
    return PhoneSample(matrix[:3, 3] - rotation @ np.asarray(camera_offset, dtype=float),
                       rotation, bool(message.get("move", False)), gripper, received_s)


def lan_address(*, probe: Callable[[], str] | None = None) -> str:
    """This machine's private IPv4 address on the default route; no packet is sent."""
    if probe is None:
        def probe() -> str:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
                udp.connect(("192.0.2.1", 9))  # TEST-NET-1: routing lookup only
                return str(udp.getsockname()[0])
    value = probe()
    address = ipaddress.IPv4Address(value)
    if address.is_loopback or address.is_unspecified or not address.is_private \
            or address.is_link_local:
        raise ValueError("no private LAN address on the default route; connect the "
                         "workstation to the home network")
    return str(address)


def write_launch_certificate(directory: Path, address: str) -> tuple[Path, Path, str]:
    """A self-signed certificate for this launch and address, owner-readable only.

    Returns the certificate path, the key path and the certificate's SHA-256 fingerprint,
    which the phone shows on its warning page so the operator can compare it.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "synria-phone-teleop")])
    now = _dt.datetime.now(_dt.timezone.utc)
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - _dt.timedelta(minutes=5))
        .not_valid_after(now + _dt.timedelta(days=2))
        .add_extension(x509.SubjectAlternativeName(
            [x509.IPAddress(ipaddress.IPv4Address(address))]), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path, cert_path = directory / "phone-key.pem", directory / "phone-cert.pem"
    for path, data in ((key_path, key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption())),
            (cert_path, certificate.public_bytes(serialization.Encoding.PEM))):
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(handle, data)
        finally:
            os.close(handle)
    fingerprint = hashlib.sha256(
        certificate.public_bytes(serialization.Encoding.DER)).hexdigest()
    return cert_path, key_path, fingerprint


class PairingGate:
    """ASGI wrapper: the page, its assets and its WebSocket need this launch's pairing key.

    The key arrives once as the ``k`` query value of the page URL; the reply sets it as a
    secure, HTTP-only, same-site cookie that the page's asset and WebSocket requests carry.
    Anything without the key gets 403 and never reaches the wrapped application.
    """

    def __init__(self, app: Any, key: str) -> None:
        """Keep the application and the key."""
        if len(key) < 16:
            raise ValueError("the pairing key is too short")
        self.app = app
        self._key = key

    def _query_key(self, scope: dict[str, Any]) -> str:
        """The ``k`` value of the query string, if any."""
        from urllib.parse import parse_qs

        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        return str((query.get("k") or [""])[0])

    def _cookie_key(self, scope: dict[str, Any]) -> str:
        """The pairing cookie, if any."""
        for name, value in scope.get("headers", []):
            if name.lower() == b"cookie":
                for part in value.decode("latin-1").split(";"):
                    label, _, content = part.strip().partition("=")
                    if label == PAIRING_COOKIE:
                        return str(content)
        return ""

    def _matches(self, candidate: str) -> bool:
        """Constant-time comparison."""
        return bool(candidate) and hmac.compare_digest(candidate.encode(), self._key.encode())

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        """Pass a paired request through; refuse anything else."""
        kind = scope.get("type")
        if kind not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        from_query = self._matches(self._query_key(scope))
        if from_query or self._matches(self._cookie_key(scope)):
            if from_query and kind == "http":
                cookie = (f"{PAIRING_COOKIE}={self._key}; Path=/; Secure; HttpOnly; "
                          "SameSite=Strict").encode()

                async def send_with_cookie(event: dict[str, Any]) -> None:
                    if event.get("type") == "http.response.start":
                        event = {**event, "headers": [*event.get("headers", []),
                                                      (b"set-cookie", cookie)]}
                    await send(event)

                await self.app(scope, receive, send_with_cookie)
                return
            await self.app(scope, receive, send)
            return
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body",
                    "body": b"Open the link the console printed; it carries the pairing key."})


class WebXRPoseStream:
    """The Android phone through the ``teleop`` package's WebXR page, hardened.

    The package's own ``Teleop.run`` binds every interface with the certificate shipped in
    the package; here its FastAPI application is served instead on the LAN address only,
    with a per-launch certificate and behind :class:`PairingGate`.
    """

    def __init__(
        self, camera_offset: tuple[float, float, float], certificate_dir: Path, *,
        address: str | None = None, port: int = ANDROID_PORT,
        teleop_factory: Callable[..., Any] | None = None,
        serve: Callable[[Any, str, int, Path, Path], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start the server; the factories replace ``teleop`` and ``uvicorn`` in tests."""
        self._offset = camera_offset
        self._clock = clock
        self._lock = threading.Lock()
        self._latest: PhoneSample | None = None
        self._messages = 0
        self.address = address or lan_address()
        self.port = int(port)
        self.key = secrets.token_urlsafe(24)
        cert, key, self.fingerprint = write_launch_certificate(certificate_dir, self.address)
        factory = teleop_factory or _teleop_class()
        self._teleop = factory(host=self.address, port=self.port)
        self._teleop.subscribe(self._on_pose)
        application = getattr(self._teleop, "_Teleop__app", None) or getattr(
            self._teleop, "app", None)
        if application is None:
            raise RuntimeError("the teleop package layout changed: no application to serve")
        self._server = (serve or _serve_uvicorn)(PairingGate(application, self.key),
                                                 self.address, self.port, cert, key)

    @property
    def url(self) -> str:
        """The link to open in the phone's browser, pairing key included."""
        return f"https://{self.address}:{self.port}/?k={self.key}"

    def _on_pose(self, pose: Any, message: dict[str, Any]) -> None:
        """Keep the newest pose, stamped on arrival."""
        sample = parse_webxr_message(pose, message or {}, self._offset, self._clock())
        if sample is not None:
            with self._lock:
                self._latest = sample
                self._messages += 1

    def latest(self) -> PhoneSample | None:
        """The newest sample, however old; the mapper judges staleness."""
        with self._lock:
            return self._latest

    def status(self) -> dict[str, Any]:
        """The link and whether poses arrive."""
        with self._lock:
            messages = self._messages
        return {"mode": "android", "connected": messages > 0, "url": self.url,
                "certificate_sha256": self.fingerprint, "messages": messages,
                "hint": "Open the link in Chrome on the phone, accept the certificate "
                        "warning, tap Start. Hold Move to move, A to open and B to close "
                        "the gripper."}

    def close(self) -> None:
        """Stop the server so the port is free for the next launch."""
        stop = getattr(self._server, "stop", None)
        if callable(stop):
            stop()


def _teleop_class() -> Callable[..., Any]:
    """The ``teleop`` package's Teleop class, imported only when Android is used."""
    try:
        from teleop import Teleop  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("Android phone teleop needs the phone extra: "
                           "pip install 'lerobot[phone]'") from error
    return Teleop  # type: ignore[no-any-return]


class _UvicornHandle:
    """A uvicorn server on its own thread that ``stop`` really stops."""

    def __init__(self, server: Any, thread: threading.Thread) -> None:
        """Keep the server and its thread."""
        self._server, self._thread = server, thread

    def stop(self) -> None:
        """Ask uvicorn to exit and wait for the port to be released."""
        self._server.should_exit = True
        self._thread.join(5.0)


def _serve_uvicorn(app: Any, address: str, port: int, cert: Path, key: Path) -> _UvicornHandle:
    """Serve the gated application over TLS on the LAN address only."""
    import uvicorn  # type: ignore[import-not-found]

    config = uvicorn.Config(app, host=address, port=port, ssl_certfile=str(cert),
                            ssl_keyfile=str(key), log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="synria-phone-webxr", daemon=True)
    thread.start()
    return _UvicornHandle(server, thread)


# ---- demo and simulation sinks -----------------------------------------------------------


class LatestTargetSink:
    """In-process sink for the demo: keeps the newest target and reads it back as states.

    ``leader()`` reads the target as the leader-type action, stamped when it was offered;
    ``follower()`` reads it as the arm state, stamped now, as a perfect drive would report.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic,
                 start: tuple[float, ...] | None = None) -> None:
        """Optionally hold a first target so readers have a value from the start."""
        self._clock = clock
        self._lock = threading.Lock()
        self._latest: tuple[tuple[float, ...], float] | None = (
            (tuple(start), clock()) if start is not None else None)
        self.sent = 0

    def offer(self, action: tuple[float, ...]) -> None:
        """Keep a finite seven-value target."""
        values = tuple(float(v) for v in action)
        if len(values) != 7 or not all(math.isfinite(v) for v in values):
            raise ValueError("a target needs seven finite values")
        with self._lock:
            self._latest = (values, self._clock())
            self.sent += 1

    def _read(self, stamp_now: bool) -> Any:
        """The newest target as a :class:`PhysicalState`."""
        from synria_lerobot.physical_contract import PhysicalState

        with self._lock:
            latest = self._latest
        if latest is None:
            raise RuntimeError("no phone target has been published yet")
        values, offered = latest
        stamp = self._clock() if stamp_now else offered
        return PhysicalState(joint_positions_rad=values[:6], gripper_m=values[6],
                             monotonic_timestamp_s=stamp, ros_header_stamp_s=stamp,
                             ros_arrival_stamp_s=stamp)

    def leader(self) -> _SinkReader:
        """A state source reading targets as the action."""
        return _SinkReader(self, stamp_now=False)

    def follower(self) -> _SinkReader:
        """A state source reading targets as the arm state."""
        return _SinkReader(self, stamp_now=True)

    def close(self) -> None:
        """Nothing to release."""


class _SinkReader:
    """A state-source view of :class:`LatestTargetSink`."""

    def __init__(self, sink: LatestTargetSink, *, stamp_now: bool) -> None:
        """Keep the sink and the stamping rule."""
        self._sink, self._stamp_now = sink, stamp_now

    def read(self) -> Any:
        """The newest target as a state."""
        return self._sink._read(self._stamp_now)

    def close(self) -> None:
        """The sink outlives its readers."""


class FixedStateReader:
    """A starting state for the demo, where no twin exists to read one from."""

    def __init__(self, joints_rad: tuple[float, ...], gripper_m: float) -> None:
        """Keep the state."""
        self._joints, self._gripper = tuple(joints_rad), float(gripper_m)

    def read(self) -> Any:
        """The fixed state, stamped now."""
        from synria_lerobot.physical_contract import PhysicalState

        now = time.monotonic()
        return PhysicalState(joint_positions_rad=self._joints, gripper_m=self._gripper,
                             monotonic_timestamp_s=now, ros_header_stamp_s=now,
                             ros_arrival_stamp_s=now)

    def close(self) -> None:
        """Nothing to release."""


DEMO_RATE_HZ = 60.0
"""Target rate of the scripted-phone demo, whose cameras and gates are the synthetic demo's."""
DEMO_START_JOINTS_DEG = (-0.3, 27.8, -10.8, 6.0, -23.1, -5.8)
"""Demo starting pose: a joint state from a recorded simulation cup take, every joint inside its
limits and the gripper centre inside the workspace box (a test checks both)."""


class SimTargetPublisher:
    """The sim-only target topic, refused when another node already publishes on it.

    Two publishers on the topic the scene mirrors would fight over the twin (a policy
    trial left running, a second console), so the bridge refuses to start instead.
    """

    def __init__(self, *, publisher_factory: Callable[[], Any] | None = None,
                 discovery_s: float = 1.5, sleep: Callable[[float], None] = time.sleep) -> None:
        """Create the publisher, wait for discovery, then count publishers on the topic."""
        if publisher_factory is None:
            from synria_lerobot.sim_policy_runner import RosSimPublisher

            def publisher_factory() -> Any:
                return RosSimPublisher(node_name="synria_phone_teleop")
        self._publisher = publisher_factory()
        sleep(discovery_s)
        count = self._publisher.publisher_count()
        if count > 1:
            self._publisher.close()
            raise RuntimeError(
                f"{count - 1} other publisher(s) already drive {self._publisher.target_topic}; "
                "stop the policy trial or other console first")
        self.topic = self._publisher.target_topic

    def offer(self, action: tuple[float, ...]) -> None:
        """Publish one target."""
        self._publisher.offer(action)

    def close(self) -> None:
        """Release the publisher."""
        self._publisher.close()


class PhoneBridge:
    """The loop: read the phone, map it, offer the target, at the settings' rate."""

    def __init__(
        self, stream: PoseStream, mapper: PhoneTeleopMapper, sink: TargetSink,
        start_state: JointStateReader, *, phone_mode: str, phone_model: str,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep, run_thread: bool = True,
    ) -> None:
        """Keep the parts; the worker starts unless ``run_thread`` is False (tests tick it)."""
        if phone_mode not in PHONE_MODES:
            raise ValueError(f"phone mode must be one of {', '.join(PHONE_MODES)}")
        self.stream, self.mapper, self.sink = stream, mapper, sink
        self.phone_mode, self.phone_model = phone_mode, phone_model
        self._start_state = start_state
        self._clock, self._sleep = clock, sleep
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.error: str | None = None
        self.published = 0
        self._thread: threading.Thread | None = None
        if run_thread:
            self._thread = threading.Thread(target=self._run, name="synria-phone-bridge",
                                            daemon=True)
            self._thread.start()

    def tick(self) -> tuple[float, ...] | None:
        """One period: follow the twin's liveness, then map and publish.

        The twin's state is read every tick. While it is silent (Isaac stopped or
        restarting) nothing is published and the mapper forgets its start, so after a
        restart the first target is the twin's new state, never the old target.
        """
        try:
            state = self._start_state.read()
        except Exception as error:  # noqa: BLE001
            if self.mapper.ready:
                with self._lock:
                    self.mapper.unready()
            self.error = f"Waiting for the twin's joint state: {error}"
            return None
        if not self.mapper.ready:
            with self._lock:
                self.mapper.reset(tuple(state.joint_positions_rad), float(state.gripper_m))
            self.error = None
        with self._lock:
            target = self.mapper.step(self.stream.latest(), self._clock())
        self.sink.offer(target)
        self.published += 1
        return target

    def _run(self) -> None:
        """Tick at the configured period until closed."""
        period = self.mapper.settings.period_s
        next_tick = self._clock()
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as error:  # noqa: BLE001
                self.error = str(error)
            next_tick += period
            delay = next_tick - self._clock()
            if delay < -period:
                next_tick = self._clock()
                delay = 0.0
            if delay > 0:
                self._stop.wait(delay)

    def recalibrate(self) -> dict[str, Any]:
        """Forget the phone to robot frame; the next enable press captures it again."""
        with self._lock:
            self.mapper.recalibrate()
        return self.status()

    def counters_snapshot(self) -> dict[str, int]:
        """The mapper's counters; the recorder saves their change over each take."""
        with self._lock:
            return {**vars(self.mapper.counters), "published": self.published}

    def provenance(self) -> dict[str, Any]:
        """What each take records about its input: source, phone system, model and rules."""
        settings = self.mapper.settings
        return {
            "input_source": INPUT_PHONE, "phone_os": self.phone_mode,
            "phone_model": self.phone_model,
            "camera_offset_m": (list(settings.camera_offsets_m.get(self.phone_model, ()))
                                if self.phone_mode != "demo" else None),
            "settings_version": settings.version, "target_rate_hz": settings.rate_hz,
            "workspace_box_m": {"min": list(settings.workspace_min_m),
                                "max": list(settings.workspace_max_m)},
            "linear_speed_m_s": settings.linear_speed_m_s,
            "angular_speed_deg_s": round(math.degrees(settings.angular_speed_rad_s), 6),
            "joint_speed_deg_s": round(math.degrees(settings.joint_speed_rad_s), 6),
            "stale_after_s": settings.stale_after_s,
            "target_topic": getattr(self.sink, "topic", None),
        }

    def status(self) -> dict[str, Any]:
        """Stream, mapper and loop facts for the page."""
        sample = self.stream.latest()
        age = None if sample is None else round(self._clock() - sample.received_s, 3)
        return {"phone_os": self.phone_mode, "phone_model": self.phone_model,
                "stream": self.stream.status(), "pose_age_s": age,
                "mapper": self.mapper.status(), "published": self.published,
                "error": self.error}

    def close(self) -> None:
        """Stop the loop, then release the stream, the sink and the state reader."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(3.0)
        for release in (self.stream.close, self.sink.close, self._start_state.close):
            try:
                release()
            except Exception:  # noqa: BLE001
                pass
