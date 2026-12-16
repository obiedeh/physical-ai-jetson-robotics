"""Episode recording interface for the Synria LeRobot track.

Provides the legacy simulation recorder plus an isolated physical recorder.
The physical path consumes state and image interfaces, never publishes robot
commands, and imports ROS, OpenCV, and the external dataset library lazily.

Usage::

    from synria_lerobot.recorder import EpisodeRecorder, RecordingSession

    recorder = EpisodeRecorder(zone="left", game="chess")
    episode = recorder.record(n_steps=60)

    session = RecordingSession(n_episodes=4, zones=("left", "right"))
    dataset = session.record_all()
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

from edge_ai.camera_inference import CameraInferenceLoop, MockFrameSource
from synria_lerobot.dataset import SynriaEpisodeDataset, generate_synthetic_episode
from synria_lerobot.physical_contract import (
    DEFAULT_COMMAND_TOPICS,
    GOAL_KEY,
    STATE_SOURCE_KINDS,
    ImageFrame,
    PhysicalDatasetContract,
    PhysicalFrame,
    PhysicalState,
    StateRateMeasurement,
    StateSourceProvenance,
    action_timing_metadata,
    guarded_command_topics,
    require_absolute_topic,
)
from synria_lerobot.physical_contract import (
    ActionSource as ActionSourceKind,
)
from synria_lerobot.recording_transaction import RecordingRecoveryError, RecordingTransaction
from synria_lerobot.schema import (
    DEFAULT_FPS,
    DEFAULT_ROBOT_ID,
    VALID_GAMES,
    VALID_STAGING_ZONES,
    VALID_TASK_VARIANTS,
    Episode,
)
from synria_lerobot.task_registry import (
    SIMULATION,
    SYNTHETIC_DEMO,
    TASK_IDS,
    TASK_METADATA_KEYS,
    TaskDefinition,
    library_snapshot_fields,
    recording_purpose,
    select_recording_task,
)


class StateSource(Protocol):
    """Read the newest follower state without commanding either arm."""

    def read(self) -> PhysicalState:
        """Return the latest state with its original arrival and header timestamps."""
        ...

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        ...


@dataclass(frozen=True)
class ActionSample:
    """Carry an absolute action and its original source-clock evidence."""
    values: tuple[float, ...]
    monotonic_timestamp_s: float
    ros_header_stamp_s: float | None = None
    ros_arrival_stamp_s: float | None = None


class ActionSource(Protocol):
    """Provide leader actions or identify next-state action derivation."""

    kind: ActionSourceKind

    def read(self, follower_state: PhysicalState) -> ActionSample | None:
        """Read the latest sample or defer action assignment to episode finalization."""
        ...

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        ...


class FrameSource(Protocol):
    """Read camera frames without opening devices during module import."""

    def read(self) -> ImageFrame:
        """Return the latest camera sample with its source identity and capture timestamp."""
        ...

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        ...


@dataclass(frozen=True)
class GoalSample:
    """The goal channels' world positions, three values per channel, and their oldest stamp."""

    values: tuple[float, ...]
    monotonic_timestamp_s: float


class GoalSource(Protocol):
    """Read the goal channels a contract declares; required exactly when it declares any."""

    def read(self) -> GoalSample:
        """Return the latest positions of every declared channel, in contract order."""
        ...

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        ...


class RosGoalSource:
    """One PoseStamped subscriber per goal channel, read together as one goal sample.

    ``topics`` maps each declared channel name, in contract order, to the absolute topic
    that publishes its world pose; every channel must have one. Simulation lane today;
    on hardware the same protocol is served by a perception adapter.
    """

    def __init__(self, channels: tuple[str, ...], topics: dict[str, str], *,
                 node_prefix: str = "synria_goal", timeout_s: float = 1.0) -> None:
        """Open one pose subscriber per channel; close every opened one on failure."""
        from synria_lerobot.sim_policy_runner import RosPoseSource

        missing = [name for name in channels if name not in topics]
        if missing:
            raise ValueError(f"goal channels without a topic: {missing}")
        self.channels = tuple(channels)
        self._sources: list[Any] = []
        try:
            for name in self.channels:
                self._sources.append(RosPoseSource(
                    topics[name], node_name=f"{node_prefix}_{name}", timeout_s=timeout_s,
                ))
        except BaseException:
            _close_all(*(source.close for source in self._sources))
            raise

    def read(self) -> GoalSample:
        """The newest position of every channel; the sample's stamp is the oldest of them."""
        poses = [source.read() for source in self._sources]
        values = tuple(float(v) for pose in poses for v in pose.position_m)
        return GoalSample(values, min(pose.monotonic_timestamp_s for pose in poses))

    def close(self) -> None:
        """Close every channel's subscriber."""
        _close_all(*(source.close for source in self._sources))


class DatasetWriter(Protocol):
    """Persist one labeled episode and its final front-camera still."""

    @property
    def next_episode_index(self) -> int:
        """Return the persistent episode index without advancing it."""
        ...

    recovery_blocked: bool

    def write_episode(self, episode: RecordedPhysicalEpisode) -> None:
        """Append an episode atomically, preserving recoverable failures for retry."""
        ...

    def finalize(self) -> None:
        """Close dataset resources without discarding unresolved recovery evidence."""
        ...

    def save_final_still(
        self, episode_index: int, frame: ImageFrame
    ) -> Path:
        """Persist accepted native front pixels under their source timestamp."""
        ...


class RecorderState(str, Enum):
    """Represent the legal pending-capture lifecycle states."""
    IDLE = "idle"
    RECORDING = "recording"
    STOPPED = "stopped"


class OperatorLabel(str, Enum):
    """Preserve operator observation without inferring object success."""
    SUCCESS = "success"
    FAILURE = "failure"


def _discard_result(action: Callable[[], object]) -> Callable[[], None]:
    """Adapt a cleanup call whose return value carries no meaning into a plain callback."""
    def run() -> None:
        """Run the wrapped cleanup and drop its return value."""
        action()
    return run


def _close_all(*callbacks: Callable[[], None]) -> None:
    """Attempt every cleanup without hiding an exception already being handled."""
    active_error = sys.exc_info()[1]
    failures: list[BaseException] = []
    for callback in callbacks:
        try:
            callback()
        except BaseException as error:
            failures.append(error)
    if failures:
        if active_error is None:
            raise RuntimeError(f"session cleanup failed: {failures[0]}") from failures[0]
        for cleanup_error in failures:
            print(f"Session cleanup also failed: {cleanup_error}", file=sys.stderr)


@dataclass(frozen=True)
class PhysicalRecorderConfig:
    """Bind a dataset to immutable capture, task and source settings."""
    dataset_path: Path
    repo_id: str
    contract: PhysicalDatasetContract
    fps: float = 30.0
    image_width: int = 224
    image_height: int = 224
    smoke: bool = False
    state_rate_measurement: StateRateMeasurement | None = None
    state_source_provenance: StateSourceProvenance | None = None
    # What drove the action: None for the leader arm, else a JSON-safe record such as the
    # phone teleop provenance (input source, phone system and model, mapping rules).
    input_provenance: dict[str, Any] | None = None
    # Live counters of the input (the phone bridge): read when a take starts and stops,
    # and the difference saved with the take. Not configuration, so never compared.
    input_monitor: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Validate declared configuration before any recording operation."""
        if self.input_provenance is not None and not isinstance(
                self.input_provenance.get("input_source"), str):
            raise ValueError("input provenance must name its input source")
        action_timing_metadata(
            self.contract.action_source, self.contract.action_lookahead_steps, self.fps
        )
        if any(type(value) is not int or value <= 0 for value in (
            self.image_width, self.image_height
        )):
            raise ValueError("image width and height must be positive integers")
        if recording_purpose(self.smoke, self.contract.recording_purpose) != (
            self.contract.recording_purpose
        ):
            raise ValueError("smoke flag differs from the dataset recording purpose")
        if not self.repo_id.strip():
            raise ValueError("repo_id is required")

    @property
    def min_episode_s(self) -> float:
        """Return the minimum duration bound to the task and purpose."""
        return self.contract.min_episode_s

    @property
    def max_episode_s(self) -> float:
        """Return the maximum duration bound to the task and purpose."""
        return self.contract.max_episode_s

    @property
    def hard_cap_s(self) -> float:
        """Use the task maximum as the mandatory capture deadline."""
        return self.max_episode_s

    @property
    def task(self) -> str:
        """Return the immutable instruction recorded with every dataset row."""
        return self.contract.task_text

    def require_outside_repository(self, repository_root: Path) -> None:
        """Reject repository output roots before creating any dataset files."""
        root = repository_root.resolve()
        output = self.dataset_path.resolve()
        if output == root or root in output.parents:
            raise ValueError("physical datasets must be written outside the git tree")


@dataclass
class RecordedPhysicalEpisode:
    """Retain labeled observations and source evidence until transaction commit."""
    episode_index: int
    frames: list[PhysicalFrame]
    started_monotonic_s: float
    ended_monotonic_s: float
    operator_label: OperatorLabel
    action_source: ActionSourceKind
    contract_version: str
    gripper_type: str
    final_still_path: Path | None = None
    smoke: bool = False
    action_lookahead_steps: int = 1
    state_rate_measurement: StateRateMeasurement | None = None
    state_source_provenance: StateSourceProvenance | None = None
    final_front_still: ImageFrame | None = None
    task_definition: TaskDefinition = field(kw_only=True)
    declared_recording_purpose: str | None = field(default=None, kw_only=True)
    input_provenance: dict[str, Any] | None = field(default=None, kw_only=True)
    input_stats: dict[str, Any] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate declared configuration before any recording operation."""
        self.task_definition.recording_window(self.recording_purpose)

    @property
    def input_source(self) -> str:
        """What drove the action: the leader arm unless input provenance names another."""
        return input_source_of(self.input_provenance)

    @property
    def recording_purpose(self) -> str:
        """Resolve the declared purpose while preserving smoke validation."""
        return recording_purpose(self.smoke, self.declared_recording_purpose)

    @property
    def min_episode_s(self) -> float:
        """Return the minimum duration bound to the task and purpose."""
        return self.task_definition.recording_window(self.recording_purpose)["min_episode_s"]

    @property
    def max_episode_s(self) -> float:
        """Return the maximum duration bound to the task and purpose."""
        return self.task_definition.recording_window(self.recording_purpose)["max_episode_s"]

    @property
    def duration_s(self) -> float:
        """Return elapsed time between monotonic capture boundaries."""
        return self.ended_monotonic_s - self.started_monotonic_s

    @property
    def achieved_sample_rate_hz(self) -> float:
        """Compute observed inter-sample rate rather than requested rate."""
        samples = [frame.sample_monotonic_timestamp_s for frame in self.frames]
        if len(samples) < 2 or any(value is None for value in samples):
            return 0.0
        start, end = samples[0], samples[-1]
        assert start is not None and end is not None
        return (len(samples) - 1) / (end - start) if end > start else 0.0


@dataclass
class PhysicalSessionResult:
    """Report process outcomes without retaining historical image buffers."""
    saved_episode_count: int = 0
    discarded_episode_count: int = 0
    failed_save_count: int = 0
    last_episode_index: int | None = None
    smoke: bool = False
    last_achieved_sample_rate_hz: float | None = None


@dataclass(frozen=True)
class _PendingFrame:
    """Hold an unsaved observation until action lookahead can be resolved."""
    state: PhysicalState
    action: ActionSample | None
    wrist: ImageFrame
    front: ImageFrame
    sample_monotonic_s: float
    goal: tuple[float, ...] | None = None


def input_source_of(provenance: dict[str, Any] | None) -> str:
    """The input source a take records: the leader arm when no other input is named."""
    if provenance is None:
        return "leader_arm"
    return str(provenance["input_source"])


class NextStateActionSource:
    """Defer proxy actions until the complete follower episode is available."""
    kind = ActionSourceKind.NEXT_STATE

    def read(self, follower_state: PhysicalState) -> None:
        """Read the latest sample or defer action assignment to episode finalization."""
        del follower_state
        return None

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        return None


class LeaderActionSource:
    """Read leader states without inserting any command path."""
    kind = ActionSourceKind.LEADER

    def __init__(self, leader_state_source: StateSource) -> None:
        """Initialize owned resources and lifecycle state for safe recording."""
        self._source = leader_state_source

    def read(self, follower_state: PhysicalState) -> ActionSample:
        """Read the latest sample or defer action assignment to episode finalization."""
        del follower_state
        leader = self._source.read()
        return ActionSample(
            values=(*leader.joint_positions_rad, leader.gripper_m),
            monotonic_timestamp_s=leader.monotonic_timestamp_s,
            ros_header_stamp_s=leader.ros_header_stamp_s,
            ros_arrival_stamp_s=leader.ros_arrival_stamp_s,
        )

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        self._source.close()


_Sample = TypeVar("_Sample")


class _LatestSource(Generic[_Sample]):
    """A bounded latest-only cache whose worker failure is never hidden."""

    def __init__(self, *, timeout_s: float) -> None:
        """Initialize owned resources and lifecycle state for safe recording."""
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("source timeout must be positive and finite")
        self._timeout_s = timeout_s
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._latest: _Sample | None = None
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._received_count = 0

    def _store(self, sample: _Sample) -> None:
        """Replace the latest sample and preserve callback-arrival evidence."""
        with self._lock:
            self._latest = sample
            self._received_count += 1
        self._ready.set()

    def _start_worker(self, target: Callable[[], None], name: str) -> None:
        """Start an owned worker whose failures wake readers and remain visible."""
        def run() -> None:
            """Surface background worker failures to blocked source readers."""
            try:
                target()
            except BaseException as error:
                with self._lock:
                    self._error = error
                self._ready.set()

        self._thread = threading.Thread(target=run, name=name, daemon=True)
        self._thread.start()

    def _read_latest(self) -> _Sample:
        """Read newest cached data or report closure, worker or startup failure."""
        if self._closed:
            raise RuntimeError("source is closed")
        self._ready.wait(self._timeout_s)
        with self._lock:
            if self._error is not None:
                raise RuntimeError(f"background source failed: {self._error}") from self._error
            if self._latest is None:
                raise RuntimeError("no source sample has been received")
            return self._latest

    def _join(self, timeout_s: float | None = None) -> None:
        """Bound worker shutdown and retain resources when the worker cannot stop."""
        if self._thread is not None:
            self._thread.join(self._timeout_s if timeout_s is None else timeout_s)
            if self._thread.is_alive():
                raise RuntimeError("background source did not stop; resources retained")


class RosJointStateSource(_LatestSource[PhysicalState]):
    """Owned-context, depth-one subscriber; no command publisher is created."""

    def __init__(
        self, topic: str, *, node_name: str, state_has_velocity: bool = False,
        timeout_s: float = 1.0, first_sample_timeout_s: float = 10.0,
    ) -> None:
        """Allow initial discovery without relaxing subsequent source timeouts."""
        if (isinstance(first_sample_timeout_s, bool)
                or not math.isfinite(first_sample_timeout_s) or first_sample_timeout_s <= 0):
            raise ValueError("first sample timeout must be positive and finite")
        super().__init__(timeout_s=timeout_s)
        self._first_sample_timeout_s = first_sample_timeout_s
        self._topic = topic
        self._rate_window_start: float | None = None
        self._rate_window_count = 0
        self._rate_window_last = 0.0
        self._rate_window_max_gap = 0.0
        try:
            import rclpy  # type: ignore[import-not-found]
            from rclpy.context import Context  # type: ignore[import-not-found]
            from rclpy.executors import (  # type: ignore[import-not-found]
                ExternalShutdownException,
                SingleThreadedExecutor,
            )
            from sensor_msgs.msg import JointState  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional ROS dependency
            raise RuntimeError("ROS 2 state dependencies are unavailable") from exc
        self._rclpy = rclpy
        self._context = Context()
        with ExitStack() as startup:
            rclpy.init(context=self._context)
            startup.callback(_close_all, lambda: rclpy.shutdown(context=self._context))
            self._node = rclpy.create_node(node_name, context=self._context)
            startup.callback(_close_all, self._node.destroy_node)
            self._executor = SingleThreadedExecutor(context=self._context)
            startup.callback(_close_all, _discard_result(
                lambda: self._executor.shutdown(timeout_sec=self._timeout_s)
            ))

            def on_state(message: Any) -> None:
                """Cache the newest state with host arrival and ROS timestamps."""
                arrived = time.monotonic()
                ros_arrival = self._node.get_clock().now().nanoseconds / 1_000_000_000
                values = dict(zip(message.name, message.position, strict=True))
                velocities = None
                if state_has_velocity:
                    if len(message.velocity) != len(message.name):
                        raise ValueError("physical contract requires six reported joint velocities")
                    by_name = dict(zip(message.name, message.velocity, strict=True))
                    velocities = tuple(float(by_name[f"Joint{i}"]) for i in range(1, 7))
                stamp = float(message.header.stamp.sec) + float(
                    message.header.stamp.nanosec
                ) / 1_000_000_000
                self._store(PhysicalState(
                    joint_positions_rad=tuple(float(values[f"Joint{i}"]) for i in range(1, 7)),
                    gripper_m=float(values["Gripper"]), monotonic_timestamp_s=arrived,
                    ros_header_stamp_s=stamp, joint_velocities_rad_s=velocities,
                    ros_arrival_stamp_s=ros_arrival,
                ))

            self._subscription = self._node.create_subscription(JointState, topic, on_state, 1)
            startup.callback(_close_all, _discard_result(
                lambda: self._node.destroy_subscription(self._subscription)
            ))
            self._executor.add_node(self._node)

            def spin() -> None:
                """Run callbacks until owned shutdown and surface unexpected stops."""
                try:
                    self._executor.spin()
                    if not self._stop.is_set():
                        raise RuntimeError("ROS executor stopped unexpectedly")
                except ExternalShutdownException:
                    if not self._stop.is_set():
                        raise

            self._start_worker(spin, node_name)
            startup.pop_all()

    def read(self) -> PhysicalState:
        """Wait for discovery only before the first message, then use the normal cache."""
        with self._lock:
            awaiting_first = not self._received_count and self._error is None and not self._closed
        if awaiting_first:
            self._ready.wait(self._first_sample_timeout_s)
            with self._lock:
                if self._latest is None and self._error is None and not self._closed:
                    raise RuntimeError(
                        f"No state sample received on {self._topic} after waiting "
                        f"{self._first_sample_timeout_s:g} s; check that the state source "
                        "is running and that this terminal uses the same ROS domain."
                    )
        return self._read_latest()

    def require_no_command_publishers(self, topics: tuple[str, ...]) -> None:
        """Refuse observed command publishers; this graph snapshot is not an interlock."""
        topics = guarded_command_topics(topics)
        with self._lock:
            if self._closed or self._error is not None:
                raise RuntimeError("cannot check command graph: state source failed or closed")
        offending = []
        for topic in topics:
            try:
                count = self._node.count_publishers(topic)
            except Exception as error:
                raise RuntimeError(f"command publisher graph query failed for {topic}") from error
            if type(count) is not int or count < 0:
                raise RuntimeError(f"invalid command publisher count for {topic}: {count!r}")
            if count:
                offending.append(f"{topic} ({count})")
        if offending:
            raise RuntimeError("recording refused: command publishers on " + ", ".join(offending))
        with self._lock:
            if self._closed or self._error is not None:
                raise RuntimeError("state source failed or closed during command graph check")

    def _store(self, sample: PhysicalState) -> None:
        """Replace the latest sample and preserve callback-arrival evidence."""
        with self._lock:
            self._latest = sample
            self._received_count += 1
            stamp = sample.monotonic_timestamp_s
            if self._rate_window_start is not None and stamp >= self._rate_window_start:
                self._rate_window_count += 1
                self._rate_window_max_gap = max(
                    self._rate_window_max_gap, stamp - self._rate_window_last
                )
                self._rate_window_last = stamp
        self._ready.set()

    def measure_rate(
        self, *, clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep, max_age_s: float = 0.2,
    ) -> StateRateMeasurement:
        """Count distinct callbacks over a full two-second window; never count reads."""
        if isinstance(max_age_s, bool) or not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("source age threshold must be positive and finite")
        initial = self.read()
        with self._lock:
            started = clock()
            self._rate_window_start = started
            self._rate_window_count = 0
            self._rate_window_last = started
            self._rate_window_max_gap = 0.0
        try:
            state = initial
            while True:
                now = clock()
                arrival = state.ros_arrival_stamp_s
                if not 0 <= now - state.monotonic_timestamp_s <= max_age_s:
                    raise RuntimeError("joint state source is stale during rate measurement")
                if arrival is None or not -0.02 <= arrival - state.ros_header_stamp_s <= max_age_s:
                    raise RuntimeError("joint state ROS header is stale during rate measurement")
                if now - started >= 2.0:
                    break
                sleep(min(0.01, started + 2.0 - now))
                state = self.read()
            with self._lock:
                ended = clock()
                if self._error is not None:
                    raise RuntimeError(f"background source failed: {self._error}") from self._error
                count = self._rate_window_count
                max_gap = max(self._rate_window_max_gap, ended - self._rate_window_last)
            if count == 0 or max_gap > max_age_s:
                raise RuntimeError("joint state callback stream has a stale gap")
            return StateRateMeasurement(
                rate_hz=count / (ended - started), message_count=count,
                duration_s=ended - started, started_monotonic_s=started,
                ended_monotonic_s=ended, max_callback_gap_s=max_gap,
            )
        finally:
            with self._lock:
                self._rate_window_start = None

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        if self._closed:
            return
        self._stop.set()
        started = time.monotonic()
        shutdown_error: BaseException | None = None
        try:
            self._executor.shutdown(timeout_sec=self._timeout_s)
        except BaseException as error:
            shutdown_error = error
        self._join(max(0.0, self._timeout_s - (time.monotonic() - started)))
        self._closed = True
        _close_all(
            lambda: self._executor.remove_node(self._node),
            _discard_result(lambda: self._node.destroy_subscription(self._subscription)),
            self._node.destroy_node,
            lambda: self._rclpy.shutdown(context=self._context),
        )
        if shutdown_error is not None:
            raise RuntimeError("ROS executor shutdown failed") from shutdown_error


class OpenCVFrameSource(_LatestSource[ImageFrame]):
    """Lazy camera adapter that requires a stable by-id device path."""

    def __init__(
        self, device_path: str, *, width: int = 224, height: int = 224, timeout_s: float = 1.0
    ) -> None:
        """Initialize owned resources and lifecycle state for safe recording."""
        super().__init__(timeout_s=timeout_s)
        if not device_path.startswith("/dev/v4l/by-id/"):
            raise ValueError("camera source must use a stable /dev/v4l/by-id path")
        if any(type(value) is not int or value <= 0 for value in (width, height)):
            raise ValueError("image width and height must be positive integers")
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on vision extra
            raise RuntimeError("OpenCV is unavailable") from exc
        self._cv2 = cv2
        self._device_path = device_path
        self._stored_resolution = (width, height)
        self._capture = cv2.VideoCapture(device_path)
        try:
            if not self._capture.isOpened():
                raise RuntimeError(f"cannot open camera source {device_path}")
            self._start_worker(self._grab, "synria-camera-grabber")
        except BaseException:
            _close_all(self._capture.release)
            raise

    def _grab(self) -> None:
        """Convert and resize images before publishing one latest sample."""
        while not self._stop.is_set():
            ok, frame = self._capture.read()
            arrived = time.monotonic()
            if not ok:
                if self._stop.is_set():
                    return
                raise RuntimeError("camera frame read failed")
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                raise ValueError("camera must deliver a three-channel BGR image")
            native_resolution = (int(frame.shape[1]), int(frame.shape[0]))
            # Own the native pixels even if a capture backend reuses its input buffer.
            rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB).copy()
            rgb.setflags(write=False)
            stored = self._cv2.resize(
                rgb, self._stored_resolution, interpolation=self._cv2.INTER_AREA
            )
            self._store(ImageFrame(
                data=stored, monotonic_timestamp_s=arrived,
                native_resolution=native_resolution, source_id=self._device_path,
                native_data=rgb,
            ))

    def read(self) -> ImageFrame:
        """Read the latest sample or defer action assignment to episode finalization."""
        return self._read_latest()

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        if not self._closed:
            self._stop.set()
            self._join()
            self._capture.release()
            self._closed = True


def decode_image_message(
    encoding: str, height: int, width: int, step: int, data: bytes, stored: tuple[int, int],
) -> tuple[Any, Any]:
    """Turn a sensor_msgs/Image payload into (stored RGB, native RGB) uint8 arrays.

    rgb8 and bgr8 are accepted; the stored copy is resized to ``stored`` (width,
    height) with area averaging when the native size differs. Pure, for tests.
    """
    import numpy as np

    if encoding not in {"rgb8", "bgr8"}:
        raise ValueError(f"image encoding {encoding!r} is not rgb8 or bgr8")
    if any(type(value) is not int or value <= 0 for value in (height, width, step)):
        raise ValueError("image dimensions must be positive integers")
    if step < width * 3 or len(data) < step * height:
        raise ValueError("image payload is shorter than its declared size")
    rows = np.frombuffer(data, dtype=np.uint8, count=step * height).reshape(height, step)
    # Typed loosely on purpose: numpy 2.2's stubs (the last for Python 3.10) type the
    # reversed slice below as a rank-free array and reject the reassignment.
    native: Any = rows[:, : width * 3].reshape(height, width, 3)
    if encoding == "bgr8":
        native = native[:, :, ::-1]
    native = np.ascontiguousarray(native)
    native.setflags(write=False)
    if (width, height) == tuple(stored):
        return native, native
    try:
        import cv2  # type: ignore[import-not-found]
        resized = cv2.resize(native, tuple(stored), interpolation=cv2.INTER_AREA)
    except ImportError:
        ys = (np.arange(stored[1]) * height // stored[1]).astype(int)
        xs = (np.arange(stored[0]) * width // stored[0]).astype(int)
        resized = native[ys][:, xs]
    resized = np.ascontiguousarray(resized)
    resized.setflags(write=False)
    return resized, native


class RosImageFrameSource(_LatestSource[ImageFrame]):
    """Owned-context, depth-one subscriber to a sensor_msgs/Image topic; publishes nothing.

    The simulation source's cameras arrive as ROS images from Isaac record mode. The
    frame timestamp is the host arrival time, as with the USB cameras, so the recorder's
    skew and age gates apply unchanged.
    """

    def __init__(
        self, topic: str, *, node_name: str, width: int = 224, height: int = 224,
        timeout_s: float = 1.0,
    ) -> None:
        """Create the subscription inside an owned ROS context; close everything on failure."""
        super().__init__(timeout_s=timeout_s)
        require_absolute_topic(topic)
        if any(type(value) is not int or value <= 0 for value in (width, height)):
            raise ValueError("image width and height must be positive integers")
        self._topic = topic
        self._stored_resolution = (width, height)
        try:
            import rclpy  # type: ignore[import-not-found]
            from rclpy.context import Context  # type: ignore[import-not-found]
            from rclpy.executors import (  # type: ignore[import-not-found]
                ExternalShutdownException,
                SingleThreadedExecutor,
            )
            from sensor_msgs.msg import Image  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional ROS dependency
            raise RuntimeError("ROS 2 image dependencies are unavailable") from exc
        self._rclpy = rclpy
        self._context = Context()
        with ExitStack() as startup:
            rclpy.init(context=self._context)
            startup.callback(_close_all, lambda: rclpy.shutdown(context=self._context))
            self._node = rclpy.create_node(node_name, context=self._context)
            startup.callback(_close_all, self._node.destroy_node)
            self._executor = SingleThreadedExecutor(context=self._context)
            startup.callback(_close_all, _discard_result(
                lambda: self._executor.shutdown(timeout_sec=self._timeout_s)
            ))

            def on_image(message: Any) -> None:
                """Cache the newest frame with its host arrival time."""
                arrived = time.monotonic()
                stored, native = decode_image_message(
                    str(message.encoding), int(message.height), int(message.width),
                    int(message.step), bytes(message.data), self._stored_resolution,
                )
                self._store(ImageFrame(
                    data=stored, monotonic_timestamp_s=arrived,
                    native_resolution=(int(message.width), int(message.height)),
                    source_id=self._topic, native_data=native,
                ))

            self._subscription = self._node.create_subscription(Image, topic, on_image, 1)
            startup.callback(_close_all, _discard_result(
                lambda: self._node.destroy_subscription(self._subscription)
            ))
            self._executor.add_node(self._node)

            def spin() -> None:
                """Run callbacks until owned shutdown and surface unexpected stops."""
                try:
                    self._executor.spin()
                    if not self._stop.is_set():
                        raise RuntimeError("ROS executor stopped unexpectedly")
                except ExternalShutdownException:
                    if not self._stop.is_set():
                        raise
            self._start_worker(spin, node_name)
            startup.pop_all()

    def read(self) -> ImageFrame:
        """Read the latest frame or report that none has arrived yet."""
        try:
            return self._read_latest()
        except RuntimeError as error:
            if "no source sample" in str(error):
                raise RuntimeError(
                    f"No image received on {self._topic}; check that Isaac record mode is "
                    "publishing and that this terminal uses the same ROS domain."
                ) from error
            raise

    def close(self) -> None:
        """Stop the executor and release the owned context."""
        if not self._closed:
            self._stop.set()
            self._executor.shutdown(timeout_sec=self._timeout_s)
            self._join()
            _close_all(
                _discard_result(lambda: self._node.destroy_subscription(self._subscription)),
                self._node.destroy_node,
                lambda: self._rclpy.shutdown(context=self._context),
            )
            self._closed = True


class LeRobotDatasetWriter:
    """Lazy adapter for the external LeRobot dataset library."""

    def __init__(self, config: PhysicalRecorderConfig) -> None:
        """Initialize owned resources and lifecycle state for safe recording."""
        try:
            from lerobot.datasets import DEFAULT_EPISODES_PATH  # type: ignore[import-not-found]
            from lerobot.datasets.lerobot_dataset import (  # type: ignore[import-not-found]
                LeRobotDataset,
            )
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("LeRobot dataset dependency is unavailable") from exc

        features: dict[str, dict[str, object]] = {
            "observation.state": {
                "dtype": "float32",
                "shape": (13 if config.contract.state_has_velocity else 7,),
            },
            "action": {"dtype": "float32", "shape": (7,)},
            "observation.images.wrist": {
                "dtype": "video",
                "shape": (3, config.image_height, config.image_width),
                "names": ["channels", "height", "width"],
            },
            "observation.images.front": {
                "dtype": "video",
                "shape": (3, config.image_height, config.image_width),
                "names": ["channels", "height", "width"],
            },
        }
        if config.contract.goal_channels:
            features[GOAL_KEY] = {"dtype": "float32", "shape": (config.contract.goal_size,)}
        for timestamp_name in (
            "state_monotonic_s",
            "state_ros_header_s",
            "action_monotonic_s",
            "wrist_monotonic_s",
            "front_monotonic_s",
            "sample_monotonic_s",
            "state_ros_arrival_s",
            "action_ros_header_s",
            "action_ros_arrival_s",
        ):
            features[timestamp_name] = {"dtype": "float64", "shape": (1,)}
        config.require_outside_repository(Path(__file__).resolve().parents[1])
        if config.dataset_path.exists() and not all(
            (config.dataset_path / name).is_file()
            for name in ("physical_contract.json", "meta/info.json")
        ):
            raise ValueError("existing dataset root must contain a physical LeRobot dataset")
        self._transaction = RecordingTransaction(config.dataset_path)
        self._root = self._transaction.root
        contract_path = self._root / "physical_contract.json"
        contract_payload = config.contract.as_dict(fps=config.fps)
        self._finalized = False
        self._dataset_open = False
        self.recovery_blocked = False
        self._dataset: Any = None
        self._dataset_type = LeRobotDataset
        self._repo_id = config.repo_id
        self._contract = config.contract
        self._state_rate_measurement = config.state_rate_measurement
        self._state_source_provenance = config.state_source_provenance
        self._episode_path_template = DEFAULT_EPISODES_PATH
        try:
            if self._root.exists():
                self._transaction.files()
                if not contract_path.is_file() or not (self._root / "meta" / "info.json").is_file():
                    raise ValueError(
                        "existing dataset root must contain a physical LeRobot dataset"
                    )
                if json.loads(contract_path.read_text(encoding="utf-8")) != contract_payload:
                    raise ValueError("physical dataset contract differs from existing dataset")
                for name in (
                    "physical_episode_metadata.jsonl", "physical_quality_records.jsonl",
                    "physical_capture_provenance.jsonl",
                ):
                    sidecar = self._root / name
                    if sidecar.exists():
                        with sidecar.open(encoding="utf-8") as stream:
                            for line in stream:
                                recorded = json.loads(line)
                                TaskDefinition.from_metadata(recorded)
                                if any(recorded.get(key) != contract_payload[key]
                                       for key in TASK_METADATA_KEYS):
                                    raise ValueError(
                                        "recorded task or purpose differs from dataset"
                                    )
                self._dataset = LeRobotDataset.resume(repo_id=config.repo_id, root=self._root)
                self._dataset_open = True
                if self._dataset.meta.fps != config.fps:
                    raise ValueError("persisted dataset rate differs from physical contract")
                for name in ("observation.images.wrist", "observation.images.front"):
                    stored = self._dataset.meta.features.get(name, {})
                    if stored.get("dtype") != features[name]["dtype"] or tuple(
                        stored.get("shape", ())
                    ) != features[name]["shape"]:
                        raise ValueError("image features differ from existing dataset")
                for name, expected in features.items():
                    stored = self._dataset.meta.features.get(name, {})
                    if stored.get("dtype") != expected["dtype"] or tuple(
                        stored.get("shape", ())
                    ) != expected["shape"]:
                        raise ValueError("physical frame features differ from existing dataset")
            else:
                self._dataset = LeRobotDataset.create(
                    repo_id=config.repo_id,
                    root=self._root,
                    fps=int(config.fps),
                    robot_type="synria_alicia_d",
                    features=features,
                )
                self._dataset_open = True
                contract_path.write_text(
                    json.dumps(contract_payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            self._validate_segments()
            self._next_episode_index = int(self._dataset.meta.total_episodes)
            self._close_dataset()
        except BaseException:
            _close_all(self._close_dataset, self._transaction.close)
            raise
        self._task = config.task
        self._fps = config.fps
        self._image_width = config.image_width
        self._image_height = config.image_height
        self._metadata_path = self._root / "physical_episode_metadata.jsonl"
        self._quality_records_path = self._root / "physical_quality_records.jsonl"
        self._capture_records_path = self._root / "physical_capture_provenance.jsonl"

    @property
    def next_episode_index(self) -> int:
        """Return the persistent episode index without advancing it."""
        return self._next_episode_index

    def _validate_segments(self) -> None:
        """Reject incomplete/orphan segments before upstream can reuse their names."""
        referenced: set[str] = set()
        meta = self._dataset.meta
        rows = list(meta.episodes) if meta.total_episodes else []
        if len(rows) != meta.total_episodes:
            raise RecordingRecoveryError("persisted episode metadata count is inconsistent")
        expected_frame = 0
        for index, row in enumerate(rows):
            start = int(row["dataset_from_index"])
            end = int(row["dataset_to_index"])
            if row["episode_index"] != index or start != expected_frame or (
                end <= start or row["length"] != end - start
            ):
                raise RecordingRecoveryError("persisted episode frame ranges are inconsistent")
            expected_frame = end
        if expected_frame != meta.total_frames:
            raise RecordingRecoveryError("persisted frame metadata count is inconsistent")
        if meta.total_episodes:
            for row in rows:
                referenced.add(meta.data_path.format(
                    chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
                ))
                referenced.add(self._episode_path_template.format(
                    chunk_index=row["meta/episodes/chunk_index"],
                    file_index=row["meta/episodes/file_index"],
                ))
                for key in meta.video_keys:
                    referenced.add(meta.video_path.format(
                        video_key=key, chunk_index=row[f"videos/{key}/chunk_index"],
                        file_index=row[f"videos/{key}/file_index"],
                    ))
        files = self._transaction.files()
        segments = {
            name for name in files
            if (name.startswith(("data/", "meta/episodes/")) and name.endswith(".parquet"))
            or (name.startswith("videos/") and name.endswith(".mp4"))
        }
        if segments != referenced:
            raise RecordingRecoveryError("dataset has missing or orphan recording segments")

    def _close_dataset(self) -> None:
        """Flush metadata and media at a transaction-safe closed boundary."""
        if self._dataset_open:
            self._dataset.finalize()
            self._dataset_open = False

    def write_episode(
        self, episode: RecordedPhysicalEpisode
    ) -> None:  # pragma: no cover - optional dependency
        """Append an episode atomically, preserving recoverable failures for retry."""
        if self._finalized:
            raise RuntimeError("dataset writer is finalized")
        if self.recovery_blocked:
            raise RecordingRecoveryError("dataset recovery is blocked; pending frames retained")
        if episode.episode_index != self._next_episode_index:
            raise ValueError("episode index differs from persisted dataset metadata")
        if (
            episode.action_source is not self._contract.action_source
            or episode.gripper_type != self._contract.gripper_type
            or episode.contract_version != self._contract.version
            or episode.action_lookahead_steps != self._contract.action_lookahead_steps
            or type(episode.action_lookahead_steps) is not int
            or episode.state_rate_measurement != self._state_rate_measurement
            or episode.state_source_provenance != self._state_source_provenance
            or episode.min_episode_s != self._contract.min_episode_s
            or episode.max_episode_s != self._contract.max_episode_s
            or episode.task_definition != self._contract.task_definition
            or episode.task_definition.sha256 != self._contract.task_definition.sha256
            or episode.recording_purpose != self._contract.recording_purpose
        ):
            raise ValueError("episode metadata differs from dataset contract")
        episode.frames = [
            replace(frame, state=self._contract.prepare_state(frame.state))
            for frame in episode.frames
        ]
        final_still = self._native_final_still(episode)
        capture_provenance = self._capture_provenance(episode)
        try:
            self._transaction.begin()
        except BaseException:
            self.recovery_blocked = self._transaction.pending
            raise
        try:
            self._dataset = self._dataset_type.resume(repo_id=self._repo_id, root=self._root)
            self._dataset_open = True
            self._validate_segments()
            if self._dataset.meta.total_episodes != self._next_episode_index:
                raise RecordingRecoveryError(
                    "episode metadata changed during the recording session"
                )
            episode.final_still_path = self.save_final_still(
                episode.episode_index, final_still
            )
            self._write_episode_data(episode, capture_provenance)
            if self._dataset.meta.total_episodes != self._next_episode_index + 1:
                raise RecordingRecoveryError("saved episode count differs from expected metadata")
            self._close_dataset()
            self._transaction.commit()
        except BaseException as save_error:
            try:
                self._close_dataset()
                self._transaction.rollback()
                episode.final_still_path = None
            except BaseException as recovery_error:
                self.recovery_blocked = True
                raise RecordingRecoveryError(
                    f"save failed ({save_error}); recovery blocked ({recovery_error}); "
                    "frames, journal, and lock retained"
                ) from recovery_error
            raise
        self._next_episode_index += 1

    def _write_episode_data(
        self, episode: RecordedPhysicalEpisode, capture_provenance: dict[str, object]
    ) -> None:
        """Write rows and matching sidecars inside the active transaction."""
        import numpy as np

        for frame in episode.frames:
            timestamp_features = {
                name: np.asarray([value], dtype=np.float64)
                for name, value in frame.timestamps().items()
            }
            goal = self._contract.check_goal(frame.goal)
            goal_feature = ({} if goal is None
                            else {GOAL_KEY: np.asarray(goal, dtype=np.float32)})
            self._dataset.add_frame(
                {
                    "observation.state": np.asarray(
                        frame.state.observation_vector(), dtype=np.float32
                    ),
                    "action": np.asarray(frame.action, dtype=np.float32),
                    "observation.images.wrist": frame.wrist.data,
                    "observation.images.front": frame.front.data,
                    "task": self._task,
                    **goal_feature,
                    **timestamp_features,
                }
            )
        self._dataset.save_episode(parallel_encoding=False)
        self._metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with self._metadata_path.open("a", encoding="utf-8") as output:
            output.write(
                json.dumps(
                    {
                        "episode_index": episode.episode_index,
                        "operator_label": episode.operator_label.value,
                        "action_source": episode.action_source.value,
                        "input_source": episode.input_source,
                        "phone_os": (episode.input_provenance or {}).get("phone_os"),
                        "input_provenance": episode.input_provenance,
                        "input_stats": episode.input_stats,
                        "contract_version": episode.contract_version,
                        "gripper_type": episode.gripper_type,
                        "final_still": str(episode.final_still_path),
                        "final_still_capture": capture_provenance["final_still_capture"],
                        **episode.task_definition.metadata(episode.recording_purpose),
                        "smoke": episode.smoke,
                        "achieved_sample_rate_hz": episode.achieved_sample_rate_hz,
                        "state_rate_measurement": (
                            asdict(episode.state_rate_measurement)
                            if episode.state_rate_measurement is not None else None
                        ),
                        "state_source_provenance": (
                            episode.state_source_provenance.as_dict()
                            if episode.state_source_provenance is not None else None
                        ),
                        **action_timing_metadata(
                            episode.action_source, episode.action_lookahead_steps, self._fps
                        ),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        from synria_lerobot.quality_gates import episode_quality_record

        quality_record = episode_quality_record(episode, fps=self._fps)
        with self._quality_records_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(quality_record.as_dict(), sort_keys=True) + "\n")
        with self._capture_records_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(capture_provenance, sort_keys=True) + "\n")

    @staticmethod
    def _native_final_still(episode: RecordedPhysicalEpisode) -> ImageFrame:
        """Validate native pixels against the final accepted camera sample."""
        import numpy as np

        if not episode.frames:
            raise ValueError("cannot write an episode without frames")
        front = episode.frames[-1].front
        still = episode.final_front_still
        if still is None:
            still = replace(
                front, data=front.native_data if front.native_data is not None else front.data,
                native_data=None,
            )
        if (
            still.monotonic_timestamp_s != front.monotonic_timestamp_s
            or still.source_id != front.source_id
            or still.native_resolution != front.native_resolution
            or still.native_resolution is None
        ):
            raise ValueError("final still must match the last accepted front camera sample")
        width, height = still.native_resolution
        if (
            not isinstance(still.data, np.ndarray)
            or still.data.shape != (height, width, 3)
            or still.data.dtype != np.uint8
        ):
            raise ValueError(
                "final still requires native-resolution RGB uint8 pixels; no upscaling"
            )
        return still

    def _capture_provenance(self, episode: RecordedPhysicalEpisode) -> dict[str, object]:
        """Bind source identity, image dimensions and timing across appends."""
        import numpy as np

        if not episode.frames:
            raise ValueError("cannot write an episode without frames")
        cameras: dict[str, str] = {}
        native: dict[str, dict[str, int]] = {}
        expected_shape = (self._image_height, self._image_width, 3)
        for name in ("wrist", "front"):
            images = [getattr(frame, name) for frame in episode.frames]
            first = images[0]
            if first.native_resolution is None or not isinstance(first.source_id, str) or not (
                first.source_id.strip()
            ):
                raise ValueError("camera frame must include native resolution and source id")
            for image in images:
                if not isinstance(image.data, np.ndarray) or image.data.shape != expected_shape:
                    raise ValueError("camera image shape differs from configured stored resolution")
                if image.data.dtype != np.uint8:
                    raise ValueError("camera frames must be RGB uint8")
                if image.native_resolution != first.native_resolution or image.source_id != (
                    first.source_id
                ):
                    raise ValueError("camera identity or native resolution changed during episode")
            cameras[name] = first.source_id
            width, height = first.native_resolution
            native[name] = {"width": width, "height": height}
        capture: dict[str, object] = {
            "episode_index": episode.episode_index,
            **episode.task_definition.metadata(episode.recording_purpose),
            "smoke": episode.smoke,
            "camera_ids": cameras,
            "native_resolution": native,
            "stored_resolution": {"width": self._image_width, "height": self._image_height},
            "stored_color_space": "RGB",
            "final_still_capture": {
                "resolution": native["front"],
                "color_space": "RGB",
                "source_id": cameras["front"],
                "source_monotonic_s": episode.frames[-1].front.monotonic_timestamp_s,
            },
            "achieved_sample_rate_hz": episode.achieved_sample_rate_hz,
            "state_rate_measurement": (
                asdict(episode.state_rate_measurement)
                if episode.state_rate_measurement is not None else None
            ),
            "state_source_provenance": (
                episode.state_source_provenance.as_dict()
                if episode.state_source_provenance is not None else None
            ),
            "action_source": episode.action_source.value,
            "input_source": episode.input_source,
            "input_provenance": episode.input_provenance,
            "contract_version": episode.contract_version,
            "gripper_type": episode.gripper_type,
            **action_timing_metadata(
                episode.action_source, episode.action_lookahead_steps, self._fps
            ),
        }
        if self._capture_records_path.is_file():
            with self._capture_records_path.open(encoding="utf-8") as source:
                previous = json.loads(next(source))
            for name in (
                "camera_ids", "native_resolution", "stored_resolution", "stored_color_space",
                "state_source_provenance",
            ):
                if capture[name] != previous.get(name):
                    raise ValueError(
                        "recording source/capture settings changed; start a separate dataset"
                    )
            # One dataset, one input: a record written before inputs were recorded counts as
            # the leader arm, so existing leader datasets keep appending.
            if capture["input_source"] != previous.get("input_source", "leader_arm") or (
                    capture["input_provenance"] != previous.get("input_provenance")):
                raise ValueError("the input that drives the arm changed; start a separate dataset")
        return capture

    def finalize(self) -> None:
        """Close dataset resources without discarding unresolved recovery evidence."""
        if not self._finalized:
            self._close_dataset()
            self._transaction.close()
            self._finalized = True

    def save_final_still(
        self, episode_index: int, frame: ImageFrame
    ) -> Path:  # pragma: no cover - optional dependency
        """Persist accepted native front pixels under their source timestamp."""
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("OpenCV is unavailable") from exc
        still_dir = self._root / "final_stills"
        still_dir.mkdir(parents=True, exist_ok=True)
        stamp_ns = int(frame.monotonic_timestamp_s * 1_000_000_000)
        path = still_dir / f"episode_{episode_index:06d}_{stamp_ns}.jpg"
        self._transaction.safe_path(path.relative_to(self._root).as_posix())
        if path.exists():
            raise FileExistsError("refusing to overwrite an existing episode still")
        bgr = cv2.cvtColor(frame.data, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(path), bgr):
            raise RuntimeError(f"failed to write final still {path}")
        return path


class PhysicalEpisodeRecorder:
    """Operator-controlled recorder with a hard episode-duration cap."""

    def __init__(
        self,
        *,
        config: PhysicalRecorderConfig,
        state_source: StateSource,
        action_source: ActionSource,
        wrist_source: FrameSource,
        front_source: FrameSource,
        writer: DatasetWriter,
        clock: Callable[[], float] = time.monotonic,
        command_publisher_guard: Callable[[tuple[str, ...]], None] | None = None,
        goal_source: GoalSource | None = None,
    ) -> None:
        """Initialize owned resources and lifecycle state for safe recording."""
        if action_source.kind is not config.contract.action_source:
            raise ValueError("action source does not match dataset contract")
        if bool(config.contract.goal_channels) != (goal_source is not None):
            raise ValueError("a goal source is required exactly when the contract declares "
                             "goal channels")
        self.config = config
        self.state_source = state_source
        self.action_source = action_source
        self.wrist_source = wrist_source
        self.front_source = front_source
        self.goal_source = goal_source
        self.writer = writer
        self.clock = clock
        # A real source always supplies its own graph check, even when a fake guard is passed.
        self._command_publisher_guard = getattr(
            state_source, "require_no_command_publishers", command_publisher_guard
        )
        if config.state_source_provenance is not None and not callable(
            self._command_publisher_guard
        ):
            raise ValueError("declared physical state source requires a command publisher guard")
        self.state = RecorderState.IDLE
        self._pending: list[_PendingFrame] = []
        self._pending_final_front: ImageFrame | None = None
        self._started = 0.0
        self._ended = 0.0
        self._input_at_start: dict[str, Any] | None = None
        self._input_at_stop: dict[str, Any] | None = None
        self._next_episode_index = writer.next_episode_index
        self._closed = False
        self._pending_label: OperatorLabel | None = None

    @property
    def pending_frame_count(self) -> int:
        """Expose pending memory use without giving operator surfaces mutable frames."""
        return len(self._pending)

    @property
    def next_episode_index(self) -> int:
        """Return the persistent index reserved for the next successful dataset append."""
        return self._next_episode_index

    @property
    def elapsed_s(self) -> float:
        """Report capture duration, bounded by the same cap used for stop and save."""
        if self.state is RecorderState.IDLE:
            return 0.0
        end = self.clock() if self.state is RecorderState.RECORDING else self._ended
        return min(max(0.0, end - self._started), self.config.hard_cap_s)

    @property
    def pending_label(self) -> str | None:
        """Expose a retained save label so a surface can offer retry without relabeling."""
        return self._pending_label.value if self._pending_label is not None else None

    def start(self) -> None:
        """Check recovery and command guards before beginning an idle capture."""
        if self.writer.recovery_blocked:
            raise RecordingRecoveryError("recovery is blocked; pending frames must be retained")
        if self.state is not RecorderState.IDLE:
            raise RuntimeError(
                "save, retry, or discard the pending episode before starting another"
            )
        if self.config.contract.state_has_velocity:
            self.config.contract.prepare_state(self.state_source.read())
        if self._command_publisher_guard is not None:
            topics = (
                self.config.state_source_provenance.guarded_command_topics
                if self.config.state_source_provenance is not None else DEFAULT_COMMAND_TOPICS
            )
            self._command_publisher_guard(topics)
        self._pending = []
        self._pending_final_front = None
        self._pending_label = None
        self._started = self.clock()
        self._ended = self._started
        self._input_at_start = self._input_snapshot()
        self._input_at_stop = None
        self.state = RecorderState.RECORDING

    def _input_snapshot(self) -> dict[str, Any] | None:
        """The input's live counters, or None without an input monitor."""
        monitor = self.config.input_monitor
        return None if monitor is None else dict(monitor.counters_snapshot())

    def _input_stats(self) -> dict[str, Any] | None:
        """How often each input rule acted during the take: stop counters less start counters."""
        start, stop = self._input_at_start, self._input_at_stop
        if start is None or stop is None:
            return None
        return {name: stop[name] - start.get(name, 0) for name in stop
                if isinstance(stop[name], (int, float))}

    def capture_once(self) -> bool:
        """Accept one observation unless the hard deadline has elapsed."""
        import numpy as np

        if self.state is not RecorderState.RECORDING:
            raise RuntimeError("start the recorder before capturing")
        now = self.clock()
        if now - self._started >= self.config.hard_cap_s:
            self.stop()
            return False
        follower = self.config.contract.prepare_state(self.state_source.read())
        action = self.action_source.read(follower)
        wrist = self.wrist_source.read()
        front = self.front_source.read()
        goal = None
        if self.goal_source is not None:
            goal = self.config.contract.check_goal(self.goal_source.read().values)
        sampled = self.clock()
        if sampled - self._started >= self.config.hard_cap_s:
            self.stop()
            return False
        native = front.native_data if front.native_data is not None else front.data
        # Pin one accepted native still, not a native image for every dataset frame.
        # The copy also protects injected sources that reuse writable image buffers.
        if isinstance(native, np.ndarray):
            native = native.copy()
            native.setflags(write=False)
        self._pending_final_front = replace(front, data=native, native_data=None)
        self._pending.append(
            _PendingFrame(
                state=follower,
                action=action,
                wrist=replace(wrist, native_data=None),
                front=replace(front, native_data=None),
                sample_monotonic_s=sampled,
                goal=goal,
            )
        )
        self._ended = sampled
        return True

    def stop(self) -> None:
        """Freeze capture boundaries without saving or labeling pending observations."""
        if self.state is not RecorderState.RECORDING:
            raise RuntimeError("no episode is recording")
        self._ended = min(self.clock(), self._started + self.config.hard_cap_s)
        self._input_at_stop = self._input_snapshot()
        self.state = RecorderState.STOPPED

    def mark_success(self) -> RecordedPhysicalEpisode:
        """Save the stopped capture with its operator success label."""
        return self._finalize(OperatorLabel.SUCCESS)

    def mark_failure(self) -> RecordedPhysicalEpisode:
        """Save the stopped capture with its operator failure label."""
        return self._finalize(OperatorLabel.FAILURE)

    def discard(self) -> None:
        """Abandon pending memory only when recovery permits explicit discard."""
        if self.writer.recovery_blocked:
            raise RecordingRecoveryError("recovery is blocked; pending frames must be retained")
        self._pending = []
        self._pending_final_front = None
        self._pending_label = None
        self.state = RecorderState.IDLE

    def retry(self) -> RecordedPhysicalEpisode:
        """Retry unchanged labeled data after a recoverable write failure."""
        if self._pending_label is None:
            raise RuntimeError("no failed labeled episode is available to retry")
        return self._finalize(self._pending_label)

    def _finalize(self, label: OperatorLabel) -> RecordedPhysicalEpisode:
        """Commit the pending episode before advancing its persistent index."""
        if self.state is not RecorderState.STOPPED:
            raise RuntimeError("stop the episode before applying an operator label")
        if not self._pending:
            raise RuntimeError("cannot save an episode with no frames")
        self._pending_label = label
        frames = self._build_frames()
        episode = RecordedPhysicalEpisode(
            episode_index=self._next_episode_index,
            frames=frames,
            started_monotonic_s=self._started,
            ended_monotonic_s=self._ended,
            operator_label=label,
            action_source=self.config.contract.action_source,
            contract_version=self.config.contract.version,
            gripper_type=self.config.contract.gripper_type,
            smoke=self.config.smoke,
            action_lookahead_steps=self.config.contract.action_lookahead_steps,
            state_rate_measurement=self.config.state_rate_measurement,
            state_source_provenance=self.config.state_source_provenance,
            final_front_still=self._pending_final_front,
            task_definition=self.config.contract.task_definition,
            declared_recording_purpose=self.config.contract.recording_purpose,
            input_provenance=self.config.input_provenance,
            input_stats=self._input_stats(),
        )
        self.writer.write_episode(episode)
        self._next_episode_index += 1
        self._pending = []
        self._pending_final_front = None
        self._pending_label = None
        self.state = RecorderState.IDLE
        return episode

    def _build_frames(self) -> list[PhysicalFrame]:
        """Resolve lookahead or direct actions while preserving source timestamps."""
        frames: list[PhysicalFrame] = []
        for index, pending in enumerate(self._pending):
            action = pending.action
            if self.config.contract.action_source is ActionSourceKind.NEXT_STATE:
                next_index = min(
                    index + self.config.contract.action_lookahead_steps, len(self._pending) - 1
                )
                next_state = self._pending[next_index].state
                action = ActionSample(
                    values=(*next_state.joint_positions_rad, next_state.gripper_m),
                    monotonic_timestamp_s=next_state.monotonic_timestamp_s,
                    ros_header_stamp_s=next_state.ros_header_stamp_s,
                    ros_arrival_stamp_s=next_state.ros_arrival_stamp_s,
                )
            if action is None:
                raise RuntimeError("action source did not provide an action")
            frames.append(
                PhysicalFrame(
                    state=pending.state,
                    action=action.values,
                    action_monotonic_timestamp_s=action.monotonic_timestamp_s,
                    wrist=pending.wrist,
                    front=pending.front,
                    sample_monotonic_timestamp_s=pending.sample_monotonic_s,
                    action_ros_header_stamp_s=action.ros_header_stamp_s,
                    action_ros_arrival_stamp_s=action.ros_arrival_stamp_s,
                    goal=pending.goal,
                )
            )
        return frames

    def close(self) -> None:
        """Close owned resources while preserving unresolved recovery evidence."""
        if not self._closed:
            self._closed = True
            _close_all(
                self.state_source.close,
                self.action_source.close,
                self.wrist_source.close,
                self.front_source.close,
                *(() if self.goal_source is None else (self.goal_source.close,)),
                self.writer.finalize,
            )

# ---------------------------------------------------------------------------
# Per-episode recorder
# ---------------------------------------------------------------------------


@dataclass
class EpisodeRecorder:
    """Simulate or perform one demonstration episode.

    In simulation mode (``mock=True``, the default), the recorder generates
    synthetic joint states from the demo trajectory and dummy camera frames
    from ``MockFrameSource``. Replace the source objects with real hardware
    handles to switch to live recording.

    Attributes:
        zone: Target staging zone.
        game: Board game context.
        task_variant: Pick-place task variant.
        fps: Recording frame rate in Hz.
        robot_id: Robot identifier stored in episode metadata.
        mock: Use synthetic motion + mock camera (default ``True``).
    """

    zone: str = "left"
    game: str = "chess"
    task_variant: str = "V1"
    fps: float = DEFAULT_FPS
    robot_id: str = DEFAULT_ROBOT_ID
    mock: bool = True
    hardware_recorder: PhysicalEpisodeRecorder | None = None

    def __post_init__(self) -> None:
        """Validate declared configuration before any recording operation."""
        if self.zone not in VALID_STAGING_ZONES:
            raise ValueError(f"Unknown zone={self.zone!r}. Valid: {VALID_STAGING_ZONES}")
        if self.game not in VALID_GAMES:
            raise ValueError(f"Unknown game={self.game!r}. Valid: {VALID_GAMES}")
        if self.task_variant not in VALID_TASK_VARIANTS:
            raise ValueError(
                f"Unknown task_variant={self.task_variant!r}. "
                f"Valid: {VALID_TASK_VARIANTS}"
            )
        if self.fps <= 0.0:
            raise ValueError(f"fps={self.fps} must be positive.")

    def record(self, n_steps: int = 0) -> Episode | PhysicalSessionResult:
        """Record (or simulate) one demonstration episode.

        Args:
            n_steps: Limit episode to this many steps (0 = full trajectory).

        Returns:
            Populated :class:`~synria_lerobot.schema.Episode`.
        """
        if self.mock:
            return self._record_mock(n_steps=n_steps)
        return self._record_hardware(n_steps=n_steps)  # pragma: no cover

    # ------------------------------------------------------------------
    # Mock path
    # ------------------------------------------------------------------

    def _record_mock(self, n_steps: int) -> Episode:
        """Generate synthetic episode from arm_control demo trajectory."""
        return generate_synthetic_episode(
            zone=self.zone,
            game=self.game,
            task_variant=self.task_variant,
            fps=self.fps,
            robot_id=self.robot_id,
            n_steps=n_steps,
        )

    # ------------------------------------------------------------------
    # Hardware path (stub — filled in during Jetson bring-up)
    # ------------------------------------------------------------------

    def _record_hardware(self, n_steps: int) -> PhysicalSessionResult:
        """Run the operator-controlled physical recorder configured by the caller."""
        del n_steps
        if self.hardware_recorder is None:
            raise RuntimeError("hardware_recorder must be configured for physical capture")
        return run_operator_loop(self.hardware_recorder)

    # ------------------------------------------------------------------
    # Camera loop (used for timing / validation)
    # ------------------------------------------------------------------

    def camera_loop_stats(self, n_frames: int = 30) -> dict[str, Any]:
        """Run the camera inference loop for ``n_frames`` and return stats.

        Uses ``MockFrameSource`` in mock mode. Replace with a real capture
        source when hardware is available.
        """
        source = MockFrameSource(
            height=224, width=224, channels=3, max_frames=n_frames
        )
        loop = CameraInferenceLoop(
            source=source,
            inference_fn=lambda f: f,
            max_frames=n_frames,
        )
        loop.run()
        stats = loop.stats()
        return stats.to_dict() if stats else {}


# ---------------------------------------------------------------------------
# Multi-episode recording session
# ---------------------------------------------------------------------------


@dataclass
class RecordingSession:
    """Orchestrate recording of multiple episodes across zones and games.

    Attributes:
        n_episodes: Target number of episodes to record.
        zones: Staging zones to cycle through.
        games: Board games to cycle through.
        task_variant: Pick-place task variant.
        fps: Recording frame rate.
        robot_id: Robot identifier.
        mock: Use synthetic motion (default ``True``).
    """

    n_episodes: int = 4
    zones: tuple[str, ...] = ("left", "right", "top", "bottom")
    games: tuple[str, ...] = ("chess",)
    task_variant: str = "V1"
    fps: float = DEFAULT_FPS
    robot_id: str = DEFAULT_ROBOT_ID
    mock: bool = True
    _recorded: list[Episode] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        """Validate declared configuration before any recording operation."""
        if self.n_episodes < 1:
            raise ValueError(f"n_episodes={self.n_episodes} must be ≥ 1.")
        for z in self.zones:
            if z not in VALID_STAGING_ZONES:
                raise ValueError(f"Unknown zone={z!r}.")
        for g in self.games:
            if g not in VALID_GAMES:
                raise ValueError(f"Unknown game={g!r}.")

    def record_all(self, n_steps: int = 0) -> SynriaEpisodeDataset:
        """Record all planned episodes and return the resulting dataset.

        Episodes are assigned round-robin across (zone, game) combinations.
        When ``n_episodes`` exceeds the combination count, the cycle repeats.

        Args:
            n_steps: Per-episode step cap (0 = full trajectory).

        Returns:
            :class:`~synria_lerobot.dataset.SynriaEpisodeDataset` with all episodes.
        """
        combos = [(z, g) for g in self.games for z in self.zones]
        self._recorded = []
        for i in range(self.n_episodes):
            zone, game = combos[i % len(combos)]
            rec = EpisodeRecorder(
                zone=zone,
                game=game,
                task_variant=self.task_variant,
                fps=self.fps,
                robot_id=self.robot_id,
                mock=self.mock,
            )
            ep = rec.record(n_steps=n_steps)
            if not isinstance(ep, Episode):
                raise RuntimeError("RecordingSession only supports synthetic episodes")
            self._recorded.append(ep)
        return SynriaEpisodeDataset(episodes=list(self._recorded))

    @property
    def n_recorded(self) -> int:
        """Number of episodes recorded so far."""
        return len(self._recorded)


# ---------------------------------------------------------------------------
# Timing helper (standalone, no episode data)
# ---------------------------------------------------------------------------


def benchmark_recording_fps(n_frames: int = 60, fps: float = DEFAULT_FPS) -> dict[str, Any]:
    """Time the mock camera loop and return throughput statistics.

    This is a lightweight sanity check that the recording pipeline can
    sustain the target FPS without a real camera.
    """
    source = MockFrameSource(height=224, width=224, channels=3, max_frames=n_frames)
    loop = CameraInferenceLoop(
        source=source,
        inference_fn=lambda f: f,
        max_frames=n_frames,
    )
    t0 = time.perf_counter()
    loop.run()
    elapsed_s = time.perf_counter() - t0
    stats = loop.stats()
    return {
        "target_fps": fps,
        "n_frames": n_frames,
        "elapsed_s": round(elapsed_s, 4),
        "mock_fps": stats.mean_fps if stats else 0.0,
        "mean_inference_ms": stats.mean_inference_ms if stats else 0.0,
    }


def capture_due(
    recorder: PhysicalEpisodeRecorder, next_sample: float, *, now: float,
) -> tuple[float, bool]:
    """Apply the shared no-catch-up cadence and report an automatic hard-cap stop."""
    if recorder.state is RecorderState.RECORDING and now >= next_sample:
        capped = not recorder.capture_once()
        return now + 1.0 / recorder.config.fps, capped
    return next_sample, False


def run_operator_loop(recorder: PhysicalEpisodeRecorder) -> PhysicalSessionResult:
    """Record many episodes while retaining only the currently pending frames."""
    import select
    import sys

    print("Commands: start | stop | success | failure | retry | discard | quit")
    result = PhysicalSessionResult(smoke=recorder.config.smoke)
    next_sample = recorder.clock()
    try:
        while True:
            timeout_s = 0.1
            if recorder.state is RecorderState.RECORDING:
                now = recorder.clock()
                next_sample, capped = capture_due(recorder, next_sample, now=now)
                if capped:
                    print("Hard cap reached; episode stopped.")
                timeout_s = max(0.0, min(0.1, next_sample - now))
            readable, _, _ = select.select([sys.stdin], [], [], timeout_s)
            if not readable:
                continue
            command_line = sys.stdin.readline()
            if command_line == "":
                raise RuntimeError("operator input closed")
            command = command_line.strip().lower()
            if command in {"quit", "q", "exit"}:
                if recorder.state is not RecorderState.IDLE:
                    print(
                        "Pending frames retained. Save, retry, or explicitly discard before quit."
                    )
                    continue
                return result
            try:
                if command == "start":
                    recorder.start()
                    next_sample = recorder.clock()
                elif command == "stop":
                    recorder.stop()
                elif command in {"success", "failure", "retry"}:
                    try:
                        episode = {
                            "success": recorder.mark_success,
                            "failure": recorder.mark_failure,
                            "retry": recorder.retry,
                        }[command]()
                    except Exception as error:
                        result.failed_save_count += 1
                        print(
                            f"Episode save failed: {error}. Frames retained; use retry or discard."
                        )
                        continue
                    result.saved_episode_count += 1
                    result.last_episode_index = episode.episode_index
                    result.last_achieved_sample_rate_hz = episode.achieved_sample_rate_hz
                    print(
                        f"Saved episode {episode.episode_index}: {episode.operator_label.value}; "
                        f"achieved {episode.achieved_sample_rate_hz:.2f} samples/s "
                        f"(requested {recorder.config.fps:g})."
                    )
                    del episode
                    if recorder.config.smoke:
                        return result
                elif command == "discard":
                    had_pending = recorder.state is not RecorderState.IDLE
                    recorder.discard()
                    result.discarded_episode_count += int(had_pending)
                elif command:
                    print(
                        "Unknown command. Use start, stop, success, failure, retry, discard, quit."
                    )
            except Exception as error:
                print(f"Command refused: {error}")
    finally:
        recorder.close()


def _parse_physical_args() -> argparse.Namespace:
    """Parse recording configuration, including the ROS discovery wait."""
    parser = argparse.ArgumentParser(description="Record physical Synria demonstrations")
    parser.add_argument("--task-id", choices=TASK_IDS, required=True)
    parser.add_argument(
        "--task-registry", type=Path,
        default=Path(__file__).resolve().parents[1] / "config" / "synria_tasks.json",
    )
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--gripper-type", choices=("50mm", "100mm"), required=True)
    parser.add_argument(
        "--action-source",
        choices=tuple(source.value for source in ActionSourceKind),
        default=ActionSourceKind.NEXT_STATE.value,
    )
    parser.add_argument("--action-lookahead-steps", type=int, default=1)
    parser.add_argument("--follower-topic", default="/joint_states")
    parser.add_argument(
        "--state-startup-timeout-s", type=float, default=10.0,
        help="Seconds to wait for the first state message only (default: 10).",
    )
    parser.add_argument("--state-source", choices=STATE_SOURCE_KINDS, required=True)
    parser.add_argument("--guard-command-topic", action="append", default=[])
    parser.add_argument("--leader-topic", default="/leader/joint_states")
    parser.add_argument("--wrist-camera", required=True)
    parser.add_argument("--front-camera", required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--image-width", type=int, default=224)
    parser.add_argument("--image-height", type=int, default=224)
    parser.add_argument("--state-has-velocity", action="store_true")
    parser.add_argument("--goal-channel", action="append", default=[], metavar="NAME=TOPIC",
                        help="Declare a goal channel (object or target) and the absolute "
                             "PoseStamped topic that publishes its world pose; repeatable.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--practice-seconds", type=float, default=None,
                        help="Length of the one --smoke take in seconds (default 30, 5 to 120)")
    args = parser.parse_args()
    if args.practice_seconds is not None and not args.smoke:
        parser.error("--practice-seconds applies to --smoke runs only")
    return args


def parse_goal_channels(entries: list[str]) -> dict[str, str]:
    """``NAME=TOPIC`` entries in order; names and topics are validated by the contract."""
    topics: dict[str, str] = {}
    for entry in entries:
        name, separator, topic = str(entry).partition("=")
        if not separator or not name or not topic:
            raise ValueError(f"goal channel must be NAME=TOPIC, not {entry!r}")
        if name in topics:
            raise ValueError(f"goal channel {name} declared twice")
        require_absolute_topic(topic)
        topics[name] = topic
    return topics


def recording_config_from_args(
    args: argparse.Namespace, *, dataset_path: Path | None = None,
    synthetic_demo: bool = False, simulation: bool = False,
) -> PhysicalRecorderConfig:
    """Validate shared CLI and console settings without creating sources or files.

    Synthetic purpose is selected by the launch process, never by a physical
    recording form. An unset real task window remains a refusal. Smoke receives
    its temporary path only when the owning builder enters its context.
    """
    if type(synthetic_demo) is not bool or type(simulation) is not bool:
        raise ValueError("synthetic_demo and simulation must be explicit booleans")
    if synthetic_demo and simulation:
        raise ValueError("synthetic demo and simulation are distinct launch modes")
    if synthetic_demo and args.smoke:
        raise ValueError("synthetic demo and disposable physical smoke are distinct purposes")
    # A simulation practice run is a disposable smoke of the sim sources; a kept sim take
    # carries the simulation purpose so it is never mistaken for physical data.
    purpose = (SYNTHETIC_DEMO if synthetic_demo
               else SIMULATION if simulation and not args.smoke else recording_purpose(args.smoke))
    task_definition = select_recording_task(args.task_registry, args.task_id, purpose=purpose)
    # The practice run length shapes disposable smoke only; the same settings also build
    # the qualifying configuration the console checks, where the task window rules.
    practice_seconds = getattr(args, "practice_seconds", None)
    if args.smoke and practice_seconds is not None:
        task_definition = task_definition.with_smoke_window(practice_seconds)
    goal_topics = parse_goal_channels(getattr(args, "goal_channel", []) or [])
    if goal_topics and synthetic_demo:
        raise ValueError("synthetic demo has no goal channels")
    contract = PhysicalDatasetContract(
        gripper_type=args.gripper_type,
        action_source=ActionSourceKind(args.action_source),
        state_has_velocity=args.state_has_velocity,
        action_lookahead_steps=args.action_lookahead_steps,
        task_id=task_definition.task_id,
        task_definition=task_definition,
        recording_purpose=purpose,
        goal_channels=tuple(goal_topics),
        **library_snapshot_fields(args.task_registry),
    )
    path = dataset_path if dataset_path is not None else args.dataset_path
    if path is None:
        if not args.smoke:
            raise SystemExit("--dataset-path is required unless --smoke is used")
        path = Path(tempfile.gettempdir()) / "synria-smoke-unopened" / "dataset"
    provenance = None
    if synthetic_demo:
        if args.state_source not in (None, SYNTHETIC_DEMO):
            raise ValueError("synthetic demo must not declare a physical state source")
    elif simulation and args.state_source != "isaac_simulation":
        raise ValueError("simulation must declare the isaac_simulation state source")
    if not synthetic_demo:
        provenance = StateSourceProvenance(
            args.state_source, args.follower_topic,
            guarded_command_topics(tuple(args.guard_command_topic)),
        )
    return PhysicalRecorderConfig(
        dataset_path=path, repo_id=args.repo_id, contract=contract, fps=args.fps,
        image_width=args.image_width, image_height=args.image_height,
        smoke=args.smoke, state_source_provenance=provenance,
        input_provenance=getattr(args, "input_provenance", None),
        input_monitor=getattr(args, "input_monitor", None),
    )


@contextmanager
def build_recording_session(
    args: argparse.Namespace, *, synthetic_demo: bool = False, simulation: bool = False,
    clock: Callable[[], float] | None = None,
    preflight: Callable[[str, dict[str, Any]], None] | None = None,
    injected_action_source: ActionSource | None = None,
    injected_follower: StateSource | None = None,
) -> Iterator[PhysicalEpisodeRecorder]:
    """Own the single recording construction path and close partial startups safely.

    Physical construction always measures callbacks, validates state fields and
    queries the command graph before opening the writer or cameras. Explicit
    demo construction can only generate a nonqualifying synthetic dataset.
    ``injected_action_source`` replaces the leader or next-state source with a
    caller's own, which the simulation demonstration engine uses to record the
    staged executor's commands as leader-type actions; it is refused outside the
    simulation lane so no physical dataset can carry a synthetic action. The synthetic
    demo accepts one as well, with ``injected_follower`` replacing its synthetic arm
    state, so the phone teleop demo records its scripted phone's targets end to end;
    a demo dataset is never qualifying.
    """
    @contextmanager
    def checked(name: str, **details: Any) -> Iterator[None]:
        """Report the actual construction check without changing its refusal semantics."""
        try:
            yield
        except BaseException as error:
            if preflight is not None:
                try:
                    preflight(name, {**details, "passed": False, "message": str(error)})
                except Exception:
                    pass  # Preserve the original preflight refusal and owned cleanup.
            raise
        else:
            if preflight is not None:
                try:
                    preflight(name, {**details, "passed": True})
                except Exception as error:
                    print(f"Preflight observer failed: {error}", file=sys.stderr)

    with checked("configuration", source_kind=(SYNTHETIC_DEMO if synthetic_demo else
                                              SIMULATION if simulation else "physical")):
        config = recording_config_from_args(args, synthetic_demo=synthetic_demo,
                                            simulation=simulation)
    contract = config.contract
    with ExitStack() as session_cleanup:
        if args.smoke:
            temporary_path = session_cleanup.enter_context(
                tempfile.TemporaryDirectory(prefix="synria-d1-smoke-")
            )
            config = replace(config, dataset_path=Path(temporary_path) / "dataset")
        config.require_outside_repository(Path(__file__).resolve().parents[1])
        with ExitStack() as startup_cleanup:
            source_clock = time.monotonic if clock is None else clock
            follower: StateSource
            if synthetic_demo:
                from synria_lerobot.console.demo import SyntheticFrameSource, SyntheticStateSource

                follower = (injected_follower if injected_follower is not None
                            else SyntheticStateSource(config, clock=source_clock))
            else:
                if injected_follower is not None:
                    raise ValueError("an injected arm state is synthetic-demo only")
                with checked("state_source", topic=args.follower_topic):
                    physical_follower = RosJointStateSource(
                        args.follower_topic, node_name="synria_d1_follower_state",
                        state_has_velocity=contract.state_has_velocity,
                        first_sample_timeout_s=args.state_startup_timeout_s,
                    )
                    follower = physical_follower
            startup_cleanup.callback(_close_all, follower.close)
            if not synthetic_demo:
                # Constructor lookup stays late-bound for fake-source callers.
                with checked("state_rate", requested_fps=config.fps):
                    measurement = physical_follower.measure_rate()
                    if not measurement.meets_requested_rate(config.fps):
                        raise ValueError(
                            f"requested {config.fps:g} fps exceeds measured joint state rate "
                            f"{measurement.rate_hz:.3f} Hz ({measurement.message_count} "
                            f"callbacks in {measurement.duration_s:.2f} s)"
                        )
                    if preflight is not None:
                        preflight("state_rate_evidence", {"passed": True, **asdict(measurement)})
                with checked("velocity", required=contract.state_has_velocity):
                    contract.prepare_state(follower.read())
                assert config.state_source_provenance is not None
                topics = config.state_source_provenance.guarded_command_topics
                with checked("command_publishers", topics=list(topics)):
                    physical_follower.require_no_command_publishers(topics)
                if preflight is not None:
                    for topic in topics:
                        preflight(f"command_topic:{topic}", {"passed": True, "topic": topic})
                config = replace(config, state_rate_measurement=measurement)
                print(
                    f"Measured {measurement.rate_hz:.3f} joint states/s from "
                    f"{measurement.message_count} callbacks over {measurement.duration_s:.3f} s."
                )
            with checked("dataset_lock_and_recovery", dataset_path=str(config.dataset_path)):
                writer = LeRobotDatasetWriter(config)
            startup_cleanup.callback(_close_all, writer.finalize)
            action_source: ActionSource
            if injected_action_source is not None:
                if not (simulation or synthetic_demo):
                    raise ValueError("an injected action source is simulation-lane or "
                                     "synthetic-demo only")
                action_source = injected_action_source
            elif contract.action_source is ActionSourceKind.LEADER:
                leader_state: StateSource
                if synthetic_demo:
                    leader_state = SyntheticStateSource(config, clock=source_clock)
                else:
                    leader_state = RosJointStateSource(
                        args.leader_topic, node_name="synria_d1_leader_state",
                        state_has_velocity=False,
                        first_sample_timeout_s=args.state_startup_timeout_s,
                    )
                startup_cleanup.callback(_close_all, leader_state.close)
                action_source = LeaderActionSource(leader_state)
            else:
                action_source = NextStateActionSource()
            wrist: FrameSource
            if synthetic_demo:
                wrist = SyntheticFrameSource("wrist", config, clock=source_clock)
            elif simulation:
                with checked("wrist_camera", source_id=args.wrist_camera):
                    wrist = RosImageFrameSource(
                        args.wrist_camera, node_name="synria_sim_wrist_image",
                        width=config.image_width, height=config.image_height,
                    )
            else:
                with checked("wrist_camera", source_id=args.wrist_camera):
                    wrist = OpenCVFrameSource(
                        args.wrist_camera, width=config.image_width, height=config.image_height
                    )
            startup_cleanup.callback(_close_all, wrist.close)
            front: FrameSource
            if synthetic_demo:
                front = SyntheticFrameSource("front", config, clock=source_clock)
            elif simulation:
                with checked("front_camera", source_id=args.front_camera):
                    front = RosImageFrameSource(
                        args.front_camera, node_name="synria_sim_front_image",
                        width=config.image_width, height=config.image_height,
                    )
            else:
                with checked("front_camera", source_id=args.front_camera):
                    front = OpenCVFrameSource(
                        args.front_camera, width=config.image_width, height=config.image_height
                    )
            startup_cleanup.callback(_close_all, front.close)
            goal_source: GoalSource | None = None
            if contract.goal_channels:
                goal_topics = parse_goal_channels(args.goal_channel)
                with checked("goal_channels", topics=goal_topics):
                    goal_source = RosGoalSource(contract.goal_channels, goal_topics)
                startup_cleanup.callback(_close_all, goal_source.close)
            recorder = PhysicalEpisodeRecorder(
                config=config,
                state_source=follower,
                action_source=action_source,
                wrist_source=wrist,
                front_source=front,
                writer=writer,
                clock=source_clock,
                goal_source=goal_source,
            )
            session_cleanup.callback(_close_all, recorder.close)
            startup_cleanup.pop_all()
        yield recorder


def physical_main() -> int:  # pragma: no cover
    """Run the reference terminal surface using the shared read-only builder."""
    args = _parse_physical_args()
    dataset_path = args.dataset_path

    def remember_dataset_path(name: str, result: dict[str, Any]) -> None:
        """Retain the builder's actual root for output, including temporary smoke paths."""
        nonlocal dataset_path
        if name == "dataset_lock_and_recovery" and result.get("passed"):
            dataset_path = Path(result["dataset_path"])

    with build_recording_session(args, preflight=remember_dataset_path) as recorder:
        result = run_operator_loop(recorder)
        print(
            json.dumps(
                {
                    **asdict(result),
                    "dataset_path": str(dataset_path),
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(physical_main())
