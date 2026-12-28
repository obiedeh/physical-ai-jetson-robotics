"""Own console sessions and launch a local browser without controlling the robot.

The console records takes; it never commands the physical arm. Its simulation mode
records the Isaac twin driven either by the leader arm or, with ``--phone``, by a
handheld phone through :mod:`synria_lerobot.console.phone`, whose bridge publishes joint
targets on the sim-only topic the scene mirrors. That bridge is the console's only
publisher, and it can only address the twin.
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from physical_ai_lab.portable import board_label
from synria_lerobot.console.catalog import Catalog
from synria_lerobot.console.controller import RecordingController
from synria_lerobot.console.isaac import (
    PHONE_TARGET_TOPIC,
    IsaacSupervisor,
    launcher_from_config,
    sim_goal_channels,
)
from synria_lerobot.console.phone import (
    DEMO_RATE_HZ,
    DEMO_START_JOINTS_DEG,
    INPUT_LEADER_ARM,
    INPUT_PHONE,
    PHONE_MODES,
    SETTINGS_FILE,
    FixedStateReader,
    HebiPoseStream,
    LatestTargetSink,
    PhoneBridge,
    PhoneTeleopSettings,
    ScriptedPoseStream,
    SimTargetPublisher,
    WebXRPoseStream,
    load_mapper,
)
from synria_lerobot.console.playback import EpisodePlayback, confined_file, encode_rgb
from synria_lerobot.console.readiness import (
    ARM_CHECK_MISSING,
    ARM_CHECK_STATEMENT,
    CONFIRMATIONS,
    ISAAC_RECORD_HELP,
    PHONE_CHECK_STATEMENT,
    SIM_TOPICS,
    SIMULATION_CONFIRMATIONS,
    ReadinessReport,
    inspect_samples,
    require_distinct_cameras,
    runtime_dependencies,
)
from synria_lerobot.console.server import make_server
from synria_lerobot.console.timing import TimingSession
from synria_lerobot.recorder import (
    PhysicalEpisodeRecorder,
    RecordedPhysicalEpisode,
    build_recording_session,
    recording_config_from_args,
)
from synria_lerobot.task_planner import (
    ENVIRONMENT_VARIABLE,
    EXTERNAL_SOURCE,
    ExternalPlanner,
    chain_check,
    describe_rules,
    plan_goal,
    slug,
    validate_breakdown,
)
from synria_lerobot.task_registry import (
    DEFAULT_SMOKE_WINDOW_S,
    LIBRARY_SNAPSHOT_VERSION,
    TaskDefinition,
    is_library_task_id,
    library_snapshot_fields,
    load_task_registry,
    load_task_source,
    validate_smoke_window,
)

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = REPOSITORY / "config" / "synria_tasks.json"
GUIDE_DOCUMENTS = {
    "runbook": "docs/ludo_flagship/D1_OPERATOR_RUNBOOK.md",
    "protocol": "docs/ludo_flagship/D1_DATASET_PROTOCOL.md",
    "decisions": "docs/ludo_flagship/DECISIONS.md",
    "safety": "reports/synria/phase0a_safety_recovery.md",
    "first-motion": "reports/synria/first_safe_motion.md",
    "limits": "config/synria_limits.yaml",
}


def _scene_preview_source(topic: str) -> Any:
    """A read-only subscriber for the sim's side view, shown on the page and never recorded."""
    from synria_lerobot.recorder import RosImageFrameSource

    return RosImageFrameSource(topic, node_name="synria_console_scene_preview")


def _joint_state_source(topic: str) -> Any:
    """The recorder's own read-only joint-state subscriber, for timing on the bench."""
    from synria_lerobot.recorder import RosJointStateSource

    return RosJointStateSource(topic, node_name="synria_console_timer",
                               first_sample_timeout_s=10.0)


def library_task_definition(task: dict[str, Any]) -> TaskDefinition:
    """Build the exact task snapshot the recorder binds from a library task row."""
    window = task.get("episode_window") or {"min_episode_s": None, "max_episode_s": None}
    return TaskDefinition(
        task["task_id"], task["instruction"], task["success_rule"],
        tuple(task["scene_before_take"]), window.get("min_episode_s"), window.get("max_episode_s"),
    )


PRIVATE_SETTINGS = frozenset({"follower_serial", "leader_serial", "follower_usb_id"})


def smoke_episode_facts(episode: RecordedPhysicalEpisode, fps: float) -> dict[str, Any]:
    """Frame and camera delivery facts for one smoke episode, computed from its frames.

    Expected frames are the requested rate times the capture duration; dropped frames are
    the shortfall. Each camera's delivered rate counts distinct frame timestamps, so a
    camera that stalled while the loop kept sampling shows repeated frames rather than a
    full rate.
    """
    frames = episode.frames
    duration = episode.duration_s
    expected = int(round(duration * fps)) if duration > 0 else 0

    def camera(name: str) -> dict[str, Any]:
        """Distinct frames, delivered rate and repeats for one camera."""
        distinct = len({getattr(frame, name).monotonic_timestamp_s for frame in frames})
        return {
            "distinct_frames": distinct,
            "delivered_fps": round(distinct / duration, 3) if duration > 0 else 0.0,
            "repeated_frames": len(frames) - distinct,
        }

    return {
        "frame_count": len(frames), "duration_s": duration, "requested_fps": fps,
        "achieved_sample_rate_hz": episode.achieved_sample_rate_hz,
        "expected_frame_count": expected,
        "dropped_frames": max(0, expected - len(frames)),
        "wrist_camera": camera("wrist"), "front_camera": camera("front"),
    }


def _git_sha() -> str:
    """Capture the local software revision without reading any robot or remote service."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def list_cameras(directory: Path = Path("/dev/v4l/by-id")) -> dict[str, Any]:
    """List stable camera identifiers without opening devices or querying their drivers."""
    if not directory.is_dir():
        return {"cameras": [], "message": "No stable /dev/v4l/by-id camera entries are available."}
    return {"cameras": sorted(str(item) for item in directory.iterdir()), "message": ""}


def list_serial_connections(directory: Path = Path("/dev/serial/by-id")) -> dict[str, Any]:
    """List OS connection identities without opening ports or identifying a physical arm."""
    devices = sorted(str(item) for item in directory.iterdir()) if directory.is_dir() else []
    return {"connections": devices, "message": (
        "USB connection IDs only; association with the follower is unverified. "
        "These are not manufacturer arm serial numbers."
        if devices else "No stable USB serial connection IDs are available on this host."
    )}


def local_follower_serials(workspace: Path) -> list[str]:
    """Read private, operator-registered manufacturer serial choices outside the repository."""
    path = workspace / "follower_serial_options.json"
    if path.is_symlink() or not path.exists():
        return []
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    if not isinstance(values, list):
        return []
    return sorted({value.strip() for value in values
                   if isinstance(value, str) and 0 < len(value.strip()) <= 128},
                  key=str.casefold)


class WorkspaceLock:
    """Hold an exclusive workspace marker and never silently remove another instance's lock."""

    def __init__(self, workspace: Path) -> None:
        """Acquire the console-only sibling lock before opening its catalog."""
        workspace.mkdir(parents=True, exist_ok=True)
        self.path = workspace / ".console.lock"
        self.token = secrets.token_hex(24)
        try:
            with self.path.open("x", encoding="utf-8") as output:
                output.write(self.token)
        except FileExistsError as error:
            raise RuntimeError("another console owns this workspace; preserve its lock") from error

    def close(self) -> None:
        """Release only this instance's unchanged marker, retaining unexplained locks."""
        if self.path.is_symlink() or self.path.read_text(encoding="utf-8") != self.token:
            raise RuntimeError("workspace lock changed; refusing to remove it")
        self.path.unlink()


class ConsoleService:
    """Coordinate catalog facts and one recorder context; browser clients own no capture state."""

    def __init__(
        self, workspace: Path, *, demo: bool = False, simulation: bool = False,
        registry: Path = DEFAULT_REGISTRY, min_free_bytes: int = 1_000_000_000,
        builder: Callable[..., AbstractContextManager[PhysicalEpisodeRecorder]] = (
            build_recording_session
        ),
        controller_factory: Callable[..., RecordingController] = RecordingController,
        playback: EpisodePlayback | None = None, clock: Callable[[], float] = time.monotonic,
        planner: ExternalPlanner | None = None,
        isaac: IsaacSupervisor | None = None,
        timing_source_factory: Callable[[str], Any] | None = None,
        timing_poll_s: float = 0.02,
        scene_source: Callable[[str], Any] = _scene_preview_source,
        phone: str | None = None, phone_model: str = "generic",
        phone_forward_yaw_deg: float = 0.0, phone_gripper_type: str = "50mm",
        phone_bridge_factory: Callable[[ConsoleService], PhoneBridge] | None = None,
    ) -> None:
        """Inject fake builders or clocks while retaining the production construction path.

        ``phone`` makes the phone the input: ``ios`` or ``android`` in simulation, ``demo``
        (a scripted phone) in the synthetic demo. The phone bridge runs for the console's
        lifetime and is closed with it; ``phone_bridge_factory`` replaces it in tests.

        ``scene_source`` builds the simulation's preview-only side view subscriber; tests
        pass a fake so no ROS context is needed.
        """
        resolved = workspace.resolve()
        broad = {Path(resolved.anchor), Path.home().resolve(), Path.cwd().resolve()}
        if (workspace.is_symlink() or resolved in broad or resolved == REPOSITORY
                or REPOSITORY in resolved.parents):
            raise ValueError("console workspace must be outside the repository and not a symlink")
        if type(min_free_bytes) is not int or min_free_bytes <= 0:
            raise ValueError("free disk floor must be a positive integer")
        if not registry.is_file() or not (REPOSITORY / "config/synria_limits.yaml").is_file():
            raise ValueError(
                "console requires the repository config files; use an editable repository "
                "installation in the dedicated recording environment"
            )
        if demo and simulation:
            raise ValueError("demo and simulation are distinct launch modes")
        if phone is not None:
            if phone not in PHONE_MODES:
                raise ValueError(f"phone must be one of {', '.join(PHONE_MODES)}")
            if phone == "demo" and not demo:
                raise ValueError("the scripted phone runs in the synthetic demo only (--demo)")
            if phone != "demo" and not simulation:
                raise ValueError("a real phone drives the Isaac twin only (--simulation); the "
                                 "console never moves the physical arm")
        self.phone = phone
        self.phone_model = phone_model
        self.phone_forward_yaw_deg = float(phone_forward_yaw_deg)
        self.phone_gripper_type = phone_gripper_type
        self.input_source = INPUT_PHONE if phone else INPUT_LEADER_ARM
        self.phone_bridge: PhoneBridge | None = None
        self._phone_sink: LatestTargetSink | None = None
        self.workspace = resolved
        self.demo = demo
        self.simulation = simulation
        self.source_kind = "synthetic_demo" if demo else "simulation" if simulation else "physical"
        self.registry = registry
        self.min_free_bytes = min_free_bytes
        self.builder = builder
        self._scene_source = scene_source
        self._scene_preview: Any = None
        self.controller_factory = controller_factory
        self.clock = clock
        self.playback = playback or EpisodePlayback()
        self.planner = planner
        # Simulation only: the Isaac record mode supervisor, with the launcher path from the
        # environment or the workspace, never from the repository. Injected in tests.
        self.isaac = isaac
        if self.isaac is None and simulation:
            self.isaac = IsaacSupervisor(resolved, resolved / "isaac-logs",
                                         launcher=launcher_from_config(resolved),
                                         scene_input="phone" if phone else "leader")
        self._timing_source_factory = timing_source_factory or _joint_state_source
        self._timing_poll_s = timing_poll_s
        self._timing: TimingSession | None = None
        self._lock = threading.RLock()
        self._workspace_lock = WorkspaceLock(resolved)
        catalog = None
        try:
            catalog = Catalog(resolved, repository=REPOSITORY)
            self.catalog = catalog
            self.catalog.reconcile()
        except BaseException:
            try:
                if catalog is not None:
                    catalog.close()
            finally:
                self._workspace_lock.close()
            raise
        self.controller: RecordingController | None = None
        self._context: AbstractContextManager[PhysicalEpisodeRecorder] | None = None
        self._recorder: PhysicalEpisodeRecorder | None = None
        self._active: dict[str, Any] | None = None
        self._run_id: int | None = None
        self._smoke_episodes: list[dict[str, Any]] = []
        self._smoke_started_utc: str | None = None
        self._preflight: dict[str, Any] = {}
        self.readiness = ReadinessReport(clock, demo=demo, simulation=simulation)
        # Set by the launcher: False for a loopback console, which needs no launch token.
        self.token_required = True
        self._closed = False
        self.quit_requested = threading.Event()
        if phone is not None:
            try:
                self.phone_bridge = (phone_bridge_factory or _production_phone_bridge)(self)
            except BaseException:
                self.catalog.close()
                self._workspace_lock.close()
                raise

    def _settings(
        self, payload: dict[str, Any], *, smoke: bool = False, diagnostic: bool = False,
    ) -> dict[str, Any]:
        """Validate shared settings; only no-episode diagnostics may omit recording metadata.

        Diagnostic scope is selected internally, never accepted from form input.
        Session creation and disposable episode recording still require identity
        and starting power documentation as well as all source safety checks.
        """
        allowed = {
            "name", "task_id", "gripper_type", "state_source", "follower_topic",
            "action_source", "action_lookahead_steps", "fps", "image_width", "image_height",
            "wrist_camera", "front_camera", "guard_command_topic", "state_has_velocity",
            "leader_topic", "state_startup_timeout_s", "operator", "follower_serial",
            "leader_serial", "scene", "power_state_start", "target_episodes", "notes",
            "follower_usb_id", "arm_checked", "practice_seconds",
        }
        if set(payload) - allowed:
            raise ValueError("unknown session settings; paths and task windows are server-owned")
        if "practice_seconds" in payload and not smoke:
            raise ValueError("practice run length applies to practice runs only; session take "
                             "windows are registered with the task")
        required = ["name", "task_id", "gripper_type", "fps", "operator", "scene"]
        if not self.demo and not self.simulation:
            required += ["state_source", "wrist_camera", "front_camera"]
            if not diagnostic:
                required += ["follower_serial", "power_state_start"]
        missing = [key for key in required
                   if key not in payload or str(payload[key]).strip() == ""]
        if missing:
            raise ValueError("Required fields are missing: " + ", ".join(missing)
                             + ". A USB connection ID does not replace the manufacturer serial.")
        if type(payload.get("state_has_velocity", False)) is not bool:
            raise ValueError("velocity mode must be a boolean")
        defaults: dict[str, Any] = {
            "follower_topic": "/joint_states", "action_source": "next_state",
            "action_lookahead_steps": 1, "image_width": 224, "image_height": 224,
            "guard_command_topic": [], "state_has_velocity": False,
            "leader_topic": "/leader/joint_states", "state_startup_timeout_s": 10.0,
        }
        settings = {**defaults, **{key: value for key, value in payload.items() if key in {
            *defaults, "task_id", "gripper_type", "fps", "state_source", "wrist_camera",
            "front_camera",
        }}}
        if self.demo:
            settings.update(state_source="synthetic_demo", wrist_camera="synthetic:wrist",
                            front_camera="synthetic:front")
            if self.phone_bridge is not None:
                # The scripted phone's targets are the action, read as a leader-type source.
                settings.update(action_source="leader", **self._phone_settings())
        elif self.simulation:
            # Sim sources are fixed by the launch mode: the Isaac record topics for state and
            # images, the real follower's /joint_states as the leader-type action.
            settings.update(state_source="isaac_simulation", wrist_camera=SIM_TOPICS["wrist"],
                            front_camera=SIM_TOPICS["front"], follower_topic=SIM_TOPICS["state"],
                            action_source="leader", leader_topic=SIM_TOPICS["action"],
                            goal_channel=sim_goal_channels(str(settings["task_id"])))
            if self.phone_bridge is not None:
                # The phone's targets on the sim-only topic are the leader-type action, so
                # phone takes meet the same timing, freshness and limit gates.
                settings.update(leader_topic=PHONE_TARGET_TOPIC, **self._phone_settings())
            if not diagnostic:
                # The one operator duty in simulation: the real leader still moves the real
                # follower, or, with the phone, the physical arm takes no part. The statement
                # and the time it was ticked go into the session.
                if payload.get("arm_checked") is not True:
                    raise ValueError(ARM_CHECK_MISSING)
                settings.update(arm_checked=True, arm_checked_statement=self.arm_check_statement,
                                arm_checked_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        elif payload.get("follower_usb_id"):
            connection = payload["follower_usb_id"]
            if not isinstance(connection, str) or connection not in list_serial_connections()[
                "connections"
            ]:
                raise ValueError("Selected USB connection ID is unavailable; refresh the list")
            settings["follower_usb_id"] = connection
        timeout = settings["state_startup_timeout_s"]
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("state startup wait must be positive and finite")
        if smoke:
            settings["practice_seconds"] = validate_smoke_window(
                payload.get("practice_seconds", DEFAULT_SMOKE_WINDOW_S))
        if not isinstance(settings["guard_command_topic"], list):
            raise ValueError("guarded topics must be a list of absolute topic names")
        self._require_phone_compatible(settings)
        self._config(settings, "local/console-validation", self.workspace / "validation", smoke)
        return settings

    @property
    def arm_check_statement(self) -> str:
        """The one simulation confirmation, worded for this console's input."""
        return PHONE_CHECK_STATEMENT if self.phone_bridge is not None else ARM_CHECK_STATEMENT

    def _require_phone_compatible(self, settings: dict[str, Any]) -> None:
        """A phone session's gripper and rate must match what the bridge was launched for.

        The bridge bounds the gripper target by the launch's gripper stroke, so a session
        with the other gripper would fail the joint-limit gate on every take; and the
        bridge must publish at least twice per dataset frame, as the sim topics do.
        """
        if self.phone_bridge is None:
            return
        if settings.get("gripper_type") != self.phone_gripper_type:
            raise ValueError(f"This phone console was launched for the {self.phone_gripper_type} "
                             f"gripper; choose it, or relaunch with --phone-gripper "
                             f"{settings.get('gripper_type')}")
        rate = float(self.phone_bridge.mapper.settings.rate_hz)
        if float(settings["fps"]) > rate / 2:
            raise ValueError(f"The phone publishes {rate:g} targets per second; record at "
                             f"{rate / 2:g} fps or less")

    def _phone_settings(self) -> dict[str, Any]:
        """Session settings naming the phone input; its provenance goes into every take."""
        assert self.phone_bridge is not None
        provenance = self.phone_bridge.provenance()
        return {"input_source": INPUT_PHONE, "phone_os": provenance["phone_os"],
                "phone_model": provenance["phone_model"], "input_provenance": provenance}

    def _phone_injection(self) -> dict[str, Any]:
        """For the scripted-phone demo, the builder's action and arm state come from the bridge."""
        if not (self.demo and self._phone_sink is not None):
            return {}
        from synria_lerobot.recorder import LeaderActionSource

        return {"injected_action_source": LeaderActionSource(self._phone_sink.leader()),
                "injected_follower": self._phone_sink.follower()}

    def _require_current_input(self, settings: dict[str, Any]) -> None:
        """Refuse to reopen a session recorded with another input than this launch's."""
        stored = (settings.get("input_source", INPUT_LEADER_ARM), settings.get("phone_os"))
        current = (self.input_source, self.phone)
        if stored != current:
            def words(item: tuple[str, Any]) -> str:
                return f"the {item[1]} phone" if item[0] == INPUT_PHONE else "the leader arm"
            raise ValueError(f"This session records {words(stored)}; this console was launched "
                             f"for {words(current)}. Relaunch the console for that input or "
                             "start a new session.")

    def _task_source(self, task_id: Any, version: int | None = None) -> Path:
        """The file the recorder reads a task from: the registry, or a library snapshot.

        A snapshot is written once per task version under the workspace and never edited,
        so a dataset keeps pointing at the exact version it was recorded against.
        """
        if not is_library_task_id(task_id):
            return self.registry
        task = self.catalog.library_task(task_id, version)
        goal = self.catalog.goal(task["goal"])
        path = self.workspace / "library-snapshots" / f"{task_id}-v{task['version']}.json"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": LIBRARY_SNAPSHOT_VERSION, "task_source": "library",
                "goal_id": goal["id"], "goal_title": goal["title"],
                "library_version": task["version"], "chain_position": task["chain_position"],
                "task": library_task_definition(task).as_dict(),
            }
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
            temporary.replace(path)
        return path

    def _args(
        self, settings: dict[str, Any], repo_id: str, dataset: Path, smoke: bool,
        task_source: Path | None = None,
    ) -> argparse.Namespace:
        """Restore one canonical CLI-compatible namespace from immutable session settings."""
        return argparse.Namespace(
            **settings, task_registry=task_source or self._task_source(settings.get("task_id")),
            repo_id=repo_id, dataset_path=dataset, smoke=smoke,
            # The live phone bridge, whose counters each take saves; never stored.
            input_monitor=self.phone_bridge,
        )

    def _config(
        self, settings: dict[str, Any], repo_id: str, dataset: Path, smoke: bool,
    ) -> Any:
        """Use the recorder's configuration factory rather than copying its contract checks."""
        return recording_config_from_args(
            self._args(settings, repo_id, dataset, smoke), synthetic_demo=self.demo,
            simulation=self.simulation,
        )

    def check_readiness(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run an explicitly authorized disposable connection probe, never an episode.

        This uses the exact recorder builder and its graph/rate checks. An unset
        task window may be diagnosed under disposable purpose but never becomes
        qualifying-ready. Live session ownership and recording remain untouched.
        """
        from synria_lerobot.quality_gates import load_limits

        if self.controller is not None:
            raise RuntimeError("Close the current sources before checking new-session connections")
        if set(payload) != {"settings", "confirmations"} or not all(
            isinstance(payload[name], dict) for name in payload
        ):
            raise ValueError("readiness requires settings and explicit operator confirmations")
        report = self.readiness
        report.begin()
        report.form_settings = dict(payload["settings"])
        try:
            self.catalog.record_event(None, "readiness_started", {
                "operator": payload["settings"].get("operator", ""),
                "confirmations": payload["confirmations"], "demo": self.demo,
                "simulation": self.simulation,
            })
            confirmations = payload["confirmations"]
            wanted = ({} if self.demo else SIMULATION_CONFIRMATIONS if self.simulation
                      else CONFIRMATIONS)
            confirmed = self.demo or (
                set(confirmations) == set(wanted)
                and all(value is True for value in confirmations.values())
            )
            report.check("operator_safety", confirmed,
                         "Synthetic only" if self.demo else
                         ("Operator confirmed the arm check: " + self.arm_check_statement
                          if confirmed and self.simulation else
                          "Operator confirmed the runbook safety and physical connection checklist"
                          if confirmed else
                          ARM_CHECK_MISSING if self.simulation else
                          "All physical safety confirmations are required"))
            if not confirmed:
                raise ValueError(ARM_CHECK_MISSING if self.simulation else
                                 "Confirm the physical safety checklist before opening sources")
            if self.simulation and self.isaac is not None and self.isaac.launcher is not None:
                # Isaac record mode is detected, not declared: the sources are only opened once
                # the supervisor sees a record-mode instance publishing at rate.
                isaac_state = self.isaac.state()
                if isaac_state["status"] != "running":
                    report.check("isaac_record_mode", False, ISAAC_RECORD_HELP,
                                 details={"isaac": isaac_state["label"]})
                    raise ValueError("Start Isaac record mode first; the checks run by themselves "
                                     "once it is running")
                report.check("isaac_record_mode", True, "Isaac record mode is running (detected)")
            if self.simulation:
                report.not_applicable(
                    "recording_metadata",
                    "Not applicable in simulation: follower serial and power state describe the "
                    "real arm and are not recorded for sim takes")
                missing_metadata = []
            else:
                missing_metadata = [] if self.demo else [
                    name for name in ("follower_serial", "power_state_start")
                    if not str(payload["settings"].get(name, "")).strip()
                ]
                report.check("recording_metadata", not missing_metadata,
                             "Required before recording: " + ", ".join(missing_metadata)
                             + ". Connection checks can continue; unknown values are not "
                             "inferred." if missing_metadata
                             else "Recording identity and power fields supplied")
            try:
                settings = self._settings(payload["settings"], smoke=not self.demo,
                                          diagnostic=True)
            except (ValueError, RuntimeError) as error:
                report.check("form_configuration", False, str(error))
                raise
            report.check("form_configuration", True, "Shared recorder settings validated")
            try:
                self._config(settings, "local/readiness", self.workspace / "unused", False)
                report.check("qualifying_configuration", True, "Task contract configured")
            except (ValueError, RuntimeError) as error:
                report.check("qualifying_configuration", False, str(error))
            limits = load_limits(REPOSITORY / "config" / "synria_limits.yaml")
            if self.simulation:
                report.not_applicable(
                    "limits_verification",
                    "Not applicable in simulation: operator limit verification is a real-arm "
                    "fact; the joint limit gate still applies to every sim sample")
            else:
                report.check("limits_verification", self.demo or limits.verified,
                             "Synthetic only" if self.demo else
                             ("Operator verification recorded" if limits.verified else
                              "limits unverified by operator; qualifying collection is "
                              "not ready"))
            free = shutil.disk_usage(self.workspace).free
            report.check("disk_space", free >= self.min_free_bytes,
                         "Available recording workspace space", remaining=free,
                         minimum=self.min_free_bytes)
            if free < self.min_free_bytes:
                raise ValueError("Free disk space is below the recording floor")
            if self.simulation:
                if settings["wrist_camera"] == settings["front_camera"]:
                    raise ValueError("Sim wrist and overhead image topics must differ")
                report.check("camera_mapping", True,
                             f"Sim image topics {settings['wrist_camera']} "
                             f"and {settings['front_camera']}")
            else:
                if not self.demo:
                    available = list_cameras()["cameras"]
                    camera_keys = ("wrist_camera", "front_camera")
                    if any(settings[key] not in available for key in camera_keys):
                        raise ValueError("Select two available stable camera IDs; refresh mapping")
                    require_distinct_cameras(settings["wrist_camera"], settings["front_camera"])
                report.check("camera_mapping", True,
                             "Distinct identities selected; no auto-mapping")
            dependencies = runtime_dependencies(demo=self.demo)
            report.check("runtime_dependencies", all(dependencies.values()),
                         "Recording environment dependency availability", details=dependencies)
            if not all(dependencies.values()):
                raise ValueError("Recording dependencies are missing; use the runbook environment "
                                 "with robot-learning, vision, ffmpeg and ROS for physical sources")
            with tempfile.TemporaryDirectory(prefix=".readiness-", dir=self.workspace) as temporary:
                args = self._args(settings, "local/readiness", Path(temporary) / "dataset",
                                  not self.demo)
                report.launching("source_startup", "Opening read-only sources; no driver launch")
                with self.builder(args, synthetic_demo=self.demo, simulation=self.simulation,
                                  clock=self.clock, preflight=report.observe,
                                  **self._phone_injection()) as recorder:
                    report.check("source_startup", True, "Shared source preflight completed")
                    if self.simulation:
                        report.check("isaac_record_mode", True,
                                     "Isaac record mode is publishing the sim state and images")
                    inspect_samples(recorder, report, limits)
            report.check("cleanup", True, "Diagnostic sources closed; no episode started or saved")
        except Exception as error:
            isaac_missing = self.simulation and any(hint in str(error) for hint in (
                "No state sample received", "No image received", "no source sample"))
            # In simulation a silent sim topic is told in operator words; the topic and
            # timeout stay as a secondary technical detail.
            shown = ISAAC_RECORD_HELP if isaac_missing else str(error)
            facts = {"details": {"technical": str(error)}} if isaac_missing else {}
            if report.checks.get("source_startup", {}).get("status") == "launching":
                report.check("source_startup", False, shown, **facts)
            if isaac_missing:
                report.check("isaac_record_mode", False, ISAAC_RECORD_HELP, **facts)
            report.check("diagnostic", False, shown, **facts)
        finally:
            report.finish()
            self.catalog.record_event(None, "readiness_completed", report.snapshot())
        return report.snapshot()

    def create_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate the shared physical contract before committing a named session mirror."""
        settings = self._settings(payload)
        source = self._task_source(settings["task_id"])
        task = load_task_source(source)[settings["task_id"]]
        values = {key: payload.get(key, "") for key in (
            "name", "operator", "scene", "follower_serial", "leader_serial",
            "power_state_start", "notes",
        )}
        values.update(
            source_kind=self.source_kind,
            recording_purpose=("synthetic_demo" if self.demo else
                               "simulation" if self.simulation else "qualifying"),
            task_id=task.task_id, task_definition_sha256=task.sha256,
            settings=settings, target_episodes=int(payload.get("target_episodes", 100)),
            git_sha=_git_sha(), host=board_label(),
            repo_id=("local/synria-sim-" if self.simulation else "local/synria-console-")
            + secrets.token_hex(8),
        )
        binding = library_snapshot_fields(source)
        if binding:
            values.update(task_source="library", task_snapshot_path=str(source),
                          goal_id=binding["goal_id"], library_version=binding["library_version"],
                          chain_position=binding["chain_position"])
            # A version with a session bound to it is frozen; edits create the next version.
            self.catalog.freeze_library_task(task.task_id, binding["library_version"])
        return self.catalog.create_session(values)

    def _audit(self, kind: str, detail: dict[str, Any]) -> None:
        """Link controller events to the active session, or explicitly transient smoke context."""
        active = self._active
        session_id = active["id"] if active and active["id"] != "smoke" else None
        normalized = kind.replace(" ", "_")
        if normalized == "episode_saved" and session_id is not None:
            # The successful catalog callback already committed this event with its row.
            return
        self.catalog.record_event(session_id, normalized, detail, detail.get("episode_index"))

    def _saved(self, episode: RecordedPhysicalEpisode) -> dict[str, Any]:
        """Evaluate committed sidecars with existing gates before inserting catalog facts."""
        from synria_lerobot.quality_gates import (
            episode_quality_record,
            evaluate_episode,
            gate_config_for,
            load_limits,
        )

        assert self._recorder is not None and self._active is not None
        record = episode_quality_record(episode, fps=self._recorder.config.fps)
        report = evaluate_episode(
            record, load_limits(REPOSITORY / "config" / "synria_limits.yaml"),
            gate_config_for(record.recording_purpose, episode.min_episode_s,
                            episode.max_episode_s),
        ).as_dict()
        if self._active["id"] == "smoke":
            row = {**smoke_episode_facts(episode, self._recorder.config.fps),
                   "episode_index": episode.episode_index,
                   "operator_label": episode.operator_label.value,
                   "gate_passed": report["passed"], "failed_gates": report["failed_gates"]}
            self._smoke_episodes.append(row)
            return row
        return self.catalog.record_saved_episode(
            self._active["id"], episode.episode_index, capture_run=self._run_id,
            gate_report=report,
        )

    def _require_isaac_running(self) -> None:
        """In simulation, refuse to open sim sources until the supervisor sees record mode."""
        if self.simulation and self.isaac is not None and self.isaac.launcher is not None:
            if self.isaac.state()["status"] != "running":
                raise ValueError(ISAAC_RECORD_HELP)

    def _require_current_sim_layout(self, settings: dict[str, Any]) -> None:
        """Refuse a sim session whose stored topics are not this launch mode's recorded views.

        A session's settings are fixed when it is created. When the simulation's recorded
        views change, an older session would keep recording the old topics under the
        current labels, so it is refused in operator words and a new session is asked for.
        """
        stored = {name: settings.get(key) for name, key in (
            ("state", "follower_topic"), ("wrist", "wrist_camera"), ("front", "front_camera"))}
        current = {name: SIM_TOPICS[name] for name in stored}
        if stored != current:
            differing = ", ".join(f"{name} {stored[name]} (now {current[name]})"
                                  for name in stored if stored[name] != current[name])
            raise ValueError(
                "This session was created with an older simulation camera layout and cannot "
                f"be reopened: {differing}. Start a new session; its takes already saved stay "
                "as they are.")

    def open_session(self, session_id: str) -> dict[str, Any]:
        """Restore exact persisted settings and run the CLI's complete source preflight."""
        with self._lock:
            if self.controller is not None:
                raise RuntimeError("close the current capture run before opening another session")
            self._require_isaac_running()
            session = self.catalog.get_session(session_id)
            if session["status"] in {"trashed", "purged"}:
                raise RuntimeError("restore this session before opening it")
            if session["source_kind"] != self.source_kind:
                raise ValueError("session source kind differs from this launch mode")
            if self.simulation:
                self._require_current_sim_layout(session["settings"])
            self._require_current_input(session["settings"])
            self._require_phone_compatible(session["settings"])
            source = (Path(session["task_snapshot_path"]) if session.get("task_snapshot_path")
                      else self.registry)
            task = load_task_source(source)[session["task_id"]]
            if task.sha256 != session["task_definition_sha256"]:
                raise ValueError("stored task definition differs from its task source")
            self.catalog.reconcile(session_id)
            refreshed = self.catalog.get_session(session_id)
            if refreshed.get("recovery_blocked"):
                raise RuntimeError(refreshed.get("recovery_error", "recording recovery blocked"))
            return self._open(session, smoke=False)

    def _open(self, session: dict[str, Any], *, smoke: bool) -> dict[str, Any]:
        """Own source lifetime and preserve every actual preflight result, including refusals."""
        settings = session["settings"]
        source = (Path(session["task_snapshot_path"]) if session.get("task_snapshot_path")
                  else None)
        args = self._args(settings, session["repo_id"], Path(session["dataset_path"]), smoke,
                          task_source=source)
        check_names = (
            "configuration", "state_source", "state_rate", "state_rate_evidence", "velocity",
            "command_publishers", "dataset_lock_and_recovery", "wrist_camera", "front_camera",
        )
        self._preflight = {"status": "running", "checks": {
            name: {"status": "not run"} for name in check_names
        }}

        def observe_preflight(name: str, result: dict[str, Any]) -> None:
            """Retain builder-reported outcomes without inferring success for unrun checks."""
            self._preflight["checks"][name] = result

        context = self.builder(
            args, synthetic_demo=self.demo, simulation=self.simulation, clock=self.clock,
            preflight=observe_preflight, **self._phone_injection(),
        )
        try:
            recorder = context.__enter__()
        except BaseException as error:
            self._preflight.update(status="refused", error=str(error))
            self.catalog.record_event(
                None if smoke else session["id"], "preflight_refused", self._preflight,
            )
            if not smoke:
                refused_run = self.catalog.start_capture_run(
                    session["id"], git_sha=_git_sha(), host=board_label(),
                    preflight=self._preflight,
                )
                self.catalog.end_capture_run(refused_run, f"preflight refused: {error}")
            raise
        self._context, self._recorder, self._active = context, recorder, session
        if self.simulation:
            # The side view is for the operator's eyes only: its failure never blocks a session.
            try:
                self._scene_preview = self._scene_source(SIM_TOPICS["scene"])
            except Exception as error:  # noqa: BLE001
                self._scene_preview = None
                self.catalog.record_event(None, "scene_preview_unavailable", {"error": str(error)})
        if smoke:
            session["dataset_path"] = str(recorder.config.dataset_path)
        try:
            measurement = recorder.config.state_rate_measurement
            self._preflight.update(status="passed")
            free = shutil.disk_usage(self.workspace).free
            self._preflight["checks"]["free_disk_bytes"] = {
                "remaining": free, "minimum": self.min_free_bytes,
                "passed": free >= self.min_free_bytes,
            }
            if not smoke:
                self.catalog.set_busy(session["id"], True)
                self.catalog.update_session(session["id"], status="active")
                self._run_id = self.catalog.start_capture_run(
                    session["id"], git_sha=_git_sha(), host=board_label(),
                    preflight=self._preflight,
                    measured_state_rate=measurement.rate_hz if measurement else None,
                    callback_count=measurement.message_count if measurement else None,
                    maximum_gap=measurement.max_callback_gap_s if measurement else None,
                )
            else:
                self._smoke_started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
                self._audit("capture run started", {"recording_purpose": "disposable_smoke"})
            self.controller = self.controller_factory(
                recorder, emit_event=self._audit, on_saved=self._saved,
                min_free_bytes=self.min_free_bytes,
                disk_free=lambda: shutil.disk_usage(self.workspace).free,
            )
            self.controller.start_worker()
        except BaseException as error:
            self.close_session(reason=f"capture startup failed: {error}", force=True)
            raise
        return self.state()

    def close_session(self, *, reason: str = "operator closed", force: bool = False) -> None:
        """Finalize sources while refusing voluntary shutdown with memory-only pending frames."""
        with self._lock:
            if self.controller is None and self._context is None:
                return
            controller = self.controller
            if controller is not None and not force and controller.snapshot()["state"] not in {
                "idle", "closed",
            }:
                raise RuntimeError("pending frames must be saved or discarded before closing")
            errors: list[str] = []

            def attempt(action: Callable[[], Any]) -> None:
                """Attempt every independent cleanup while retaining all refusal messages."""
                try:
                    action()
                except BaseException as error:
                    errors.append(str(error))

            if controller is not None:
                attempt(lambda: controller.shutdown(reason, force=force))
            context = self._context
            if context is not None:
                attempt(lambda: context.__exit__(None, None, None))
            if self._run_id is not None:
                run_id = self._run_id
                exit_reason = reason + ("; cleanup errors: " + "; ".join(errors) if errors else "")
                attempt(lambda: self.catalog.end_capture_run(run_id, exit_reason))
            if self._active is not None and self._active["id"] == "smoke":
                dataset = Path(self._active["dataset_path"])
                disposed = not dataset.exists() and not dataset.is_symlink()
                if not disposed:
                    errors.append("disposable smoke dataset remains after cleanup")
                attempt(lambda: self.catalog.record_event(
                    None, "capture_run_ended", {
                        "recording_purpose": "disposable_smoke", "exit_reason": reason,
                        "disposal_succeeded": disposed, "cleanup_errors": list(errors),
                    },
                ))
                attempt(lambda: self._write_smoke_report(reason, disposed, list(errors)))
            if self._active is not None and self._active["id"] != "smoke":
                identity = self._active["id"]
                attempt(lambda: self.catalog.set_busy(identity, False))
                attempt(lambda: self.catalog.update_session(identity, status="closed"))
                if errors:
                    attempt(lambda: self.catalog.record_event(
                        identity, "capture_cleanup_failed", {"errors": list(errors)},
                    ))
            scene = self._scene_preview
            if scene is not None:
                attempt(scene.close)
            self._scene_preview = None
            self.controller = None
            self._context = self._recorder = self._active = None
            self._run_id = None
            self._smoke_episodes = []
            if errors:
                raise RuntimeError("capture cleanup failed: " + "; ".join(errors))

    def _write_smoke_report(self, exit_reason: str, disposed: bool,
                            cleanup_errors: list[str]) -> Path:
        """Write the smoke evidence file: settings, state rate, per-episode frame and camera facts.

        The file lands in the workspace under smoke-reports, never in the repository; the
        operator copies a physical one into reports/smoke to cite it. Serial numbers and USB
        ids are left out so the copy is safe to commit.
        """
        assert self._active is not None
        settings = {key: value for key, value in self._active["settings"].items()
                    if key not in PRIVATE_SETTINGS}
        recorder = self._recorder
        measurement = recorder.config.state_rate_measurement if recorder is not None else None
        ended = datetime.now(timezone.utc)
        report = {
            "kind": "synria_console_smoke_report",
            "recording_purpose": "disposable_smoke",
            "source_kind": self.source_kind,
            "evidence_class": ("physical capture" if self.source_kind == "physical"
                               else self.source_kind),
            "started_utc": self._smoke_started_utc,
            "ended_utc": ended.isoformat(timespec="seconds"),
            "git_sha": _git_sha(),
            "settings": settings,
            "state_rate_measurement": asdict(measurement) if measurement is not None else None,
            "episodes": list(self._smoke_episodes),
            "exit_reason": exit_reason,
            "disposal_succeeded": disposed,
            "cleanup_errors": cleanup_errors,
        }
        directory = self.workspace / "smoke-reports"
        directory.mkdir(parents=True, exist_ok=True)
        stamp = ended.strftime("%Y%m%dT%H%M%SZ")
        path = directory / f"smoke_{self.source_kind}_{stamp}.json"
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.catalog.record_event(None, "smoke_report_written", {
            "path": str(path), "episodes": len(self._smoke_episodes),
            "source_kind": self.source_kind,
        })
        return path

    def state(self) -> dict[str, Any]:
        """Return enough server-owned state to reconstruct the page after any reload."""
        status = self.controller.snapshot() if self.controller is not None else {"state": "closed"}
        active = self._active
        if active is not None and active["id"] != "smoke":
            active = self.catalog.get_session(active["id"])
        return {
            "demo": self.demo, "simulation": self.simulation, "source_kind": self.source_kind,
            "token_required": self.token_required,
            "active_session": active, "capture": status,
            "scene_preview": self._scene_preview is not None,
            "preflight": self._preflight,
            "free_disk_bytes": shutil.disk_usage(self.workspace).free,
            "min_free_bytes": self.min_free_bytes,
            "input_source": self.input_source,
            "arm_check_statement": self.arm_check_statement,
            "phone": self.phone_bridge.status() if self.phone_bridge is not None else None,
        }

    def _session(self, session_id: str) -> dict[str, Any]:
        """Resolve an opaque session identity, never a client-selected disk location."""
        if session_id == "smoke" and self._active is not None and self._active["id"] == "smoke":
            return self._active
        session = self.catalog.get_session(session_id)
        if session["status"] == "purged":
            raise FileNotFoundError("session was purged; only its tombstone remains")
        return session

    def task_choices(self) -> list[dict[str, Any]]:
        """Published tasks first, then library tasks grouped under their goal, for the dropdown."""
        choices = [{**task.as_dict(), "task_source": "registry", "group": "Built-in tasks",
                    "display_name": task.task_id.replace("_", " ").capitalize()}
                   for task in load_task_registry(self.registry).values()]
        for goal in self.catalog.goals():
            for task in goal["tasks"]:
                definition = library_task_definition(task)
                choices.append({
                    **definition.as_dict(), "task_source": "library", "group": goal["title"],
                    "display_name": (f"Optional: {task['name']}" if task.get("optional")
                                     else f"{task['chain_position']}. {task['name']}"),
                    "optional": bool(task.get("optional", False)), "name": task.get("name", ""),
                    "goal_id": goal["id"], "goal_title": goal["title"],
                    "library_version": task["version"], "chain_position": task["chain_position"],
                    "kind": task.get("kind"), "frozen": task["frozen"],
                    "start_state": task.get("start_state"), "end_state": task.get("end_state"),
                    "suggested_takes": task.get("suggested_takes"),
                })
        return choices

    def plan_goal(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Break a sentence down with the configured planner; nothing is saved here."""
        sentence = payload.get("sentence")
        if type(sentence) is not str or len(sentence) > 400:
            raise ValueError("type one sentence of up to 400 characters")
        answers = payload.get("answers", {})
        if type(answers) is not dict or any(
            type(key) is not str or type(value) is not str for key, value in answers.items()
        ):
            raise ValueError("answers must map question keys to short text")
        result = plan_goal(sentence, external=self.planner, answers=answers)
        response = result.as_dict()
        if result.breakdown is not None:
            response["warnings"] = [w.as_dict() for w in chain_check(result.breakdown)]
            response["proposed"] = self._proposed_ids(result.breakdown.goal.title,
                                                      len(result.breakdown.sub_tasks))
        return response

    def _proposed_ids(self, title: str, count: int) -> dict[str, Any]:
        """Stable ids for a goal and its sub-tasks, derived from the goal title."""
        goal_id = f"lib_{slug(title)}"
        return {"goal_id": goal_id,
                "task_ids": [f"{goal_id}_{position}" for position in range(1, count + 1)]}

    def save_goal(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate an edited breakdown and store it as library task versions."""
        if set(payload) != {"breakdown", "planner_source"}:
            raise ValueError("saving needs the breakdown and the planner source")
        breakdown = validate_breakdown(payload["breakdown"])
        source = payload["planner_source"]
        if source not in {"built-in planner", EXTERNAL_SOURCE, "operator"}:
            raise ValueError("unknown planner source")
        proposed = self._proposed_ids(breakdown.goal.title, len(breakdown.sub_tasks))
        goal = {"id": proposed["goal_id"], "title": breakdown.goal.title,
                "sentence": breakdown.goal.sentence, "rationale": breakdown.goal.rationale}
        sub_tasks = []
        for task_id, step in zip(proposed["task_ids"], breakdown.sub_tasks, strict=True):
            sub_tasks.append({"task_id": task_id, **step.as_dict(),
                              "episode_window": {"min_episode_s": None, "max_episode_s": None}})
        warnings = [w.as_dict() for w in chain_check(breakdown)]
        saved = self.catalog.save_goal(goal, sub_tasks, planner_source=source)
        return {"goal": saved, "warnings": warnings}

    def time_library_task(self, task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Store an operator-confirmed take window with the timing runs that proposed it."""
        if not is_library_task_id(task_id):
            raise ValueError("only library tasks are timed here; registry timing is reviewed")
        runs = payload.get("runs", [])
        if type(runs) is not list or len(runs) > 20:
            raise ValueError("timing runs must be a short list")
        low, high = payload.get("min_episode_s"), payload.get("max_episode_s")
        if (isinstance(low, bool) or isinstance(high, bool)
                or not isinstance(low, (int, float)) or not isinstance(high, (int, float))):
            raise ValueError("take window bounds must be numbers of seconds")
        return self.catalog.set_library_window(task_id, float(low), float(high), runs=runs)

    def start_timing(self, task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Time three to five moves from the arm feed; never while anything else owns the feed."""
        if self.demo:
            raise ValueError("Time it is not available in demo mode; it listens to the real arm")
        if not is_library_task_id(task_id):
            raise ValueError("only library tasks are timed here; registry timing is reviewed")
        self.catalog.library_task(task_id)
        topic = payload.get("topic", "/joint_states")
        if type(topic) is not str or not topic.startswith("/"):
            raise ValueError("the arm feed topic must be an absolute topic name")
        with self._lock:
            if self.controller is not None or self.readiness.running:
                raise RuntimeError("pause the session or wait for the setup check before timing")
            if self._timing is not None and self._timing.running:
                raise RuntimeError("a timing pass is already running")
            session = TimingSession(task_id, lambda: self._timing_source_factory(topic),
                                    poll_s=self._timing_poll_s)
            self._timing = session
            session.start()
            self.catalog.record_event(None, "timing_started", {"task_id": task_id, "topic": topic})
            return session.snapshot()

    def timing_status(self, task_id: str) -> dict[str, Any]:
        """Progress of the timing pass for this task, or nothing running."""
        session = self._timing
        if session is None or session.task_id != task_id:
            return {"task_id": task_id, "running": False, "phase": "not started", "runs": [],
                    "runs_wanted": "3 to 5", "proposed_window": None, "rest_learned": False,
                    "error": None}
        return session.snapshot()

    def stop_timing(self, task_id: str) -> dict[str, Any]:
        """Stop listening and release the arm feed subscription."""
        session = self._timing
        if session is not None and session.task_id == task_id:
            session.stop()
            self.catalog.record_event(None, "timing_stopped",
                                      {"task_id": task_id, "runs": len(session.timer.runs)})
        return self.timing_status(task_id)

    def confirm_timing(self, task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Store the window the operator confirmed, with the runs that proposed it."""
        session = self._timing
        runs = [run.as_dict() for run in session.timer.runs] if (
            session is not None and session.task_id == task_id
        ) else []
        if session is not None and session.task_id == task_id:
            session.stop()
        return self.time_library_task(task_id, {**payload, "runs": runs})

    def export_goal(self, goal_id: str) -> dict[str, Any]:
        """A registry-shaped JSON fragment of a goal's tasks for a reviewed commit."""
        goal = self.catalog.goal(goal_id)
        return {
            "note": "Library tasks exported for review. The published registry in "
                    "config/synria_tasks.json stays the source for evidence claims until a "
                    "reviewed commit adds these.",
            "goal": {"id": goal["id"], "title": goal["title"], "sentence": goal["sentence"]},
            "tasks": [library_task_definition(task).as_dict() for task in goal["tasks"]],
        }

    def setup_suggestions(self) -> dict[str, Any]:
        """Combine host facts, runbook candidates and prior declarations without probing devices."""
        previous: dict[str, Any] = {}
        reusable = {"operator", "gripper_type", "state_source", "wrist_camera", "front_camera",
                    "scene", "follower_topic", "leader_topic", "action_source"}
        for event in reversed(self.catalog.events()):
            detail = event.get("detail", {})
            if (event["kind"] == "readiness_completed" and detail.get("demo") is self.demo
                    and detail.get("simulation", False) is self.simulation):
                previous = {key: value for key, value in detail.get("form_settings", {}).items()
                            if key in reusable and value not in (None, "")}
                break
        return {
            "host": board_label(), "account": getpass.getuser(),
            "free_disk_bytes": shutil.disk_usage(self.workspace).free,
            "previous_operator_entries": previous,
            "known_follower_serials": (
                [] if self.demo else sorted(
                    set(self.catalog.known_follower_serials())
                    | set(local_follower_serials(self.workspace)), key=str.casefold,
                )
            ),
            "recommended": ({"fps": 15, "image_width": 224, "image_height": 224,
                             "action_lookahead_steps": 1, "state_startup_timeout_s": 10,
                             "target_episodes": 100, "action_source": "leader",
                             "follower_topic": SIM_TOPICS["state"],
                             "leader_topic": SIM_TOPICS["action"]} if self.simulation else
                            {"fps": 15, "image_width": 224, "image_height": 224,
                             "action_lookahead_steps": 1, "state_startup_timeout_s": 10,
                             "target_episodes": 100, "action_source": "next_state",
                             "follower_topic": "/joint_states",
                             "leader_topic": "/leader/joint_states"}),
            "notice": "Recommended values are runbook candidates, not measurements. "
                      "Previous operator entries need review for this session. "
                      "The ROS state topic does not expose the manufacturer serial; saved "
                      "physical serials are offered for reuse, and first use requires reading "
                      "the follower label. Power and safety confirmations are never inferred.",
        }

    def read(self, route: list[str], query: dict[str, list[str]]) -> Any:
        """Expose catalog and exact playback facts without treating GET as a command."""
        if route == ["operator-guide"]:
            return {
                "environment": {
                    "python": sys.executable, "host": board_label(),
                    "ros_domain": os.environ.get("ROS_DOMAIN_ID", "unset (default domain)"),
                    "ros_distribution": os.environ.get("ROS_DISTRO", "not sourced"),
                    "middleware": os.environ.get("RMW_IMPLEMENTATION", "distribution default"),
                },
                "documents": GUIDE_DOCUMENTS,
                "limits_verified": self.demo or self.simulation or self._operator_limits_verified(),
                "demo": self.demo, "simulation": self.simulation,
            }
        if len(route) == 2 and route[0] == "help" and route[1] in GUIDE_DOCUMENTS:
            path = GUIDE_DOCUMENTS[route[1]]
            return {"path": path, "text": (REPOSITORY / path).read_text(encoding="utf-8")}
        if route == ["software"]:
            try:
                dependencies = runtime_dependencies(demo=self.demo)
            except (ImportError, ValueError, OSError) as error:
                return {"status": "not_ready", "label": "Not ready", "dependencies": {},
                        "message": f"Software availability check failed: {error}"}
            ready = all(dependencies.values())
            return {
                "status": "ready" if ready else "not_ready",
                "label": "Ready" if ready else "Not ready", "dependencies": dependencies,
                "message": (
                    "Recording libraries are discoverable. This does not verify hardware "
                    "connections, library compatibility or recording readiness."
                    if ready else "Missing: " + ", ".join(
                        name for name, available in dependencies.items() if not available
                    ) + ". Restart with the RTX console launcher in the recording environment. "
                    "No driver, controller, bridge or teleoperation will be launched."
                ),
            }
        if route == ["state"]:
            return self.state()
        if route == ["phone"]:
            if self.phone_bridge is None:
                return {"available": False, "label": "This console was not launched with a phone"}
            return {"available": True, **self.phone_bridge.status()}
        if route == ["isaac"]:
            if not self.simulation or self.isaac is None:
                return {"available": False, "status": "not_applicable",
                        "label": "Isaac supervision is for the simulation console only"}
            return self.isaac.state()
        if route == ["readiness"]:
            return self.readiness.snapshot()
        if route == ["setup-suggestions"]:
            return self.setup_suggestions()
        if route == ["tasks"]:
            return self.task_choices()
        if route == ["library"]:
            return {
                "goals": self.catalog.goals(), "rules": describe_rules(),
                "planner": {"external_configured": self.planner is not None,
                            "source": EXTERNAL_SOURCE if self.planner else "built-in planner"},
            }
        if len(route) == 2 and route[0] == "library-export":
            return self.export_goal(route[1])
        if len(route) == 3 and route[0] == "library" and route[2] == "time":
            return self.timing_status(route[1])
        if route == ["cameras"]:
            if self.simulation:
                return {"cameras": [SIM_TOPICS["wrist"], SIM_TOPICS["front"]],
                        "message": "Simulation image topics from Isaac record mode"}
            return list_cameras() if not self.demo else {
                "cameras": ["synthetic:wrist", "synthetic:front"], "message": "Synthetic demo only",
            }
        if route == ["serial-connections"]:
            if self.simulation:
                return {"connections": [],
                        "message": "Simulation has no arm serial; real-arm identity is not "
                                   "recorded."}
            return list_serial_connections() if not self.demo else {
                "connections": [], "message": "Synthetic demo has no physical USB connection.",
            }
        if route == ["sessions"]:
            return self.catalog.sessions(
                search=query.get("search", [""])[0], include_trashed=True,
            )
        if len(route) == 2 and route[0] == "session":
            return self._session(route[1])
        if len(route) == 2 and route[0] == "episodes":
            return self._smoke_episodes if route[1] == "smoke" else self.catalog.episodes(route[1])
        if len(route) == 3 and route[0] == "provenance":
            session = self._session(route[1])
            root = Path(session["dataset_path"])
            result = {"contract": json.loads(
                confined_file(root, "physical_contract.json").read_text(encoding="utf-8"),
            )}
            for key, filename in (
                ("episode", "physical_episode_metadata.jsonl"),
                ("capture", "physical_capture_provenance.jsonl"),
            ):
                records = [json.loads(line) for line in confined_file(root, filename).read_text(
                    encoding="utf-8",
                ).splitlines()]
                result[key] = next(row for row in records if row["episode_index"] == int(route[2]))
            return result
        if len(route) == 4 and route[0] == "frame":
            session = self._session(route[1])
            return self.playback.frame(
                Path(session["dataset_path"]), session["repo_id"], int(route[2]), int(route[3]),
            )[0]
        raise KeyError("unknown read-only API route")

    def _operator_limits_verified(self) -> bool:
        """Expose declared limits verification without changing the file or certifying hardware."""
        from synria_lerobot.quality_gates import load_limits

        return load_limits(REPOSITORY / "config" / "synria_limits.yaml").verified

    def media(self, route: list[str], query: dict[str, list[str]]) -> bytes:
        """Encode live previews, the last setup-check samples, or stored episode artifacts."""
        if len(route) == 2 and route[0] == "preview" and route[1] in {"wrist", "front"}:
            controller = self.controller
            if controller is None:
                raise RuntimeError("no session is open")
            frame = controller.preview_frame(route[1])
            return encode_rgb(frame.data)
        if route == ["preview", "scene"]:
            scene = self._scene_preview
            if scene is None:
                raise RuntimeError("no scene preview is open; it exists in simulation while a "
                                   "session is open")
            return encode_rgb(scene.read().data)
        if len(route) == 2 and route[0] == "readiness" and route[1] in {"wrist", "front"}:
            # The sample the last setup check already read; no camera is opened here.
            return encode_rgb(self.readiness.thumbnails[route[1]])
        if len(route) == 3 and route[0] == "still":
            session = self._session(route[1])
            return self.playback.final_still(Path(session["dataset_path"]), int(route[2]))
        if len(route) == 5 and route[0] == "frame" and route[4] in {"wrist", "front"}:
            session = self._session(route[1])
            return self.playback.frame(
                Path(session["dataset_path"]), session["repo_id"], int(route[2]), int(route[3]),
            )[1][route[4]]
        raise KeyError("unknown media route")

    def mutate(self, route: list[str], payload: dict[str, Any]) -> Any:
        """Apply authenticated operator requests while retaining all recorder and catalog guards."""
        with self._lock:
            if route == ["readiness"]:
                return self.check_readiness(payload)
            if route == ["phone", "recalibrate"]:
                if self.phone_bridge is None:
                    raise ValueError("This console was not launched with a phone")
                if payload:
                    raise ValueError("Recalibrate takes no parameters")
                return self.phone_bridge.recalibrate()
            if len(route) == 2 and route[0] == "isaac":
                if not self.simulation or self.isaac is None:
                    raise ValueError("Isaac supervision is only available in simulation mode")
                if payload:
                    raise ValueError("Isaac actions take no parameters; the command is fixed")
                if route[1] == "start":
                    return self.isaac.start()
                if route[1] == "stop":
                    return self.isaac.stop()
                if route[1] == "start-driver":
                    return self.isaac.start_driver()
                if route[1] == "resync":
                    return self.isaac.resync()
            if route == ["library", "plan"]:
                return self.plan_goal(payload)
            if route == ["library", "save"]:
                return self.save_goal(payload)
            if len(route) == 3 and route[0] == "library" and route[2] == "window":
                return self.time_library_task(route[1], payload)
            if len(route) == 4 and route[0] == "library" and route[2] == "time":
                if route[3] == "start":
                    return self.start_timing(route[1], payload)
                if route[3] == "stop":
                    return self.stop_timing(route[1])
                if route[3] == "confirm":
                    return self.confirm_timing(route[1], payload)
            if route == ["sessions"]:
                return self.create_session(payload)
            if route == ["reindex"]:
                if self.controller is not None:
                    raise RuntimeError("close the capture run before reindexing")
                return self.catalog.reconcile()
            if route == ["smoke"]:
                if self.demo:
                    raise ValueError("synthetic demo and disposable physical smoke are distinct")
                if self.controller is not None:
                    raise RuntimeError("close the current session before disposable smoke")
                self._require_isaac_running()
                settings = self._settings(payload, smoke=True)
                session = {"id": "smoke", "name": f"Disposable smoke: {payload['name']}",
                           "settings": settings, "repo_id": "local/synria-console-smoke",
                           "dataset_path": str(self.workspace / "unused-smoke-root"),
                           "source_kind": self.source_kind,
                           "recording_purpose": "disposable_smoke"}
                # The sources open and the page lands in Ready; recording begins only when
                # the operator presses Start recording, after the countdown, as for any take.
                self._open(session, smoke=True)
                return self.state()
            if route == ["shutdown"]:
                self.close_session(reason="operator quit")
                self.quit_requested.set()
                return {"closed": True}
            if len(route) == 2 and route[0] == "record":
                if self.controller is None:
                    raise RuntimeError("open a session before recording")
                if route[1] == "countdown":
                    return self.controller.command("countdown", seconds=payload.get("seconds", 3))
                return self.controller.command(route[1], reason=payload.get("reason", ""))
            if len(route) == 3 and route[0] == "session":
                session_id, action = route[1:]
                if action == "open":
                    return self.open_session(session_id)
                if action == "close":
                    if self._active is not None and self._active["id"] == session_id:
                        self.close_session()
                    elif session_id != "smoke":
                        self.catalog.update_session(session_id, status="closed")
                    return self.state()
                if action == "finish":
                    # Finished is a label, not a lock: Open reverses it so takes can be added.
                    if session_id == "smoke":
                        raise ValueError("a practice run is never finished as a session")
                    if self._active is not None and self._active["id"] == session_id:
                        self.close_session()
                    self.catalog.update_session(session_id, status="finished")
                    return self.state()
                if action == "rename":
                    return self.catalog.update_session(session_id, name=payload["name"])
                if action == "trash":
                    return self.catalog.trash_session(session_id, **payload)
                if action == "restore":
                    return self.catalog.restore_session(session_id)
                if action == "purge":
                    return self.catalog.purge_session(session_id, **payload)
            if len(route) == 4 and route[0] == "episode":
                session_id, index, action = route[1:]
                if action in {"exclude", "restore"}:
                    return self.catalog.exclude_episode(
                        session_id, int(index), action=action,
                        reason_code=payload.get("reason_code", "capture_fault"),
                        note=payload.get("note", ""), operator=payload["operator"],
                    )
                if action == "note":
                    self.catalog.note_episode(session_id, int(index), payload["note"])
                    return {"saved": True}
            raise KeyError("unknown mutation route")

    def close(self, *, force: bool = False, reason: str = "shutdown") -> None:
        """Close all owned resources; only signals may intentionally lose pending memory frames."""
        if self._closed:
            return
        cleanup_error: BaseException | None = None
        if self._timing is not None:
            self._timing.stop()
        try:
            self.close_session(reason=reason, force=force)
        except BaseException as error:
            if self.controller is not None:
                raise
            cleanup_error = error
        if self.phone_bridge is not None:
            self.phone_bridge.close()
        try:
            self.catalog.close()
        finally:
            self._workspace_lock.close()
            self._closed = True
        if cleanup_error is not None:
            raise cleanup_error


def _production_phone_bridge(service: ConsoleService) -> PhoneBridge:
    """The real bridge: settings, mapper, the chosen phone stream, and its sink.

    Simulation: the HEBI or WebXR stream, the sim-only target publisher, and the twin's
    joint state as the starting pose. Demo: the scripted phone, an in-process sink the
    demo recorder reads back, and a fixed starting pose.
    """
    import math as _math

    settings = PhoneTeleopSettings.load(REPOSITORY / SETTINGS_FILE)
    mapper = load_mapper(REPOSITORY, settings, service.phone_gripper_type,
                         forward_yaw_rad=_math.radians(service.phone_forward_yaw_deg))
    mode = service.phone
    if mode == "demo":
        # The demo keeps the strict 50 ms skew gate, and its synthetic cameras already
        # stamp up to one 30 Hz tick late, so the scripted phone ticks at 60 Hz to keep the
        # in-process action fresh enough; the rate is recorded with every demo take.
        from dataclasses import replace as _replace

        settings = _replace(settings, rate_hz=DEMO_RATE_HZ)
        mapper = load_mapper(REPOSITORY, settings, service.phone_gripper_type,
                             forward_yaw_rad=_math.radians(service.phone_forward_yaw_deg))
        start = tuple(_math.radians(v) for v in DEMO_START_JOINTS_DEG)
        sink = LatestTargetSink(start=(*start, 0.0))
        service._phone_sink = sink
        return PhoneBridge(ScriptedPoseStream(), mapper, sink, FixedStateReader(start, 0.0),
                           phone_mode="demo", phone_model="scripted")
    offset = settings.camera_offset(service.phone_model)
    stream: Any = (HebiPoseStream(offset) if mode == "ios" else
                   WebXRPoseStream(offset, service.workspace / "phone-certificate"))
    try:
        from synria_lerobot.recorder import RosJointStateSource

        publisher = SimTargetPublisher()
        try:
            state = RosJointStateSource(SIM_TOPICS["state"], node_name="synria_phone_start_state",
                                        first_sample_timeout_s=1.0)
        except BaseException:
            publisher.close()
            raise
    except BaseException:
        stream.close()
        raise
    return PhoneBridge(stream, mapper, publisher, state, phone_mode=str(mode),
                       phone_model=service.phone_model)


def announce_url(url: str, *, demo: bool, stream: TextIO | None = None,
                 simulation: bool = False) -> None:
    """Print the launch URL and flush it so a redirected log shows the token immediately.

    A background launch with stdout sent to a file otherwise keeps the only copy of
    the per-launch token in a block buffer until the process exits.
    """
    output = sys.stdout if stream is None else stream
    mode = "SYNTHETIC DEMO" if demo else "SIMULATION" if simulation else "read-only"
    print(f"Synria Teleop Console {mode}: {url}", file=output, flush=True)


def announce_phone(status: dict[str, Any], stream: TextIO | None = None) -> None:
    """Print what the operator does on the phone: open a link, or open the app."""
    output = sys.stdout if stream is None else stream
    phone = status.get("stream", {})
    if phone.get("url"):
        print(f"Phone teleop (Android): open {phone['url']} in Chrome on the phone; the "
              f"certificate fingerprint is SHA-256 {phone.get('certificate_sha256')}",
              file=output, flush=True)
    elif status.get("phone_os") == "ios":
        print("Phone teleop (iPhone): open HEBI Mobile I/O on the same Wi-Fi; it is found by "
              "network lookup (family HEBI, name mobileIO)", file=output, flush=True)
    else:
        print("Phone teleop: scripted demo phone, no device or network", file=output, flush=True)


def validate_lan_host(value: str) -> str:
    """Accept only a private IPv4 address of this network, never loopback or the wildcard.

    The LAN side of a console is for another device in the same home network; an
    address that is public, unspecified (0.0.0.0) or loopback is refused.
    """
    import ipaddress

    try:
        address = ipaddress.IPv4Address(value)
    except ValueError as error:
        raise ValueError("LAN host must be an IPv4 address") from error
    if (address.is_unspecified or address.is_loopback or not address.is_private
            or address.is_link_local):
        raise ValueError("LAN host must be this machine's private network address, "
                         "not loopback, 0.0.0.0 or a public address")
    return str(address)


def write_private_link(path: Path, line: str) -> None:
    """Write a launch link to a file only its owner can read, replacing any earlier one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.chmod(path, 0o600)
        os.write(handle, (line + "\n").encode("utf-8"))
    finally:
        os.close(handle)


def main(argv: list[str] | None = None) -> int:
    """Launch the packaged console, opening the browser with its secret only in the URL fragment."""
    parser = argparse.ArgumentParser(description="Read-only Synria Teleop Console")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--simulation", action="store_true",
                        help="Record from Isaac record mode: sim state and images, real follower "
                             "/joint_states as the action; takes are labelled SIMULATION")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--lan-host", default="",
                        help="Also serve on this private network address, same port, with a "
                             "launch token required for every data request; loopback is unchanged")
    parser.add_argument("--lan-link-file", type=Path, default=None,
                        help="Owner-only file that receives the LAN link with its token")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--min-free-bytes", type=int, default=1_000_000_000)
    parser.add_argument("--reindex", action="store_true")
    parser.add_argument("--phone", choices=PHONE_MODES, default=None,
                        help="Drive the Isaac twin with a phone instead of the leader arm: ios "
                             "(HEBI Mobile I/O) or android (WebXR) with --simulation, or demo "
                             "(a scripted phone) with --demo")
    parser.add_argument("--phone-model", default="generic",
                        help="Phone model whose camera offset is listed in "
                             "config/synria_phone_teleop.json")
    parser.add_argument("--phone-forward-yaw-deg", type=float, default=0.0,
                        help="Robot direction, degrees about the vertical, that the phone's top "
                             "edge points along when calibrated; 0 is the robot's +x")
    parser.add_argument("--phone-gripper", choices=("50mm", "100mm"), default="50mm",
                        help="Gripper whose stroke bounds the phone's gripper target")
    args = parser.parse_args(argv)
    if args.demo:
        try:
            import lerobot.datasets.lerobot_dataset  # noqa: F401
        except ImportError as error:
            raise SystemExit("Demo mode needs the robot-learning extra in Python 3.12.") from error
    if args.host not in {"127.0.0.1", "localhost"}:
        if not args.allow_remote:
            parser.error("non-loopback bind requires --allow-remote")
        print("WARNING: remote HTTP exposes private recordings; use a trusted isolated network.",
              flush=True)
    planner = ExternalPlanner.from_environment(os.environ.get(ENVIRONMENT_VARIABLE))
    service = ConsoleService(args.workspace, demo=args.demo, simulation=args.simulation,
                             min_free_bytes=args.min_free_bytes, planner=planner,
                             phone=args.phone, phone_model=args.phone_model,
                             phone_forward_yaw_deg=args.phone_forward_yaw_deg,
                             phone_gripper_type=args.phone_gripper)
    if service.phone_bridge is not None:
        announce_phone(service.phone_bridge.status())
    if planner is not None:
        print("External task planner command is configured; the built-in planner answers "
              "when it fails.", flush=True)
    if args.reindex:
        try:
            print(json.dumps(service.catalog.reconcile(), indent=2))
        finally:
            service.close()
        return 0
    # Loopback consoles run without a launch token: the page only listens to the arm feed
    # and cameras, and the server still refuses any other Host or Origin. A console bound
    # beyond loopback keeps its per-launch token.
    loopback = args.host in {"127.0.0.1", "localhost"}
    token = None if loopback else secrets.token_urlsafe(32)
    service.token_required = token is not None
    try:
        server = make_server(
            service, token=token, host=args.host, port=args.port, allow_remote=args.allow_remote,
        )
    except BaseException:
        service.close()
        raise
    server.timeout = 0.25
    lan_server = None
    lan_url = ""
    if args.lan_host:
        try:
            if not loopback:
                raise ValueError("--lan-host adds a LAN side to a loopback console")
            if args.lan_link_file is None:
                raise ValueError("--lan-host needs --lan-link-file for its launch link")
            lan_host = validate_lan_host(args.lan_host)
            lan_token = secrets.token_urlsafe(32)
            lan_server = make_server(service, token=lan_token, host=lan_host,
                                     port=server.server_address[1], allow_remote=True)
            lan_url = f"http://{lan_host}:{lan_server.server_address[1]}/"
            write_private_link(args.lan_link_file, f"{lan_url}#token={lan_token}")
            threading.Thread(target=lan_server.serve_forever, kwargs={"poll_interval": 0.25},
                             name="synria-console-lan", daemon=True).start()
        except BaseException:
            server.server_close()
            if lan_server is not None:
                lan_server.server_close()
            service.close()
            raise
    interrupted: list[str] = []

    def request_shutdown(signum: int, frame: Any) -> None:
        """Ask the server loop to perform orderly forced cleanup outside the signal handler."""
        interrupted.append(signal.Signals(signum).name)
        service.quit_requested.set()

    previous: dict[int, Any] = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, request_shutdown)
        fragment = f"#token={token}" if token else ""
        url = f"http://{args.host}:{server.server_address[1]}/" + fragment
        announce_url(url, demo=args.demo, simulation=args.simulation)
        if lan_server is not None:
            # The token never goes to the log; the full link is in the owner-only file.
            print(f"Synria Teleop Console LAN (token required): {lan_url} "
                  f"full link in {args.lan_link_file}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        while not service.quit_requested.is_set():
            server.handle_request()
    finally:
        server.server_close()
        if lan_server is not None:
            lan_server.shutdown()
            lan_server.server_close()
        try:
            service.close(
                force=bool(interrupted), reason=interrupted[-1] if interrupted else "shutdown",
            )
        finally:
            for restored_signal, previous_handler in previous.items():
                signal.signal(restored_signal, previous_handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
