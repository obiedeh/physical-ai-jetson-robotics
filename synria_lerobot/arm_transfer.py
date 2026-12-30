"""Carry a task shown on the Synria arm over to a larger six-joint arm and say whether it fits.

Joint angles do not carry over between arms with different links, even when both have six
joints. The path of the gripper does. This module takes a recorded take, computes the path of
the Synria gripper from the committed chain, scales it to the size of a real station, and solves
the larger arm's own joint angles for every sample, position and orientation both. The result
says whether the arm follows the path, how close each joint comes to its speed limit, and the
shortest time the same motion could take.

The answer covers reach, joint range, joint speed, tool speed and the height of the arm above
the work surface. It does not cover payload, grip, collisions with the station, or force. Nothing
here sends a command to a robot.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from synria_lerobot.arm_kinematics import KinematicChain

SOURCE_LANE = "simulation"
TARGET_LANE = "simulation"
POSITION_TOLERANCE_M = 0.002
ROTATION_TOLERANCE_RAD = math.radians(1.0)
SPEED_SHARE = 0.8
ARM_RADIUS_M = 0.07
SURFACE_CLEARANCE_M = 0.03
SMOOTHING_WINDOW = 9


@dataclass(frozen=True)
class TargetArm:
    """The larger arm: its chain and the limits the fit is judged against."""

    model: str
    chain: KinematicChain
    speed_rad_s: np.ndarray
    lower_rad: np.ndarray
    upper_rad: np.ndarray
    tool_speed_m_s: float

    @classmethod
    def load(cls, path: Path) -> TargetArm:
        """Read a target arm description (config/ur10e_arm.json is the example)."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        limits = np.radians(np.asarray(raw["position_limits_deg"], dtype=float))
        speed = np.radians(np.asarray(raw["speed_limits_deg_s"], dtype=float))
        if limits.shape != (6, 2) or speed.shape != (6,) or (speed <= 0).any():
            raise ValueError("a target arm needs six position ranges and six positive speed limits")
        if (limits[:, 0] >= limits[:, 1]).any() or float(raw["tool_speed_limit_m_s"]) <= 0:
            raise ValueError("a target arm's limits must be ordered and positive")
        return cls(str(raw["model"]), KinematicChain(raw), speed, limits[:, 0], limits[:, 1],
                   float(raw["tool_speed_limit_m_s"]))


@dataclass(frozen=True)
class Station:
    """Where the task sits in front of the larger arm, and how much bigger it is."""

    scale: float
    distance_m: float
    yaw_deg: float = 0.0
    surface_height_m: float = 0.0
    lift_m: float = 0.0  # carry the whole path this much higher over the surface


@dataclass(frozen=True)
class FitResult:
    """Whether the larger arm follows one take at one station."""

    station: Station
    joints_rad: np.ndarray
    position_error_m: float
    rotation_error_rad: float
    joint_speed_share: tuple[float, ...]
    tool_speed_share: float
    surface_clearance_m: float
    recorded_s: float

    @property
    def peak_share(self) -> float:
        """The highest share of any speed limit used at the recorded pace."""
        return max(*self.joint_speed_share, self.tool_speed_share)

    @property
    def busiest(self) -> str:
        """What sets the pace: the tool's own top speed, or the numbered joint nearest its limit."""
        if self.tool_speed_share >= max(self.joint_speed_share):
            return "tool"
        return f"joint {int(np.argmax(self.joint_speed_share)) + 1}"

    @property
    def follows(self) -> bool:
        """True when the arm stays on the path, whatever the speed."""
        return (self.position_error_m <= POSITION_TOLERANCE_M
                and self.rotation_error_rad <= ROTATION_TOLERANCE_RAD)

    @property
    def fastest_s(self) -> float | None:
        """The time with the busiest speed at 80 percent of its limit; None off the path."""
        return self.recorded_s * self.peak_share / SPEED_SHARE if self.follows else None

    @property
    def problems(self) -> tuple[str, ...]:
        """Plain reasons this station does not fit; empty when it does.

        A run stops where the arm leaves the path, so its speed and clearance cover only the
        part before that.
        """
        found = []
        if self.position_error_m > POSITION_TOLERANCE_M:
            found.append(f"misses the path by up to {self.position_error_m * 1000:.0f} mm")
        if self.rotation_error_rad > ROTATION_TOLERANCE_RAD:
            tilt = math.degrees(self.rotation_error_rad)
            found.append(f"tilts the tool by up to {tilt:.0f} degrees")
        if self.peak_share > SPEED_SHARE:
            share = self.peak_share * 100
            found.append(f"needs {share:.0f}% of a speed limit at the recorded pace")
        if self.surface_clearance_m < SURFACE_CLEARANCE_M:
            found.append("brings the arm too close to the work surface")
        return tuple(found)

    @property
    def fits(self) -> bool:
        """True when nothing checked here stops the arm."""
        return not self.problems


def smooth(samples: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """Local quadratic smoothing, so sensor steps are not read as joint speed."""
    if window < 3 or window % 2 == 0 or len(samples) < window:
        raise ValueError("smoothing needs an odd window of at least 3 and no longer than the take")
    half = window // 2
    out = np.empty_like(samples, dtype=float)
    offsets = np.arange(-half, half + 1)
    design = np.vander(offsets, 3, increasing=True).astype(float)
    centre = np.linalg.pinv(design)[0]
    for index in range(half, len(samples) - half):
        out[index] = centre @ samples[index - half:index + half + 1]
    for edge, start in ((range(half), 0), (range(len(samples) - half, len(samples)),
                                           len(samples) - window)):
        fit = np.linalg.pinv(np.vander(np.arange(window), 3, increasing=True).astype(float))
        coefficients = fit @ samples[start:start + window]
        for index in edge:
            out[index] = np.array([1.0, index - start, (index - start) ** 2]) @ coefficients
    return out


def gripper_path(source: KinematicChain, joints_rad: np.ndarray) -> np.ndarray:
    """The Synria gripper's pose at every sample."""
    return np.stack([source.forward(row, SOURCE_LANE) for row in joints_rad])


def place_path(path: np.ndarray, task_centre_xy: Sequence[float], station: Station) -> np.ndarray:
    """Scale the path about the task centre and set it down at the station.

    Orientation is kept and turned with the station; only distances grow.
    """
    if not (station.scale > 0 and station.distance_m > 0):
        raise ValueError("a station needs a positive scale and distance")
    angle = math.radians(station.yaw_deg)
    turn = np.array([[math.cos(angle), -math.sin(angle), 0.0],
                     [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    placed = path.copy()
    centre = np.array([task_centre_xy[0], task_centre_xy[1], 0.0])
    placed[:, :3, 3] = station.scale * (path[:, :3, 3] - centre) @ turn.T
    placed[:, :3, 3] += [station.distance_m, 0.0, station.surface_height_m + station.lift_m]
    placed[:, :3, :3] = turn @ path[:, :3, :3]
    return placed


def _pose_error(target: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Position error in metres and rotation error as a world-frame rotation vector."""
    turn = target[:3, :3] @ actual[:3, :3].T
    cosine = float(np.clip((np.trace(turn) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    axis = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    if angle > math.pi - 1e-3:
        values, vectors = np.linalg.eigh((turn + turn.T) / 2.0)
        rotation = angle * vectors[:, int(np.argmax(values))]
    elif angle < 1e-6:
        rotation = axis / 2.0
    else:
        rotation = axis * angle / (2.0 * math.sin(angle))
    return np.concatenate([target[:3, 3] - actual[:3, 3], rotation])


def solve_pose(arm: TargetArm, target: np.ndarray, seed: np.ndarray,
               iterations: int = 60) -> tuple[np.ndarray, float, float]:
    """Damped least squares for a full pose, held inside the joint ranges."""
    joints = np.clip(seed, arm.lower_rad, arm.upper_rad)
    best = (math.inf, joints, math.inf, math.inf)
    for _ in range(iterations):
        tool, origins, axes = arm.chain.joint_frames(joints, TARGET_LANE)
        error = _pose_error(target, tool)
        miss, tilt = float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))
        if miss + 0.2 * tilt < best[0]:
            best = (miss + 0.2 * tilt, joints, miss, tilt)
        if miss < 1e-5 and tilt < 1e-5:
            break
        jacobian = np.vstack([np.cross(axes, tool[:3, 3] - origins).T, axes.T])
        damping = 1e-6 + 0.02 * min(1.0, miss + tilt) ** 2
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), error)
        joints = np.clip(joints + step * min(1.0, 0.4 / max(1e-12, float(np.abs(step).max()))),
                         arm.lower_rad, arm.upper_rad)
    return best[1], best[2], best[3]


def start_poses(arm: TargetArm, target: np.ndarray, tries: int = 40,
                seed: int = 0) -> list[np.ndarray]:
    """The different ways the arm can reach the first pose, each worth trying in full."""
    random = np.random.default_rng(seed)
    found: list[np.ndarray] = []
    for _ in range(tries):
        guess = random.uniform(-math.pi, math.pi, 6)
        guess[2] = random.uniform(max(-math.pi, arm.lower_rad[2]), min(math.pi, arm.upper_rad[2]))
        joints, miss, tilt = solve_pose(arm, target, guess)
        joints = (joints + math.pi) % (2 * math.pi) - math.pi
        if miss > 1e-4 or tilt > 1e-3:
            continue
        if all(float(np.abs((joints - other + math.pi) % (2 * math.pi) - math.pi).max()) > 0.05
               for other in found):
            found.append(joints)
    return found


def _follow(arm: TargetArm, path: np.ndarray, start: np.ndarray, station: Station,
            rate_hz: float) -> FitResult:
    rows, misses, tilts, clearances = [], [], [], []
    joints = start
    for pose in path:
        joints, miss, tilt = solve_pose(arm, pose, joints)
        _, origins, _ = arm.chain.joint_frames(joints, TARGET_LANE)
        rows.append(joints)
        misses.append(miss)
        tilts.append(tilt)
        # Upper arm and forearm run between these centres; the gripper works at the surface.
        clearances.append(float(origins[2:5, 2].min()) - ARM_RADIUS_M - station.surface_height_m)
        if miss > POSITION_TOLERANCE_M or tilt > ROTATION_TOLERANCE_RAD:
            break  # off the path: this start has failed, and what follows says nothing more
    track = np.stack(rows)
    tool = path[:len(track), :3, 3]
    joint_speed = np.abs(np.diff(track, axis=0, prepend=track[:1])) * rate_hz
    tool_speed = np.linalg.norm(np.diff(tool, axis=0, prepend=tool[:1]), axis=1) * rate_hz
    share = joint_speed.max(axis=0) / arm.speed_rad_s
    return FitResult(station, track, max(misses), max(tilts), tuple(float(v) for v in share),
                     float(tool_speed.max()) / arm.tool_speed_m_s, min(clearances),
                     (len(path) - 1) / rate_hz)


def fit_take(arm: TargetArm, path: np.ndarray, task_centre_xy: Sequence[float], station: Station,
             rate_hz: float) -> FitResult | None:
    """Try every way the arm can start, keep the best run; None if the start is out of reach."""
    placed = place_path(path, task_centre_xy, station)
    runs = [_follow(arm, placed, start, station, rate_hz) for start in start_poses(arm, placed[0])]
    if not runs:
        return None
    return min(runs, key=lambda run: (len(run.problems), not run.follows, run.peak_share))
