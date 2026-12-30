"""The task transfer: pose solving, the fit verdict, and the recorded evidence it is quoted from."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from synria_lerobot.arm_kinematics import KinematicChain
from synria_lerobot.arm_transfer import (
    SPEED_SHARE,
    Load,
    Station,
    TargetArm,
    fit_take,
    gripper_path,
    place_path,
    smooth,
    solve_pose,
    wrist_use,
)

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / "config" / "ur10e_arm.json"
REPORT = ROOT / "reports" / "arm_transfer"


def _arm() -> TargetArm:
    return TargetArm.load(ARM)


def _take(name: str) -> dict:
    return json.loads((REPORT / f"take_{name}.json").read_text(encoding="utf-8"))


def _path(take: dict, count: int) -> np.ndarray:
    chain = KinematicChain.load(ROOT / "config" / "synria_kinematics.json")
    return gripper_path(chain, smooth(np.asarray(take["joints_rad"][:count])))


def test_forward_kinematics_match_the_published_link_lengths() -> None:
    """At zero the arm lies straight along -X; the offsets are the maker's published lengths."""
    tool = _arm().chain.forward(np.zeros(6), "simulation")
    np.testing.assert_allclose(
        tool[:3, 3], [1.18425, 0.17415 + 0.11655 + 0.17, 0.1807 - 0.11985], atol=1e-6)


def test_joint_frames_agree_with_forward_kinematics() -> None:
    joints = np.array([0.3, -1.1, 1.4, -0.7, 1.2, 0.4])
    chain = _arm().chain
    tool, origins, axes = chain.joint_frames(joints, "simulation")
    np.testing.assert_allclose(tool, chain.forward(joints, "simulation"), atol=1e-12)
    for index in range(6):
        bumped = joints.copy()
        bumped[index] += 1e-6
        slope = (chain.position(bumped, "simulation") - tool[:3, 3]) / 1e-6
        np.testing.assert_allclose(np.cross(axes[index], tool[:3, 3] - origins[index]), slope,
                                   atol=1e-5)


def test_solve_pose_returns_to_a_known_pose() -> None:
    joints = np.array([0.3, -1.1, 1.4, -0.7, 1.2, 0.4])
    arm = _arm()
    target = arm.chain.forward(joints, "simulation")
    solved, miss, tilt = solve_pose(arm, target, joints + 0.2)
    assert miss < 1e-4 and tilt < 1e-4
    np.testing.assert_allclose(arm.chain.forward(solved, "simulation"), target, atol=1e-4)


def test_place_path_scales_distances_and_keeps_shape() -> None:
    path = np.tile(np.eye(4), (3, 1, 1))
    path[:, :3, 3] = [[0.1, 0.0, 0.05], [0.2, 0.0, 0.05], [0.2, 0.1, 0.10]]
    placed = place_path(path, (0.1, 0.0), Station(2.0, 0.9, 90.0))
    np.testing.assert_allclose(placed[:, :3, 3], [[0.9, 0, 0.1], [0.9, 0.2, 0.1], [0.7, 0.2, 0.2]],
                               atol=1e-12)


def test_smoothing_keeps_a_curve_and_removes_sensor_steps() -> None:
    t = np.linspace(0.0, 1.0, 40)[:, None]
    np.testing.assert_allclose(smooth(t**2 - t), t**2 - t, atol=1e-10)
    stepped = np.round(t * 20) / 20
    assert np.abs(np.diff(smooth(stepped), axis=0)).max() < np.abs(np.diff(stepped, axis=0)).max()


def test_a_short_piece_of_a_real_take_fits_and_a_station_out_of_reach_does_not() -> None:
    take = _take("typical")
    path = _path(take, 60)
    centre = (np.asarray(take["object_xyz_m"][0][:2]) + np.asarray(take["target_xy_m"])) / 2
    fit = fit_take(_arm(), path, centre, Station(2.0, 0.9, 180.0), take["rate_hz"])
    assert fit is not None and fit.fits and fit.position_error_m < 1e-3
    assert fit.fastest_s == pytest.approx(fit.recorded_s * fit.peak_share / SPEED_SHARE)
    assert fit_take(_arm(), path, centre, Station(2.0, 2.5, 180.0), take["rate_hz"]) is None


def test_study_totals_come_from_its_rows() -> None:
    study = json.loads((REPORT / "study.json").read_text(encoding="utf-8"))
    assert study["arm_config_sha256"] == hashlib.sha256(ARM.read_bytes()).hexdigest()
    with (REPORT / "study_rows.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == study["takes"] * study["stations_tried"]
    for best in study["by_scale"]:
        here = [r for r in rows if (float(r["scale"]), float(r["distance_m"]), float(r["yaw_deg"]))
                == (best["scale"], best["distance_m"], best["yaw_deg"])]
        assert sum(r["fits"] == "True" for r in here) == best["fit"]


@pytest.mark.parametrize("path", sorted(REPORT.glob("replay_*.json")), ids=lambda p: p.stem)
def test_replay_is_complete_and_its_links_match_the_arm(path: Path) -> None:
    replay = json.loads(path.read_text(encoding="utf-8"))
    steps, joints = replay["steps"], np.asarray(replay["joints"]["positions"])
    assert path.stat().st_size < 1_000_000 and joints.shape == (steps, 6)
    provenance = replay["provenance"]
    assert provenance["git_commit"] and provenance["git_dirty"] is False
    assert provenance["config_sha256"] == hashlib.sha256(ARM.read_bytes()).hexdigest()
    limits = np.asarray(replay["joints"]["limits"])
    assert (joints >= limits[:, 0]).all() and (joints <= limits[:, 1]).all()
    chain = _arm().chain
    flange = np.asarray(replay["bodies"]["wrist_3_link"]["position"])
    assert len(flange) == steps == len(replay["state"]["part_position"])
    turns = np.asarray(replay["bodies"]["wrist_3_link"]["orientation"])
    np.testing.assert_allclose(np.linalg.norm(turns, axis=1), 1.0, atol=1e-3)
    miss = []
    for index in range(0, steps, 10):
        tool, origins, _ = chain.joint_frames(joints[index], "simulation")
        np.testing.assert_allclose(origins[5], flange[index], atol=1e-3)
        goal = chain.position(replay["joints"]["targets"][index], "simulation")
        miss.append(math.dist(tool[:3, 3], goal) * 1000)
    assert max(miss) <= replay["outcome"]["tool_error_mm_max"] + 0.01
    pairs = [event["body"].split(" and ") for event in replay["events"]]
    counted = [pair for pair in pairs if "Part" not in pair
               and not all(name.startswith("Gripper") for name in pair)]
    assert replay["outcome"]["contact_pairs"] == len(counted)
    if "grip" not in replay:
        return
    assert set(replay["bodies"]) >= {"Part", "palm", "finger_left", "finger_right"}
    part = np.asarray(replay["bodies"]["Part"]["position"])
    np.testing.assert_allclose(part[0], replay["state"]["part_position"][0], atol=3e-3)
    for grip in replay["grips"]:
        rows = part[int(grip["close_s"] / replay["conventions"]["dt"]):
                    int(grip["open_s"] / replay["conventions"]["dt"])]
        assert (rows[:, 2].max() >= 0.02) == grip["lifted"]


@pytest.mark.parametrize("name", ["grip_runs.json", "grip_runs_lift10.json"])
def test_grip_totals_come_from_their_runs(name: str) -> None:
    """The counts the report quotes, and that a pushed part is never counted as placed."""
    report = json.loads((REPORT / name).read_text(encoding="utf-8"))
    runs = report["runs"]
    assert len({run["git_commit"] for run in runs}) == 1
    assert not any(run["git_dirty"] for run in runs)
    single = [run for run in runs if len(run["grip_events"]) == 1]
    for group, chosen in (("all", runs), ("one_grip", single)):
        assert report[group]["takes"] == len(chosen)
        assert report[group]["placed"] == sum(run["placed"] for run in chosen)
        assert report[group]["at_torque_limit"] == sum(
            run["joint_torque_share_max"] >= 0.99 for run in chosen)
    for run in runs:
        if run["touched_surface"]:
            assert run["shown_tip_lowest_mm"] < 0
        else:
            assert run["grips"] > 1 or run["tool_error_mm_max"] < 1
        if run["placed"]:
            assert run["part_off_mark_mm"] <= 60 and run["part_lean_deg"] <= 10
            assert any(grip["lifted"] for grip in run["grip_events"])


def test_a_scene_reset_moves_the_start_but_a_knock_does_not() -> None:
    script = ROOT / "scripts" / "transfer_synria_task.py"
    spec = importlib.util.spec_from_file_location("transfer_cli", script)
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cup = np.zeros((40, 3))
    cup[10:, 0] = 0.08
    command = np.where(np.arange(40) >= 30, 0.02, 0.0)
    still, moving = np.zeros((40, 6)), np.arange(40)[:, None] * np.full((1, 6), 0.05)
    np.testing.assert_allclose(cli.after_reset(cup, still, command)[:, 0], 0.08)
    np.testing.assert_allclose(cli.after_reset(cup, moving, command), cup)
    np.testing.assert_allclose(cli.after_reset(cup, still, np.full(40, 0.02)), cup)


def test_a_lift_raises_the_path_and_changes_nothing_else() -> None:
    path = np.repeat(np.eye(4)[None], 3, axis=0)
    path[:, 0, 3] = [0.0, 0.1, 0.2]
    flat = place_path(path, (0.1, 0.0), Station(2.0, 0.9, 180.0))
    lifted = place_path(path, (0.1, 0.0), Station(2.0, 0.9, 180.0, lift_m=0.01))
    np.testing.assert_allclose(lifted[:, 2, 3] - flat[:, 2, 3], 0.01)
    lifted[:, 2, 3] = flat[:, 2, 3]
    np.testing.assert_allclose(lifted, flat)


R2000 = ROOT / "config" / "fanuc_r2000ic_210f_arm.json"


def test_the_larger_arm_has_the_catalogue_reach() -> None:
    """2.655 m from the base axis to the J5 centre: J2 at its 76 degree stop, forearm level."""
    chain = TargetArm.load(R2000).chain
    forearm = 76.0 + math.degrees(math.atan2(0.225, 1.28))
    joints = np.radians([0.0, 76.0, forearm, 0.0, 0.0, 0.0])
    levels = [chain.joint_frames(joints + [0, 0, bend, 0, 0, 0], "simulation")[1][4][0]
              for bend in np.radians(np.arange(-30.0, 31.0, 1.0))]
    assert max(levels) == pytest.approx(2.655, abs=0.001)


def test_wrist_load_is_weight_times_distance_from_each_joint() -> None:
    """A weight straight out from the flange loads J5 fully and J6 not at all."""
    arm = TargetArm.load(R2000)
    straight = np.zeros((1, 6))
    use = wrist_use(arm, straight, [Load(100.0, (0.0, 0.0, 0.0))])
    assert use.payload == pytest.approx(100 / 210)
    assert use.moment == pytest.approx((0.0, 100 * 9.80665 * 0.665 / 1360, 0.0), abs=1e-6)
    assert use.inertia == pytest.approx((0.0, 100 * 0.665**2 / 147, 0.0), abs=1e-6)
    bent = np.radians([[0.0, 0.0, 0.0, 0.0, 90.0, 0.0]])
    assert wrist_use(arm, bent, [Load(100.0, (0.0, 0.0, 0.0))]).moment[0] == pytest.approx(
        use.moment[1])
    assert use.problem is None
    heavy = wrist_use(arm, straight, [Load(250.0, (0.0, 0.0, 0.0))])
    assert heavy.problem == "puts 120% of the rated moment at joint 5 on the wrist"
    with pytest.raises(ValueError, match="no wrist rating"):
        wrist_use(_arm(), straight, [Load(1.0, (0.0, 0.0, 0.0))])


HEAVY = ROOT / "reports" / "arm_transfer_r2000"


def test_heavy_arm_study_totals_come_from_its_rows() -> None:
    study = json.loads((HEAVY / "study.json").read_text(encoding="utf-8"))
    assert study["arm_config_sha256"] == hashlib.sha256(R2000.read_bytes()).hexdigest()
    with (HEAVY / "study_rows.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == study["takes"] * study["stations_tried"]
    keys = ("scale", "distance_m", "yaw_deg", "surface_height_m")
    for best in study["by_scale"]:
        here = [r for r in rows if all(float(r[k]) == best[k] for k in keys)]
        assert len(here) == study["takes"]
        assert sum(r["fits"] == "True" for r in here) == best["fit"]
        assert not any(r["fits"] == "True" and float(r["wrist_share"]) > 1 for r in here)


def test_heavy_arm_runs_support_the_report() -> None:
    report = json.loads((HEAVY / "grip_runs.json").read_text(encoding="utf-8"))
    runs = report["runs"]
    assert len({run["git_commit"] for run in runs}) == 1
    assert not any(run["git_dirty"] or run["touched_surface"] for run in runs)
    assert all(run["first_grip_lifted"] for run in runs)
    assert report["all"]["takes"] == len(runs) == 24
    assert report["all"]["placed"] == sum(run["placed"] for run in runs) == 17
    assert [r["episode"] for r in runs if r["contact_pairs"]] == [14, 17, 20, 21, 23]
    clear = [r for r in runs if not r["contact_pairs"] and not r["at_torque_limit"]]
    assert len(clear) == 16 and sum(r["placed"] for r in clear) == 13
    assert max(r["tool_error_mm_max"] for r in clear) < 1.35
    check = json.loads((HEAVY / "self_contact_check.json").read_text(encoding="utf-8"))["runs"]
    assert [r["episode"] for r in check if r["contact_pairs"]] == [14, 17, 20, 21, 23]


def test_heavy_arm_replay_links_match_the_arm() -> None:
    replay = json.loads((HEAVY / "replay_grip_take18.json").read_text(encoding="utf-8"))
    provenance = replay["provenance"]
    assert provenance["git_dirty"] is False
    assert provenance["config_sha256"] == hashlib.sha256(R2000.read_bytes()).hexdigest()
    chain = TargetArm.load(R2000).chain
    for index in range(0, replay["steps"], 10):
        origins = chain.joint_frames(replay["joints"]["positions"][index], "simulation")[1]
        for joint in range(6):
            link = replay["bodies"][f"J{joint + 1}_link"]["position"][index]
            np.testing.assert_allclose(origins[joint], link, atol=1e-3)


def _tool():
    script = ROOT / "scripts" / "transfer_synria_task.py"
    spec = importlib.util.spec_from_file_location("transfer_synria_task", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


transfer = _tool()


def _attempt(asked: list[float | None]) -> list[dict]:
    """A policy trace: uneven time stamps, one joint moving at a steady 0.1 rad/s."""
    times = np.concatenate([[0.0, 0.5], 0.5 + 0.2 * np.arange(1, len(asked) - 1)]).tolist()
    return [{"t_s": t, "state": [0.1 * t, 0, 0, 0, 0, 0, 0.01], "cup_m": [-0.3, 0.1, 0.0],
             "action": None if a is None else [0, 0, 0, 0, 0, 0, a]}
            for t, a in zip(times, asked, strict=True)]


def test_a_policy_attempt_keeps_its_own_clock_and_holds_its_last_pose() -> None:
    asked = [0.01, 0.008, 0.0, 0.0, 0.0, 0.015, 0.015, 0.015]
    take = transfer.policy_take(_attempt(asked), [-0.34, 0.0])
    joint = np.asarray(take["joints_rad"])[:, 0]
    moving = joint[:-22]
    assert np.allclose(np.diff(moving) * 15.0, 0.1, atol=1e-4)
    assert np.all(joint[-22:] == moving[-1])
    assert take["target_xy_m"] is None
    assert transfer.task_centre(take).tolist() == [-0.34, 0.0]


def test_a_gripper_still_opening_from_its_start_pose_is_not_a_grip() -> None:
    asked = [None, 0.01, 0.0, 0.0, 0.0, 0.015, None, 0.015]
    take = transfer.policy_take(_attempt(asked), [0.0, 0.0])
    closed = np.asarray(take["gripper_command_m"]) > transfer.CLOSED_COMMAND_M
    starts = np.flatnonzero(np.diff(np.concatenate([[0], closed.astype(int)])) == 1)
    assert len(starts) == 1 and starts[0] / 15.0 >= 1.29
    assert closed[starts[0]:].all()


def test_a_gripper_that_never_opens_never_grips() -> None:
    take = transfer.policy_take(_attempt([0.01] * 6), [0.0, 0.0])
    assert max(take["gripper_command_m"]) == 0.0


@pytest.mark.parametrize("name,lifted,kept", [("r2000", 80, 73), ("ur10e", 82, 75)])
def test_policy_runs_support_the_report(name: str, lifted: int, kept: int) -> None:
    path = ROOT / "reports" / "arm_transfer_policy" / f"runs_{name}.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    runs = report["runs"]
    assert [r["episode"] for r in runs] == list(range(100))
    assert sum(r["policy_lifted"] for r in runs) == report["policy_lifted"]["attempts"] == 77
    assert sum(r["lifted"] for r in runs) == report["all"]["lifted"] == lifted
    assert sum(r["lifted"] and r["policy_lifted"] for r in runs) == kept
    extra = [r["episode"] for r in runs if r["lifted"] and not r["policy_lifted"]]
    assert extra == [8, 9, 10, 27, 39, 74, 75]
    assert not any(r["lifted"] for r in runs if not r["follows"])
    played = [r for r in runs if r["follows"]]
    assert len({r["git_commit"] for r in played}) == 1 and not any(r["git_dirty"] for r in played)
