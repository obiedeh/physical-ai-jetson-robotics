"""Ask whether a larger arm could do a task shown on the Synria arm, and write the answer down.

    python scripts/transfer_synria_task.py study DATASET_DIR --out OUT_DIR
    python scripts/transfer_synria_task.py plan --take TAKE.json --scale 2 --distance 0.9 --yaw 180 --out PLAN.json

``study`` reads every take of a recorded session (the LeRobot dataset folder; needs pyarrow),
tries each one at a grid of task sizes, distances and directions, and writes the counts, the
recommended station, the typical and the hardest take, and a one-page fit card. ``plan`` solves
one saved take at one station and writes the arm's joint path for isaac/arm_transfer/play.py.
``takes`` writes every take of a session as JSON. ``policy-takes`` does the same for the attempts
of a trained policy, from the trace of a scored campaign, and ``plans`` solves a folder of takes at
one station. ``tally`` totals the gripper runs. ``showcase`` thins the recording play.py writes. No command here moves a robot.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

from synria_lerobot.arm_kinematics import KinematicChain  # noqa: E402
from synria_lerobot.arm_transfer import (  # noqa: E402
    SPEED_SHARE,
    FitResult,
    Station,
    TargetArm,
    WristUse,
    cylinder,
    fit_take,
    gripper_path,
    smooth,
    wrist_use,
)
from synria_lerobot.arm_transfer import Load as WristLoad  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "config" / "synria_kinematics.json"
SCALES = (1.0, 2.0, 3.0, 4.0)
DISTANCES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1)
YAWS = (0.0, 90.0, 180.0, 270.0)
PART_DIAMETER_M, PART_HEIGHT_M = 0.0413, 0.0699  # the cup in the recorded scene, before scaling
CLOSED_COMMAND_M = 0.005  # a finger command past this is a grip
RESET_STEP_M = 0.02  # a cup that moves this far in one sample with the arm still was reset
STILL_RAD = 0.001
# Outline of a Synria fingertip in the gripper frame: half its width, and its depth behind the pad.
TIP_HALF_WIDTH_M, TIP_DEPTH_M, OPEN_TRAVEL_M = 0.0094, 0.0064, 0.025


def sha256(path: Path) -> str:
    """Hash a file so a record can name exactly what it read."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def after_reset(cup: np.ndarray, joints: np.ndarray, command: np.ndarray) -> np.ndarray:
    """Where the cup was, with rows from before a scene reset given the place it was reset to.

    A reset moves the cup in one step while the arm is still and nothing has been gripped yet.
    A take that starts from the old place would have the arm reach for a cup that is not there.
    """
    closed = np.flatnonzero(command > CLOSED_COMMAND_M)
    before = int(closed[0]) if len(closed) else len(cup) - 1
    step = np.linalg.norm(np.diff(cup[:, :2], axis=0), axis=1)[:before]
    still = np.abs(np.diff(joints, axis=0)).max(axis=1)[:before] < STILL_RAD
    resets = np.flatnonzero((step > RESET_STEP_M) & still)
    if not len(resets):
        return cup
    settled = cup.copy()
    settled[:resets[-1] + 1] = cup[min(resets[-1] + 3, len(cup) - 1)]
    return settled


def read_take(path: Path) -> dict[str, Any]:
    """Load one take: arm angles, gripper opening, and where the cup and its mark were."""
    if path.suffix == ".json":
        return dict(json.loads(path.read_text(encoding="utf-8")))
    import pyarrow.parquet as parquet

    table = parquet.read_table(path, columns=["observation.state", "observation.environment_state", "action",
                                              "episode_index"])
    state = np.asarray(table["observation.state"].to_pylist(), dtype=float)
    goal = np.asarray(table["observation.environment_state"].to_pylist(), dtype=float)
    command = np.asarray(table["action"].to_pylist(), dtype=float)[:, 6]
    goal[:, :3] = after_reset(goal[:, :3], state[:, :6], command)
    return {"episode": int(table["episode_index"][0].as_py()), "source_sha256": sha256(path),
            "joints_rad": state[:, :6].round(6).tolist(), "gripper_m": state[:, 6].round(6).tolist(),
            "gripper_command_m": command.round(6).tolist(),
            "object_xyz_m": goal[:, :3].round(5).tolist(), "target_xy_m": goal[0, 3:5].round(5).tolist()}


def even_rows(times: np.ndarray, rows: np.ndarray, rate_hz: float) -> np.ndarray:
    """Rows at an even rate, by cubic interpolation on their own uneven time stamps."""
    slope = np.gradient(rows, times, axis=0)
    wanted = np.arange(int((times[-1] - times[0]) * rate_hz) + 1) / rate_hz + times[0]
    i = np.clip(np.searchsorted(times, wanted, side="right") - 1, 0, len(times) - 2)
    h = (times[i + 1] - times[i])[:, None]
    u = ((wanted - times[i])[:, None] / h)
    return np.asarray((2 * u**3 - 3 * u**2 + 1) * rows[i] + (u**3 - 2 * u**2 + u) * h * slope[i]
                      + (-2 * u**3 + 3 * u**2) * rows[i + 1] + (u**3 - u**2) * h * slope[i + 1])


def policy_take(rows: list[dict[str, Any]], centre_xy_m: list[float], rate_hz: float = 15.0,
                hold_s: float = 1.5) -> dict[str, Any]:
    """One attempt of a trained policy in the form of a take.

    The arm angles are the measured ones; the gripper follows the policy's own command. That
    command starts part closed while the gripper opens from its start pose, so it counts as open
    until the policy first asks for open. The last pose is held, so a hold can be judged.
    """
    times = np.array([row["t_s"] for row in rows], dtype=float)
    asked: list[float] = []
    last = 0.0
    for row in rows:
        last = last if row["action"] is None else float(row["action"][6])
        asked.append(last if row["action"] is not None or asked else np.inf)
    opened = np.flatnonzero(np.asarray(asked) <= CLOSED_COMMAND_M)
    start = int(opened[0]) if len(opened) else len(asked)
    asked[:start] = [0.0] * start
    state = np.array([row["state"] for row in rows], dtype=float)
    cup = np.array([row["cup_m"] for row in rows], dtype=float)
    even = even_rows(times, np.column_stack([state, cup]), rate_hz)
    at = np.arange(len(even)) / rate_hz + times[0]
    command = np.asarray(asked)[np.clip(np.searchsorted(times, at + 1e-9, side="right") - 1, 0, None)]
    extra = int(round(hold_s * rate_hz))
    even = np.vstack([even, np.repeat(even[-1:], extra, axis=0)])
    command = np.concatenate([command, np.repeat(command[-1:], extra)])
    return {"joints_rad": even[:, :6].round(6).tolist(), "gripper_m": even[:, 6].round(6).tolist(),
            "gripper_command_m": command.round(6).tolist(), "object_xyz_m": even[:, 7:].round(5).tolist(),
            "target_xy_m": None, "task_centre_xy_m": centre_xy_m, "rate_hz": rate_hz}


def task_centre(take: dict[str, Any]) -> np.ndarray:
    """The point that is set down at the station: given, or midway from the cup to its mark."""
    if "task_centre_xy_m" in take:
        return np.asarray(take["task_centre_xy_m"], dtype=float)
    return np.asarray((np.asarray(take["object_xyz_m"][0][:2]) + np.asarray(take["target_xy_m"])) / 2)


def solve(take: dict[str, Any], arm_path: Path, station: Station) -> FitResult | None:
    """Fit one take at one station."""
    path = gripper_path(KinematicChain.load(SOURCE), smooth(np.asarray(take["joints_rad"])))
    return fit_take(TargetArm.load(arm_path), path, task_centre(take).tolist(), station, float(take["rate_hz"]))


def part_mass(example: dict[str, Any], scale: float) -> float:
    """Weight of a solid cylinder of the cup's outer size at this scale (kg)."""
    return float(example["part_density_kg_m3"] * np.pi / 4 * PART_DIAMETER_M**2 * PART_HEIGHT_M * scale**3)


def held_at(take: dict[str, Any], scale: float) -> list[tuple[float, float, float]]:
    """The part's middle in the tool frame at each grip that lifted it, taken as held rigidly."""
    path = gripper_path(KinematicChain.load(SOURCE), smooth(np.asarray(take["joints_rad"])))
    cup, command = np.asarray(take["object_xyz_m"]), np.asarray(take["gripper_command_m"])
    closed = np.concatenate([[0], (command > CLOSED_COMMAND_M).astype(int), [0]])
    found = []
    for first, last in zip(np.flatnonzero(np.diff(closed) == 1), np.flatnonzero(np.diff(closed) == -1),
                           strict=True):
        if cup[first:last, 2].max() - cup[first, 2] < 0.01:
            continue
        middle = cup[first] + [0.0, 0.0, PART_HEIGHT_M / 2]
        x, y, z = scale * path[first, :3, :3].T @ (middle - path[first, :3, 3])
        found.append((float(x), float(y), float(z)))
    return found


def wrist_check(take: dict[str, Any], arm: TargetArm, raw: dict[str, Any], fit: FitResult) -> WristUse | None:
    """The worst use of the wrist rating over the take, for an arm that has one."""
    if arm.wrist is None:
        return None
    example, scale = raw["example_load"], fit.station.scale
    gripper = WristLoad(example["gripper_mass_kg"], (0.0, 0.0, -example["gripper_centre_from_tip_m"]))
    uses = [wrist_use(arm, fit.joints_rad[::5], [gripper, cylinder(
        part_mass(example, scale), PART_DIAMETER_M * scale, PART_HEIGHT_M * scale, centre)])
        for centre in held_at(take, scale) or [(0.0, 0.0, 0.0)]]
    return max(uses, key=lambda use: use.peak)


def _cell(job: tuple[dict[str, Any], Path, Station]) -> dict[str, Any]:
    take, arm_path, station = job
    fit = solve(take, arm_path, station)
    row: dict[str, Any] = {"episode": take["episode"], "scale": station.scale,
                           "distance_m": station.distance_m, "yaw_deg": station.yaw_deg}
    raw = json.loads(arm_path.read_text(encoding="utf-8"))
    if "station_grid" in raw:
        row["surface_height_m"] = station.surface_height_m
    if fit is None:
        return {**row, "fits": False, "problems": ["cannot reach the start of the task"]}
    use = wrist_check(take, TargetArm.load(arm_path), raw, fit)
    problems = [*fit.problems, *([use.problem] if use and use.problem else [])]
    if use:
        row |= {"wrist_share": round(use.peak, 4)}
    return {**row, "fits": not problems, "problems": problems,
            "peak_speed_share": round(fit.peak_share, 4), "recorded_s": round(fit.recorded_s, 2),
            "fastest_s": None if fit.fastest_s is None else round(fit.fastest_s, 2),
            "busiest": fit.busiest,
            "surface_clearance_m": round(fit.surface_clearance_m, 4)}


def best_station(rows: list[dict[str, Any]], scale: float) -> dict[str, Any]:
    """The station that suits the most takes at one size; ties go to the lower median speed share."""
    groups: dict[tuple[float, float, float | None], list[dict[str, Any]]] = {}
    for row in rows:
        if row["scale"] == scale:
            groups.setdefault((row["distance_m"], row["yaw_deg"], row.get("surface_height_m")), []).append(row)
    ranked = sorted(groups.items(), key=lambda item: (
        -sum(r["fits"] for r in item[1]),
        float(np.median([r.get("peak_speed_share", 9.0) for r in item[1]]))))
    (distance, yaw, height), chosen = ranked[0]
    fitting = [r for r in chosen if r["fits"]]
    reasons: dict[str, int] = {}
    for row in chosen:
        for problem in row["problems"]:
            key = ("weight" if "wrist" in problem else "speed" if "speed" in problem else "work surface" if "surface" in problem else "reach")
            reasons[key] = reasons.get(key, 0) + 1
    extra: dict[str, Any] = {} if height is None else {"surface_height_m": height}
    if any("wrist_share" in r for r in chosen):
        extra["median_wrist_share"] = _median([r for r in chosen if "wrist_share" in r], "wrist_share")
    return {"scale": scale, "distance_m": distance, "yaw_deg": yaw, **extra, "takes": len(chosen),
            "fit": len(fitting), "reasons_not_fit": reasons,
            "tool_speed_sets_the_pace": sum(r["busiest"] == "tool" for r in fitting),
            "median_recorded_s": _median(fitting, "recorded_s"),
            "median_fastest_s": _median(fitting, "fastest_s"),
            "median_peak_speed_share": _median(fitting, "peak_speed_share")}


def _median(rows: list[dict[str, Any]], key: str) -> float | None:
    return round(float(np.median([r[key] for r in rows])), 3) if rows else None


def fit_card(report: dict[str, Any]) -> str:
    """One page a plant manager can read."""
    pick = report["recommended"]
    yes = pick["fit"] == pick["takes"]
    answer = ("Yes, on reach, speed and weight." if "part_mass_kg" in pick else "Yes, on reach and speed.") if yes else (
        f"For {pick['fit']} of {pick['takes']} demonstrations." if pick["fit"] else "Not at this size.")
    rows = "".join(
        f"<tr><td>{s['scale']:g}x{'' if 'part_mass_kg' not in s else ', ' + format(s['part_mass_kg'], '.0f') + ' kg'}</td><td>{s['distance_m']:g} m</td><td>{s['yaw_deg']:g} degrees</td><td>{s['fit']} of {s['takes']}</td>"
        f"<td>{'' if s['median_fastest_s'] is None else format(s['median_fastest_s'], '.0f') + ' s'}</td>"
        f"<td>{html.escape(', '.join(s['reasons_not_fit']) or 'none')}</td></tr>"
        for s in report["by_scale"])
    checks = "".join(f"<li>{html.escape(item)}</li>" for item in report["not_checked"])
    fast = "" if pick["median_fastest_s"] is None else (
        f"<div><b>{pick['median_fastest_s']:.0f} s</b><span>shortest time for the same motion "
        f"(shown by hand in {pick['median_recorded_s']:.0f} s)</span></div>")
    hand = pick["tool_speed_sets_the_pace"]
    limit = "" if not pick["fit"] else (
        f"In {hand} of {pick['fit']} demonstrations the hand's top speed sets the pace, not a joint.")
    part = f", with a {pick['part_mass_kg']:.0f} kg steel part" if "part_mass_kg" in pick else ""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Fit card</title><style>
body{{font:17px/1.5 'IBM Plex Sans',system-ui,sans-serif;color:#141a17;background:#fff;max-width:820px;margin:40px auto;padding:0 24px}}
h1{{font-size:34px;line-height:1.15;margin:0 0 6px}}h2{{font-size:19px;margin:32px 0 8px}}.q{{color:#4b5751;margin:0 0 20px}}
.a{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:20px;border-top:3px solid #1c7a4c;padding-top:16px}}
.a b{{display:block;font-size:30px;line-height:1.2}}.a span{{color:#4b5751;font-size:15px}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid #d9dfdc}}th{{font-size:14px;color:#4b5751}}
li{{margin:3px 0}}footer{{margin-top:28px;font-size:14px;color:#4b5751}}</style>
<h1>{html.escape(answer)}</h1><p class="q">Could a {html.escape(report['arm'])} do this task, at {pick['scale']:g} times the size it was shown{part}?</p>
<div class="a"><div><b>{pick['fit']} of {pick['takes']}</b><span>demonstrations it can follow</span></div>
<div><b>{pick['distance_m']:g} m</b><span>from the robot's base to the middle of the task</span></div>{fast}</div>
<p>{limit}</p>
<h2>Where it stops working</h2><table><tr><th>Task size</th><th>Best distance</th><th>Task turned by</th><th>Fits</th><th>Shortest time</th><th>What stops the rest</th></tr>{rows}</table>
<h2>Check these before buying</h2><ul>{checks}</ul>
<footer>Task shown by hand on a small arm driving its simulated twin, {html.escape(report['task'])}. Calculated, no robot was moved. Speeds held to {SPEED_SHARE * 100:.0f}% of the maker's figures, {report.get('hand_speed', 'including about 1 m/s for the hand')}.</footer></html>
"""


def study(args: argparse.Namespace) -> None:
    """Run every take over the station grid."""
    info = json.loads((args.dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    files = sorted((args.dataset / "data").rglob("*.parquet"))
    takes = [{**read_take(f), "rate_hz": info["fps"]} for f in files]
    raw = json.loads(args.arm.read_text(encoding="utf-8"))
    grid = raw.get("station_grid", {"scales": SCALES, "distances_m": DISTANCES, "surface_heights_m": [0.0]})
    if args.scale not in grid["scales"]:
        raise SystemExit(f"--scale must be one of {list(grid['scales'])}")
    stations = [Station(s, d, y, h) for s in grid["scales"] for d in grid["distances_m"] for y in YAWS
                for h in grid["surface_heights_m"]]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_cell, [(t, args.arm, s) for t in takes for s in stations], chunksize=4))
    by_scale = [best_station(rows, s) for s in grid["scales"]]
    loaded = {"example_load": raw["example_load"], "wrist_rating": raw["wrist"],
              "hand_speed": f"and {raw['tool_speed_limit_m_s']:g} m/s chosen for the hand"} if "wrist" in raw else {}
    for best in by_scale if loaded else []:
        best["part_mass_kg"] = round(part_mass(raw["example_load"], best["scale"]), 1)
    pick = next(s for s in by_scale if s["scale"] == args.scale)
    spot = ("scale", "distance_m", "yaw_deg", "surface_height_m")
    here = sorted((r for r in rows if all(r.get(k) == pick.get(k) for k in spot)),
                  key=lambda r: (not r["fits"], r.get("peak_speed_share", 9.0)))
    chosen = {"typical": here[(len(here) - 1) // 2]["episode"], "hardest": here[-1]["episode"]}
    report = {
        "arm": TargetArm.load(args.arm).model, "arm_config_sha256": sha256(args.arm),
        "source_config_sha256": sha256(SOURCE), "task": args.task, "takes": len(takes),
        "stations_tried": len(stations), "recommended": pick, "by_scale": by_scale,
        "shown_takes": chosen,
        "shown_takes_rule": "At the recommended station, takes ranked by peak speed share: the middle one and the last one.",
        **loaded,
        "not_checked": ["The real weight of the part and the gripper" if loaded else
                        "Weight of the part and the gripper",
                        *(["The gripper against the robot's own arm"] if loaded else []), "Whether the gripper holds the part",
                        "Collisions with the machine, guards and people",
                        "The safety assessment for the real cell"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "study.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    columns = ["episode", "scale", "distance_m", "yaw_deg", "fits", "peak_speed_share", "recorded_s",
               "fastest_s", "busiest", "surface_clearance_m",
               *(["surface_height_m", "wrist_share"] if loaded else []), "problems"]
    with (args.out / "study_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows({**row, "problems": "; ".join(row["problems"])} for row in rows)
    (args.out / "fit_card.html").write_text(fit_card(report), encoding="utf-8")
    for name, episode in chosen.items():
        take = next(t for t in takes if t["episode"] == episode)
        (args.out / f"take_{name}.json").write_text(json.dumps(take) + "\n", encoding="utf-8")
    for s in by_scale:
        print(json.dumps(s))
    print(json.dumps(chosen))


def takes(args: argparse.Namespace) -> None:
    """Write every take of a session as one JSON file each, the form plan and play.py read."""
    info = json.loads((args.dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted((args.dataset / "data").rglob("*.parquet")):
        take = {**read_take(path), "rate_hz": info["fps"]}
        (args.out / f"take_{take['episode']:03d}.json").write_text(
            json.dumps(take) + "\n", encoding="utf-8")


def policy_takes(args: argparse.Namespace) -> None:
    """Write every attempt of a scored policy campaign as one JSON file each."""
    trials = json.loads(args.trials.read_text(encoding="utf-8"))
    attempts: dict[int, list[dict[str, Any]]] = {}
    for line in args.trace.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        attempts.setdefault(row["trial"], []).append(row)
    if sorted(attempts) != [t["index"] for t in trials["trials"]]:
        raise SystemExit("the trace and the trial report do not hold the same attempts")
    args.out.mkdir(parents=True, exist_ok=True)
    source = {"policy_id": trials["policy"]["policy_id"], "step": trials["policy"]["step"],
              "checkpoint_sha256": trials["policy"]["checkpoint_content_sha256"],
              "task_id": trials["task_id"], "score_rule": trials["score_rule"],
              "placement_seed": trials["config"]["placement_seed"],
              "lift_m": trials["config"]["lift_m"], "hold_s": trials["config"]["hold_s"],
              "trace_sha256": sha256(args.trace), "trials_sha256": sha256(args.trials)}
    for trial in trials["trials"]:
        take = {"episode": args.first_episode + trial["index"], **policy_take(attempts[trial["index"]], args.centre),
                "policy": {**source, "trial": trial["index"], "success": trial["success"]}}
        (args.out / f"take_{take['episode']:03d}.json").write_text(json.dumps(take) + "\n", encoding="utf-8")


def plan_record(take_path: Path, arm_path: Path, station: Station) -> tuple[dict[str, Any] | None, list[str]]:
    """One take solved at one station: the plan, and the reasons it does not fit."""
    take = read_take(take_path)
    fit = solve(take, arm_path, station)
    if fit is None:
        return None, ["cannot reach the start of the task"]
    if not fit.follows:
        return None, list(fit.problems)
    arm = TargetArm.load(arm_path)
    use = wrist_check(take, arm, json.loads(arm_path.read_text(encoding="utf-8")), fit)
    problems = [*fit.problems, *([use.problem] if use and use.problem else [])]
    return {"arm": arm.model, "arm_config_sha256": sha256(arm_path),
            "take_sha256": sha256(take_path), "episode": take["episode"], "rate_hz": take["rate_hz"],
            "scale": station.scale, "distance_m": station.distance_m, "yaw_deg": station.yaw_deg,
            "surface_height_m": station.surface_height_m, "lift_m": station.lift_m,
            "task_centre_xy_m": task_centre(take).round(6).tolist(), "fits": not problems,
            **({"wrist_share": round(use.peak, 4)} if use else {}),
            "peak_speed_share": round(fit.peak_share, 4), "recorded_s": round(fit.recorded_s, 3),
            "fastest_s": round(float(fit.fastest_s or 0.0), 3),
            "joints_rad": fit.joints_rad.round(6).tolist()}, problems


def plan(args: argparse.Namespace) -> None:
    """Solve one take at one station and write the joint path."""
    station = Station(args.scale, args.distance, args.yaw, args.surface_height, args.lift)
    payload, _ = plan_record(args.take, args.arm, station)
    if payload is None:
        raise SystemExit("the arm cannot follow this take at this station")
    args.out.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print({k: v for k, v in payload.items() if k != "joints_rad"})


def plans(args: argparse.Namespace) -> None:
    """Solve every take of a folder at one station; list the ones the arm cannot follow."""
    station = Station(args.scale, args.distance, args.yaw, args.surface_height, args.lift)
    files = sorted(args.takes.glob("take_*.json"))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for path, (payload, problems) in zip(files, pool.map(plan_record, files, [args.arm] * len(files),
                                                             [station] * len(files)), strict=True):
            episode = int(path.stem.split("_")[1])
            shown = {k: v for k, v in (payload or {}).items()
                     if k in ("peak_speed_share", "recorded_s", "fastest_s", "wrist_share")}
            rows.append({"episode": episode, "follows": payload is not None, "fits": not problems,
                         "problems": problems, **shown})
            if payload is not None:
                (args.out / f"plan_{path.name}").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    (args.out / "plans.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"takes": len(rows), "follows": sum(r["follows"] for r in rows), "fits": sum(r["fits"] for r in rows)}))


def showcase(args: argparse.Namespace) -> None:
    """Thin a full recording to a file small enough to keep in the repository."""
    replay = json.loads(args.replay.read_text(encoding="utf-8"))
    keep = slice(None, None, args.every)
    for track in replay["bodies"].values():
        track["position"], track["orientation"] = track["position"][keep], track["orientation"][keep]
    for name in ("positions", "targets"):
        replay["joints"][name] = replay["joints"][name][keep]
    replay["state"] = {name: rows[keep] for name, rows in replay["state"].items()}
    replay["steps"] = len(replay["joints"]["positions"])
    replay["conventions"]["dt"] *= args.every
    replay["source_sha256"] = sha256(args.replay)
    replay["source_note"] = f"One row in {args.every} of the full recording; the outcome is from the full one."
    args.out.write_text(json.dumps(replay, separators=(",", ":")) + "\n", encoding="utf-8")
    print(args.out.name, args.out.stat().st_size, "bytes")


def lowest_shown_tip(take: dict[str, Any]) -> float:
    """How low the operator's fingertips went over the table in the recording (m, below is negative)."""
    path = gripper_path(KinematicChain.load(SOURCE), np.asarray(take["joints_rad"]))
    pad = OPEN_TRAVEL_M - np.asarray(take["gripper_m"])
    corners = [path[:, 2, 3] + path[:, 2, 0] * x + path[:, 2, 1] * side * (pad + depth)
               for x in (-TIP_HALF_WIDTH_M, TIP_HALF_WIDTH_M) for side in (-1, 1) for depth in (0, TIP_DEPTH_M)]
    return float(np.min(corners))


def tally_policy(args: argparse.Namespace) -> None:
    """Total the runs that repeat a trained policy's attempts, by the policy's own lift rule."""
    planned = json.loads(args.plans.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for attempt in planned:
        take = read_take(args.takes / f"take_{attempt['episode']:03d}.json")
        row = {**attempt, "policy_lifted": take["policy"]["success"], "placement_seed": take["policy"]["placement_seed"],
               "trial": take["policy"]["trial"], "lifted": False, "clean": False}
        path = args.runs / f"run_{attempt['episode']:03d}.json"
        if attempt["follows"]:
            run = json.loads(path.read_text(encoding="utf-8"))
            bodies = [e["body"] for e in run["events"] if "Part" not in e["body"]
                      and not all(name.startswith("Gripper") for name in e["body"].split(" and "))]
            touched = any("Surface" in b for b in bodies)
            hit_arm = any("Surface" not in b for b in bodies)
            at_limit = run["outcome"]["joint_torque_share_max"] >= 0.99
            row |= {**run["outcome"], "lifted": run["outcome"]["held"], "touched_surface": touched,
                    "gripper_or_arm_hit_arm": hit_arm, "at_torque_limit": at_limit,
                    "clean": run["outcome"]["held"] and not (touched or hit_arm or at_limit),
                    "git_commit": run["provenance"]["git_commit"], "git_dirty": run["provenance"]["git_dirty"],
                    "recording_sha256": sha256(path)}
        rows.append(row)

    def count(chosen: list[dict[str, Any]]) -> dict[str, int]:
        return {"attempts": len(chosen), "followed": sum(r["follows"] for r in chosen),
                **{key: sum(bool(r.get(key)) for r in chosen)
                   for key in ("fits", "lifted", "clean", "touched_surface", "gripper_or_arm_hit_arm", "at_torque_limit")}}

    source = {k: v for k, v in take["policy"].items() if k not in ("trial", "success", "placement_seed", "trace_sha256", "trials_sha256")}
    report = {"policy": source, "sources": sorted({(t["placement_seed"], t["trace_sha256"], t["trials_sha256"]) for t in (
                  read_take(args.takes / f"take_{r['episode']:03d}.json")["policy"] for r in rows)}),
              "grip": run["grip"], "scene": {k: run["scene"][k] for k in ("scale", "distance_m", "yaw_deg", "surface_height_m", "lift_m")},
              "all": count(rows), "policy_lifted": count([r for r in rows if r["policy_lifted"]]),
              "policy_missed": count([r for r in rows if not r["policy_lifted"]]), "runs": rows}
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("all", "policy_lifted", "policy_missed")}, indent=1))


def tally(args: argparse.Namespace) -> None:
    """Gather the ``--grip`` runs of play.py into one record with its totals."""
    if args.plans:
        return tally_policy(args)
    rows = []
    for path in sorted(args.runs.glob("run_*.json")):
        if path.name.endswith(".report.json"):
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        shown_tip = lowest_shown_tip(read_take(args.takes / f"take_{run['episode']:03d}.json"))
        rows.append({"episode": run["episode"], **run["outcome"],
                     "shown_tip_lowest_mm": round(shown_tip * 1000, 1),
                     "at_torque_limit": run["outcome"]["joint_torque_share_max"] >= 0.99,
                     "touched_surface": any("Surface" in e["body"] for e in run["events"]),
                     "grip_events": run["grips"], "git_commit": run["provenance"]["git_commit"],
                     "git_dirty": run["provenance"]["git_dirty"], "recording_sha256": sha256(path)})
    if not rows:
        raise SystemExit("no runs found")

    def count(chosen: list[dict[str, Any]]) -> dict[str, int]:
        return {"takes": len(chosen), "placed": sum(r["placed"] for r in chosen),
                "shown_placed": sum(r["shown_placed"] for r in chosen),
                "first_grip_lifted": sum(r["first_grip_lifted"] for r in chosen),
                "at_torque_limit": sum(r["at_torque_limit"] for r in chosen),
                "placed_below_torque_limit": sum(r["placed"] and not r["at_torque_limit"] for r in chosen),
                "touched_surface": sum(r["touched_surface"] for r in chosen),
                "shown_tip_at_or_below_surface": sum(r["shown_tip_lowest_mm"] <= 0 for r in chosen)}

    report = {"grip": run["grip"], "scene": {k: run["scene"][k] for k in ("scale", "distance_m", "yaw_deg", "surface_height_m", "lift_m") if k in run["scene"]},
              "all": count(rows), "one_grip": count([r for r in rows if r["grips"] == 1]),
              "several_grips": count([r for r in rows if r["grips"] > 1]), "runs": rows}
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("all", "one_grip", "several_grips")}, indent=1))


def main() -> None:
    """Parse the command and run it."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(required=True)
    a = sub.add_parser("study")
    a.add_argument("dataset", type=Path)
    a.add_argument("--task", default="cup pick and place")
    a.add_argument("--scale", type=float, default=2.0, help="size the card answers for")
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a.set_defaults(run=study)
    b = sub.add_parser("plan")
    b.add_argument("--take", type=Path, required=True)
    b.add_argument("--scale", type=float, required=True)
    b.add_argument("--distance", type=float, required=True)
    b.add_argument("--yaw", type=float, default=0.0)
    b.add_argument("--surface-height", type=float, default=0.0, help="work surface above the robot's base (m)")
    b.add_argument("--lift", type=float, default=0.0, help="carry the path this much higher (m)")
    b.set_defaults(run=plan)
    f = sub.add_parser("plans")
    f.add_argument("--takes", type=Path, required=True)
    f.add_argument("--scale", type=float, required=True)
    f.add_argument("--distance", type=float, required=True)
    f.add_argument("--yaw", type=float, default=0.0)
    f.add_argument("--surface-height", type=float, default=0.0, help="work surface above the robot's base (m)")
    f.add_argument("--lift", type=float, default=0.0, help="carry the path this much higher (m)")
    f.add_argument("--workers", type=int, default=2)
    f.set_defaults(run=plans)
    g = sub.add_parser("policy-takes")
    g.add_argument("trace", type=Path)
    g.add_argument("--trials", type=Path, required=True)
    g.add_argument("--centre", type=float, nargs=2, required=True, help="one task centre for every attempt (m)")
    g.add_argument("--first-episode", type=int, default=0)
    g.set_defaults(run=policy_takes)
    d = sub.add_parser("takes")
    d.add_argument("dataset", type=Path)
    d.add_argument("--out", type=Path, required=True)
    d.set_defaults(run=takes)
    e = sub.add_parser("tally")
    e.add_argument("runs", type=Path)
    e.add_argument("--takes", type=Path, required=True, help="folder written by the takes command")
    e.add_argument("--out", type=Path, required=True)
    e.set_defaults(run=tally)
    c = sub.add_parser("showcase")
    c.add_argument("replay", type=Path)
    c.add_argument("--every", type=int, default=4)
    c.add_argument("--out", type=Path, required=True)
    c.set_defaults(run=showcase)
    g.add_argument("--out", type=Path, required=True)
    e.add_argument("--plans", type=Path, help="plans.json, so attempts the arm cannot follow are counted")
    for command in (a, b, f):
        command.add_argument("--arm", type=Path, default=ROOT / "config" / "ur10e_arm.json")
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
