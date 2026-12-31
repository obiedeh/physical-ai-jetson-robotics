#!/usr/bin/env python3
"""Export the command agent's MoveIt skill library from recorded staged trials.

The library holds only motions the staged executor solved and ran in the Isaac
scene, read from its committed stage logs: one trial per task, both scored as
successes, sharing one start pose and one cup placement, so the two skills
describe a single fixed scene. The library starts at the vendor standby pose, not
at the folded rest the trials started from: the arm model's box and cylinder
shapes overlap when the arm is folded, so MoveIt refuses that start.

Recorded angles are in the encoder convention; the committed simulation offsets
are added to give the URDF angles MoveIt plans in. Skills without such a record
are left out, and the harness then refuses them.

    python scripts/export_command_skill_library.py --out-dir <directory>

writes ``skill_library.json`` (the harness contract) and
``skill_library_provenance.json`` (sources, hashes, waypoint names).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from arm_control.trajectory import JOINT_NAMES
from synria_lerobot.arm_kinematics import KinematicChain

ROOT = Path(__file__).resolve().parents[1]
RECORDS = "reports/sim_policy/staged_seed2026"
KINEMATICS = "config/synria_kinematics.json"
POSES = "config/synria_pose_reference.json"
START_POSE = "vendor_standby_reference"
LANE = "simulation"
SOURCES = {
    "pick_cup": ("20261018T221650Z", (("descend", "grasp"), ("lift", "lift"))),
    "cup_pick_and_place": (
        "20261018T222718Z",
        (("descend", "grasp"), ("lift", "lift"), ("lower", "place"), ("retreat", "retreat")),
    ),
}


def waypoint_names(plan: dict[str, Any], legs: tuple[tuple[str, str], ...]) -> list[str]:
    """The planned waypoints in execution order; each straight leg ends on its named pose."""
    names = ["pregrasp"]
    for prefix, end in legs:
        if prefix == "lower":
            names.append("carry")
        steps = [n for n in plan if re.fullmatch(rf"{prefix}_\d+", n)]
        steps.sort(key=lambda n: int(n.rsplit("_", 1)[1]))
        # The executor replaces a line's last step with the pose it leads to.
        names += [*steps[:-1], end]
    return names


def export(root: Path = ROOT, trial: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the library and its provenance; refuse a failed or mismatched trial."""
    chain = KinematicChain.load(root / KINEMATICS)
    offsets = [float(v) for v in chain.offsets(LANE)]

    def urdf(reported_rad: list[float]) -> dict[str, float]:
        values = [a + b for a, b in zip(reported_rad, offsets, strict=True)]
        return dict(zip(JOINT_NAMES, (round(v, 6) for v in values), strict=True))

    skills: dict[str, Any] = {}
    detail: dict[str, Any] = {}
    inputs = [KINEMATICS, POSES]
    starts, cups = [], []
    for task, (stamp, legs) in SOURCES.items():
        stages = f"{RECORDS}/stages_{task}_{stamp}.jsonl"
        report = f"{RECORDS}/trials_staged_expert_{task}_{stamp}.json"
        inputs += [stages, report]
        rows = [json.loads(line) for line in (root / stages).read_text().splitlines()]
        row = next(r for r in rows if r["kind"] == "trial" and r["trial"] == trial)
        scored = json.loads((root / report).read_text())
        result = scored["trials"][trial - 1]
        if result["success"] is not True or scored["lane"] != LANE:
            raise ValueError(f"{task} trial {trial} is not a simulation success")
        cup = row["where"]["object_m"]
        if math.dist(cup[:2], result["cup_start_xy_m"]) > 0.001:
            raise ValueError(f"{task}: stage log and trial report disagree on the cup")
        names = waypoint_names(row["plan"], legs)
        if not all(row["plan"][name]["feasible"] for name in names):
            raise ValueError(f"{task}: an exported waypoint was not solved")
        skills[task] = [
            urdf([math.radians(v) for v in row["plan"][name]["joints_deg"]]) for name in names
        ]
        starts.append(scored["config"]["start_pose"][:6])
        cups.append(cup)
        detail[task] = {
            "trial": trial, "cup_m": cup, "target_m": row["where"].get("target_m"),
        }
    if starts[0] != starts[1] or math.dist(cups[0], cups[1]) > 0.001:
        raise ValueError("the two trials do not share one start pose and cup placement")
    standby = json.loads((root / POSES).read_text())["poses"][START_POSE]["model_angles_deg"]
    library = {
        "schema_version": "command_sim_skills_v1",
        "start_positions": dict(zip(JOINT_NAMES, map(math.radians, standby), strict=True)),
        "skills": skills,
    }
    provenance = {
        "schema_version": "command_sim_skills_provenance_v1",
        "lane": LANE,
        "physical_evidence": False,
        "angle_convention": "URDF radians: recorded encoder angle plus the simulation offset",
        "offsets_rad": dict(zip(JOINT_NAMES, (round(v, 6) for v in offsets), strict=True)),
        "inputs_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in inputs
        },
        "skills": detail,
        "start": {
            "pose": START_POSE,
            "recorded_trial_start": urdf(starts[0]),
            "why": "the recorded folded rest is a self-collision for the arm model's simplified "
            "shapes, so the approach leg from standby was planned here, not recorded",
        },
        "not_exported": "die_into_cup, roll_and_dump, cup_return and return_to_ready have no "
        "recorded staged motion and are refused at G2",
    }
    return library, provenance


def main() -> int:
    """Write both files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, value in zip(("skill_library", "skill_library_provenance"), export(), strict=True):
        text = json.dumps(value, indent=2, allow_nan=False) + "\n"
        (args.out_dir / f"{name}.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
