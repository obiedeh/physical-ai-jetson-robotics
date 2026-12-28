"""Play a planned joint path on the larger arm in Isaac Sim and record what the arm really did.

    <isaac sim python> isaac/arm_transfer/play.py --plan PLAN.json --take TAKE.json \
        --robot-usd PATH/ur10e.usd --pace 1.0 --out REPLAY.json

The arm is an articulation driven to joint targets by the drives in its own model, with that
model's torque and speed limits, gravity on, its own links checked against each other and against
the work surface. ``--pace 2`` plays the same motion in half the time. The part is not
simulated: its recorded position from the Synria take is carried along for drawing. The robot
model is not in this repository; pass a copy from the maker or from the Isaac Sim asset pack.
The output follows the owner's simulation replay format, one row per control step.
"""

# ruff: noqa: E402, E501
import argparse
import datetime
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--plan", type=Path, required=True)
parser.add_argument("--take", type=Path, required=True)
parser.add_argument("--robot-usd", type=Path, required=True)
parser.add_argument("--pace", type=float, default=1.0)
parser.add_argument("--raise-surface", type=float, default=0.0,
                    help="lift the work surface (m) to prove that a contact would be recorded")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import numpy as np
import omni.timeline
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation, RigidPrim
from omni.physx import get_physx_simulation_interface
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from physical_ai_lab.portable import board_label
from synria_lerobot.arm_transfer import TargetArm

PHYSICS_HZ, CONTROL_HZ = 240, 60


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*command: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *command], capture_output=True, text=True,
                          check=True).stdout.strip()


plan = json.loads(args.plan.read_text())
take = json.loads(args.take.read_text())
if plan["take_sha256"] != sha256(args.take):
    raise SystemExit("this plan was made from a different take")
started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
path = np.asarray(plan["joints_rad"])
times = np.arange(len(path)) / plan["rate_hz"] / args.pace
steps = int(times[-1] * CONTROL_HZ) + 1


def target(t: float) -> np.ndarray:
    """The planned joint angles at a time, by cubic interpolation between samples."""
    x = min(max(t * plan["rate_hz"] * args.pace, 0.0), len(path) - 1.0)
    i = min(int(x), len(path) - 2)
    u = x - i
    p0, p1, p2, p3 = (path[min(max(k, 0), len(path) - 1)] for k in (i - 1, i, i + 1, i + 2))
    m1, m2 = (p2 - p0) / 2, (p3 - p1) / 2
    return ((2 * u**3 - 3 * u**2 + 1) * p1 + (u**3 - 2 * u**2 + u) * m1
            + (-2 * u**3 + 3 * u**2) * p2 + (u**3 - u**2) * m2)


world = World(physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / CONTROL_HZ, stage_units_in_meters=1.0)
stage = omni.usd.get_context().get_stage()
robot = stage.DefinePrim("/World/Robot", "Xform")
robot.GetReferences().AddReference(str(args.robot_usd))
for name, choice in (("Sensor", "None"), ("Gripper", "None"), ("Physics", "PhysX")):
    if name in robot.GetVariantSets().GetNames():
        robot.GetVariantSet(name).SetVariantSelection(choice)
surface = UsdGeom.Cube.Define(stage, "/World/Surface")
surface.CreateSizeAttr(1.0)
box = UsdGeom.XformCommonAPI(surface)
box.SetTranslate(Gf.Vec3d(plan["distance_m"] + 0.05, 0, args.raise_surface - 0.025))
box.SetScale(Gf.Vec3f(1.1, 1.4, 0.05))
UsdPhysics.CollisionAPI.Apply(surface.GetPrim())
links = []
for prim in Usd.PrimRange(robot):
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        root = str(prim.GetPath())
        PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr().Set(True)
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        links.append(str(prim.GetPath()))
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
touches: dict[tuple[str, str], list[float]] = {}
now = 0.0


def on_contact(headers, _data) -> None:
    for header in headers:
        pair = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(p)).split("/World/")[-1]
                            for p in (header.actor0, header.actor1)))
        touches.setdefault(pair, []).append(now)


subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
world.reset()
arm = Articulation(root)
arm.initialize()
bodies = RigidPrim(links)
bodies.initialize()
target_arm = TargetArm.load(ROOT / "config" / "ur10e_arm.json")
if tuple(arm.dof_names) != target_arm.chain.joint_names:
    raise SystemExit(f"joint order differs: {arm.dof_names}")
start = target(0.0)
arm.set_joint_positions(start[None])
arm.set_joint_velocities(np.zeros((1, 6)))
arm.set_joint_position_targets(start[None])
for _ in range(PHYSICS_HZ):  # let the arm settle under gravity before the clock starts
    world.step(render=False)
touches.clear()

measured, wanted, velocity, effort = [], [], [], []
tracks = {link.rsplit("/", 1)[-1]: {"position": [], "orientation": []} for link in links}
part = np.asarray(take["object_xyz_m"])
angle = math.radians(plan["yaw_deg"])
turn = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
part = plan["scale"] * (part - [*plan["task_centre_xy_m"], 0.0]) @ turn.T + [plan["distance_m"], 0, 0]
part_row = []
sub = PHYSICS_HZ // CONTROL_HZ
for step in range(steps):
    now = step / CONTROL_HZ
    q = np.asarray(arm.get_joint_positions())[0]
    where, facing = bodies.get_world_poses()
    for index, link in enumerate(tracks.values()):
        link["position"].append([round(float(v), 5) for v in where[index]])
        link["orientation"].append([round(float(v), 5) for v in facing[index]])
    measured.append(q)
    wanted.append(target(now))
    velocity.append(np.asarray(arm.get_joint_velocities())[0])
    effort.append(np.asarray(arm.get_measured_joint_efforts())[0])
    sample = min(int(round(now * plan["rate_hz"] * args.pace)), len(part) - 1)
    part_row.append([round(float(v), 5) for v in part[sample]])
    for k in range(sub):
        t = now + (k + 1) / PHYSICS_HZ
        arm.set_joint_position_targets(target(t)[None])
        arm.set_joint_velocity_targets(((target(t + 1e-3) - target(t - 1e-3)) / 2e-3)[None])
        world.step(render=False)

measured, wanted = np.stack(measured), np.stack(wanted)
tool = np.stack([target_arm.chain.forward(q, "simulation")[:3, 3] for q in measured])
goal = np.stack([target_arm.chain.forward(q, "simulation")[:3, 3] for q in wanted])
miss = np.linalg.norm(tool - goal, axis=1) * 1000
limits = np.asarray(arm.get_max_efforts())[0]
report = {
    "pace": args.pace, "duration_s": round((steps - 1) / CONTROL_HZ, 3),
    "tool_error_mm_median": round(float(np.median(miss)), 3),
    "tool_error_mm_max": round(float(miss.max()), 3),
    "joint_speed_share_max": round(float((np.abs(velocity) / target_arm.speed_rad_s).max()), 4),
    "joint_torque_share_max": round(float((np.abs(effort) / limits).max()), 4),
    "contact_pairs": len(touches),
}
replay = {
    "schema": "simulation_replay_v1",
    "run_id": f"arm_transfer_ep{plan['episode']:03d}_x{plan['scale']:g}_pace{args.pace:g}",
    "lane": "simulation", "task": "cup pick and place, scaled",
    "policy": "human demonstration on the Synria leader arm, joint path solved by inverse kinematics",
    "seed": 0, "episode": plan["episode"],
    "provenance": {
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "-uno")),
        "config_sha256": plan["arm_config_sha256"], "plan_sha256": sha256(args.plan),
        "take_sha256": plan["take_sha256"], "checkpoint_sha256": None, "simulator": "Isaac Sim",
        "simulator_version": app.app.get_app_version() if hasattr(app, "app") else "6.2",
        "board": board_label(), "started_utc": started},
    "conventions": {"length": "m", "angle": "rad", "time": "s", "up_axis": "Z", "handedness": "right",
                    "origin": "robot base, level with the work surface", "quaternion_order": "wxyz",
                    "dt": 1 / CONTROL_HZ},
    "steps": steps, "bodies": tracks,
    "joints": {"names": list(arm.dof_names), "positions": measured.round(6).tolist(),
               "targets": wanted.round(6).tolist(),
               "description": {"path": "config/ur10e_arm.json", "sha256": plan["arm_config_sha256"]},
               "limits": np.column_stack([target_arm.lower_rad, target_arm.upper_rad]).tolist()},
    "state": {"part_position": part_row},
    "events": [{"type": "contact", "start": min(v), "end": max(v), "body": " and ".join(k),
                "outcome": "touched"} for k, v in touches.items()],
    "scene": {"objects": ["work surface, 1.1 x 1.4 m, level with the robot base"],
              "scale": plan["scale"], "distance_m": plan["distance_m"], "yaw_deg": plan["yaw_deg"],
              "surface_raised_m": args.raise_surface,
              "assets": [{"path": "UniversalRobots/ur10e/ur10e.usd (Isaac Sim 6.2 asset pack)",
                          "sha256": sha256(args.robot_usd), "licence": "BSD-3-Clause"}]},
    "outcome": report,
    "recorded": ["joint angles and link poses of the simulated arm at every control step",
                 "contacts between the arm's links and with the work surface"],
    "not_simulated": ["the part: its position is the one recorded with the Synria arm, scaled",
                      "the gripper: 17 cm of tool length with no weight or shape",
                      "the seed is unused: nothing in the run is random"],
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(replay) + "\n")
args.out.with_suffix(".report.json").write_text(json.dumps(report, indent=1) + "\n")
print("RESULT", json.dumps(report), {" and ".join(k): len(v) for k, v in touches.items()}, flush=True)
omni.timeline.get_timeline_interface().stop()
app.close()
