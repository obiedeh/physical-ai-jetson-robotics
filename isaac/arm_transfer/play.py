"""Play a planned joint path on the larger arm in Isaac Sim and record what the arm really did.

    <isaac sim python> isaac/arm_transfer/play.py --plan PLAN.json --take TAKE.json \
        --robot-usd PATH/ur10e.usd --pace 1.0 --out REPLAY.json

The arm is an articulation driven to joint targets by the drives in its own model, with that
model's torque and speed limits, gravity on, its own links checked against each other and against
the work surface. ``--pace 2`` plays the same motion in half the time. With ``--grip`` a plain
two-finger gripper, built here from boxes, closes when the operator closed, and the part is a
solid body held by friction alone; without it the part's recorded position is only carried along
for drawing. ``--arm`` names the arm's file in ``config/`` and ``--setup``
the gripper, part, table and drives to use with it; without them it is the UR10e. The robot model is not in this repository; pass a copy from the maker or from the Isaac Sim asset pack.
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
parser.add_argument("--arm", type=Path, default=Path(__file__).resolve().parents[2] / "config" / "ur10e_arm.json")
parser.add_argument("--setup", type=Path, help="gripper, part, table and drives for another arm")
parser.add_argument("--pace", type=float, default=1.0)
parser.add_argument("--raise-surface", type=float, default=0.0,
                    help="lift the work surface (m) to prove that a contact would be recorded")
parser.add_argument("--grip", action="store_true", help="simulate the gripper and the part")
parser.add_argument("--grip-force", type=float, help="most force per finger (N)")
parser.add_argument("--opening", type=float, help="jaw opening (m)")
parser.add_argument("--part-mass", type=float, help="kg")
parser.add_argument("--friction", type=float, default=0.6)
parser.add_argument("--arm-shape", choices=("model", "fine"), default="model",
                    help="the arm's collision shape: the model's own, or cut into many closer-fitting pieces")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import numpy as np
import omni.timeline
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager
from omni.physx import get_physx_simulation_interface
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from physical_ai_lab.portable import board_label
from synria_lerobot.arm_transfer import TargetArm

PHYSICS_HZ, CONTROL_HZ = 240, 60
# The cup in the scene the takes were recorded in, before scaling (m).
PART_DIAMETER_M, PART_HEIGHT_M = 0.0413, 0.0699
COMMAND_STROKE_M = 0.025  # the operator's full finger command, per finger
CLOSED_COMMAND_M = 0.005  # a command past this is a grip
LIFTED_M = 0.02  # a part carried less than this was pushed, not picked
SETTLE_S = 1.0  # when a set-down is measured, after the fingers open
MARK_RADIUS_M = 0.03  # config/synria_placement_tolerances.json, the cup mark
UPRIGHT_DEG = 10.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*command: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *command], capture_output=True, text=True,
                          check=True).stdout.strip()


plan = json.loads(args.plan.read_text())
arm_config = json.loads(args.arm.read_text())
if plan["arm_config_sha256"] != sha256(args.arm):
    raise SystemExit("this plan was made for a different arm file")
# What the UR10e runs use; a larger arm brings its own with --setup.
setup = {
    "flange_link": "wrist_3_link", "flange_xyz_m": [0.0, 0.0, 0.0], "gripper_size": 1.0,
    "gripper_masses_kg": [0.8, 0.15, 0.15], "opening_m": 0.14, "grip_force_n": 125.0,
    "finger_stiffness_n_m": 20000.0, "finger_damping_n_s_m": 400.0, "drive_gain": 1.0, "part_mass_kg": 0.5,
    "surface": {"x_m": [0.4, 1.5], "y_m": [-0.7, 0.7]},
    "asset": "UniversalRobots/ur10e/ur10e.usd (Isaac Sim 6.2 asset pack)", "licence": "BSD-3-Clause",
} | (json.loads(args.setup.read_text()) if args.setup else {})
args.grip_force = setup["grip_force_n"] if args.grip_force is None else args.grip_force
args.opening = setup["opening_m"] if args.opening is None else args.opening
args.part_mass = setup["part_mass_kg"] if args.part_mass is None else args.part_mass
size = setup["gripper_size"]
table = plan.get("surface_height_m", 0.0)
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
if args.setup:
    span_x, span_y = setup["surface"]["x_m"], setup["surface"]["y_m"]
else:
    span_x, span_y = [plan["distance_m"] - 0.5, plan["distance_m"] + 0.6], setup["surface"]["y_m"]
box.SetTranslate(Gf.Vec3d(sum(span_x) / 2, sum(span_y) / 2, table + args.raise_surface - 0.025))
box.SetScale(Gf.Vec3f(span_x[1] - span_x[0], span_y[1] - span_y[0], 0.05))
UsdPhysics.CollisionAPI.Apply(surface.GetPrim())
scale = plan["scale"]
half_open = args.opening / 2
fingers = ("finger_left", "finger_right")


def solid(prim: Usd.Prim, mass: float) -> None:
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)


def block(path: str, centre: tuple, size: tuple) -> None:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    form = UsdGeom.XformCommonAPI(cube)
    form.SetTranslate(Gf.Vec3d(*centre))
    form.SetScale(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def add_gripper_and_part() -> None:
    """A palm on the flange, two sliding fingers along the tool's Y axis, and the part.

    The gripper is a mechanism of its own, bolted to the arm. Solved as extra joints of the arm,
    the light fingers settled up to 17 mm from their target beside the arm's stiff drives.
    """
    rubber = UsdShade.Material.Define(stage, "/World/Grip")
    contact = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    contact.CreateStaticFrictionAttr(args.friction)
    contact.CreateDynamicFrictionAttr(args.friction)
    contact.CreateRestitutionAttr(0.0)
    flange = next(p for p in Usd.PrimRange(robot) if p.GetName() == setup["flange_link"])
    # The gripper points along the tool frame's Z, whichever way the maker's flange link lies.
    seat = Gf.Matrix4d().SetRotate(Gf.Rotation(tool_turn))
    seat.SetTranslateOnly(Gf.Vec3d(*setup["flange_xyz_m"]))
    pose = seat * UsdGeom.XformCache().GetLocalToWorldTransform(flange)
    for name, mass in zip(("palm", *fingers), setup["gripper_masses_kg"], strict=True):
        body = UsdGeom.Xform.Define(stage, f"/World/Gripper/{name}")
        body.AddTransformOp().Set(pose)
        solid(body.GetPrim(), mass)
    # Shallow and no wider than the fingers, so a tall part tilted into the jaws clears it.
    block("/World/Gripper/palm/shape", (0, 0, 0.01 * size),
          (0.03 * size, 2 * half_open + 0.028 * size, 0.02 * size))
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World/Gripper/palm"))
    PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath("/World/Gripper/palm"))
    fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Gripper/palm/mount")
    fixed.CreateExcludeFromArticulationAttr(True)
    fixed.CreateBody0Rel().SetTargets([flange.GetPath()])
    fixed.CreateBody1Rel().SetTargets(["/World/Gripper/palm"])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*setup["flange_xyz_m"]))
    fixed.CreateLocalRot0Attr(Gf.Quatf(tool_turn))
    for name, side in zip(fingers, (1, -1), strict=True):
        block(f"/World/Gripper/{name}/shape", (0, side * (half_open + 0.007 * size), 0.095 * size),
              (0.03 * size, 0.014 * size, 0.15 * size))
        slide = UsdPhysics.PrismaticJoint.Define(stage, f"/World/Gripper/{name}/{name}_joint")
        slide.CreateAxisAttr("Y")
        slide.CreateBody0Rel().SetTargets(["/World/Gripper/palm"])
        slide.CreateBody1Rel().SetTargets([f"/World/Gripper/{name}"])
        slide.CreateLowerLimitAttr(-half_open if side > 0 else 0.0)
        slide.CreateUpperLimitAttr(0.0 if side > 0 else half_open)
        drive = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
        drive.CreateStiffnessAttr(setup["finger_stiffness_n_m"])
        drive.CreateDampingAttr(setup["finger_damping_n_s_m"])
        drive.CreateMaxForceAttr(4 * args.grip_force)
    x, y, z = part[0]
    body = UsdGeom.Xform.Define(stage, "/World/Part")
    body.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), max(float(z), table) + 0.001))
    solid(body.GetPrim(), args.part_mass)
    can = UsdGeom.Cylinder.Define(stage, "/World/Part/shape")
    can.CreateRadiusAttr(PART_DIAMETER_M * scale / 2)
    can.CreateHeightAttr(PART_HEIGHT_M * scale)
    UsdGeom.XformCommonAPI(can).SetTranslate(Gf.Vec3d(0, 0, PART_HEIGHT_M * scale / 2))
    UsdPhysics.CollisionAPI.Apply(can.GetPrim())
    for prim in (can.GetPrim(), surface.GetPrim(),
                 *(stage.GetPrimAtPath(f"/World/Gripper/{n}/shape") for n in fingers)):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            rubber, UsdShade.Tokens.weakerThanDescendants, "physics")


part = np.asarray(take["object_xyz_m"])
angle = math.radians(plan["yaw_deg"])
turn = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0],
                 [0, 0, 1]])


length = float(np.linalg.norm(np.subtract(arm_config["tool"]["xyz"], setup["flange_xyz_m"])))
tool_turn = Gf.Quatd(1.0)
for axis, value in zip(((1, 0, 0), (0, 1, 0), (0, 0, 1)), arm_config["tool"]["rpy"], strict=True):
    tool_turn = Gf.Quatd(math.cos(value / 2), Gf.Vec3d(*axis) * math.sin(value / 2)) * tool_turn


def place(points: np.ndarray) -> np.ndarray:
    """Points from the Synria's table to this station, scaled the way the plan was."""
    return scale * (points - [*plan["task_centre_xy_m"], 0.0]) @ turn.T + [plan["distance_m"], 0, table]


part = place(part)
# A policy that only picks up has no mark; its attempts are judged by its own lift rule.
mark = None if take["target_xy_m"] is None else place(np.array([*take["target_xy_m"], 0.0]))
if args.grip:
    add_gripper_and_part()
links = []
if args.grip:
    for name in ("palm", *fingers):
        links.append(f"/World/Gripper/{name}")
        PhysxSchema.PhysxContactReportAPI.Apply(
            stage.GetPrimAtPath(links[-1])).CreateThresholdAttr().Set(0.0)
for prim in Usd.PrimRange(robot):
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        root = str(prim.GetPath())
        PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr().Set(True)
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        links.append(str(prim.GetPath()))
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
if args.arm_shape == "fine":
    for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()):
        if prim.IsInstance():
            prim.SetInstanceable(False)
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set("convexDecomposition")
            cut = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
            cut.CreateMaxConvexHullsAttr(64)
            cut.CreateShrinkWrapAttr(True)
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
if args.grip:
    links.append("/World/Part")
engine = SimulationManager.get_physics_sim_view()
views = [engine.create_rigid_body_view(link) for link in links]


def link_poses() -> tuple[np.ndarray, np.ndarray]:
    """Every link's position and wxyz orientation, in the order of ``links``."""
    rows = np.concatenate([np.asarray(view.get_transforms()) for view in views])
    return rows[:, :3], rows[:, [6, 3, 4, 5]]


target_arm = TargetArm.load(args.arm)
names = list(target_arm.chain.joint_names)
if list(arm.dof_names) != names:
    raise SystemExit(f"joint order differs: {arm.dof_names}")
if setup["drive_gain"] != 1.0:
    stiffness, damping = (np.asarray(gain) * setup["drive_gain"] for gain in arm.get_gains())
    arm.set_gains(stiffness, damping)
gripper = None
if args.grip:
    gripper = Articulation("/World/Gripper/palm")
    gripper.initialize()
    if list(gripper.dof_names) != [f"{name}_joint" for name in fingers]:
        raise SystemExit(f"finger order differs: {gripper.dof_names}")
command = np.asarray(take["gripper_command_m"]) if args.grip else np.zeros(1)


def drive_fingers(t: float) -> None:
    """Close as the operator commanded, never pushing harder than the set force.

    The command is used, not the recorded finger position: that one dips when the part shifts
    in the fingers and would let go. Both fingers aim for the same travel, as the linkage in a
    parallel gripper makes them, so a part that sits off centre is pulled to the middle.
    """
    if gripper is None:
        return
    asked = command[min(int(round(t * plan["rate_hz"] * args.pace)), len(command) - 1)]
    together = float(np.abs(np.asarray(gripper.get_joint_positions())[0]).mean())
    goal = min(asked / COMMAND_STROKE_M * half_open, together + args.grip_force / setup["finger_stiffness_n_m"])
    gripper.set_joint_position_targets(np.array([[-goal, goal]]))


start = target(0.0)
arm.set_joint_positions(start[None])
arm.set_joint_velocities(np.zeros((1, 6)))
arm.set_joint_position_targets(start[None])
if gripper is not None:  # the arm was just moved to its first pose; bring the gripper along
    hand = target_arm.chain.forward(start, "simulation")
    facing = Gf.Matrix3d(*hand[:3, :3].T.flatten().tolist()).ExtractRotation().GetQuat()
    gripper.set_world_poses((hand[:3, 3] - length * hand[:3, 2])[None],
                            np.array([[facing.GetReal(), *facing.GetImaginary()]]))
    gripper.set_joint_positions(np.zeros((1, 2)))
    gripper.set_velocities(np.zeros((1, 6)))
drive_fingers(0.0)
for _ in range(PHYSICS_HZ):  # let the arm settle under gravity before the clock starts
    world.step(render=False)
if args.grip:
    # The model loads with the arm stretched over the table and knocks the part, so the part is
    # stood in its recorded place only now, and the run stops if it does not stay there.
    stand = views[-1]
    spot = np.array([*part[0][:2], max(part[0][2], table) + 0.0005])
    one = np.arange(1, dtype=np.int32)
    stand.set_transforms(np.array([[*spot, 0, 0, 0, 1]], dtype=np.float32), one)
    stand.set_velocities(np.zeros((1, 6), dtype=np.float32), one)
    for _ in range(PHYSICS_HZ // 2):
        world.step(render=False)
    row = np.asarray(stand.get_transforms())[0]
    if np.linalg.norm(row[:2] - spot[:2]) > 0.002 or math.hypot(row[3], row[4]) > 0.01:
        raise SystemExit(f"the part is not standing at its recorded place: {row.tolist()}")
touches.clear()

measured, wanted, velocity, effort, finger = [], [], [], [], []
tracks = {link.rsplit("/", 1)[-1]: {"position": [], "orientation": []} for link in links}
part_row = []
sub = PHYSICS_HZ // CONTROL_HZ
for step in range(steps):
    now = step / CONTROL_HZ
    q = np.asarray(arm.get_joint_positions())[0]
    if gripper is not None:
        finger.append([round(float(abs(v)), 5)
                       for v in np.asarray(gripper.get_joint_positions())[0]])
    where, facing = link_poses()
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
        drive_fingers(t)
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
    # The arm or gripper against the surface or each other; gripping the part is not counted.
    "contact_pairs": len([pair for pair in touches if "Part" not in pair
                          and not all(name.startswith("Gripper") for name in pair)]),
}
grips: list[dict] = []
if args.grip:
    where, facing = (np.asarray(tracks["Part"][key]) for key in ("position", "orientation"))
    lean = np.degrees(np.arccos(np.clip(1 - 2 * (facing[:, 1] ** 2 + facing[:, 2] ** 2), -1, 1)))
    shown = np.asarray(part_row)
    closed = np.concatenate([[0], (command > CLOSED_COMMAND_M).astype(int), [0]])
    per_sample = CONTROL_HZ / plan["rate_hz"] / args.pace
    for first, last in zip(np.flatnonzero(np.diff(closed) == 1),
                           np.flatnonzero(np.diff(closed) == -1), strict=True):
        a = min(int(first * per_sample), steps - 1)
        b = min(int(last * per_sample), steps - 1)
        after = min(b + int(SETTLE_S * CONTROL_HZ), steps - 1)
        off = where[after, :2] - shown[after, :2]
        grips.append({
            "close_s": round(a / CONTROL_HZ, 2), "open_s": round(b / CONTROL_HZ, 2),
            "released": bool(last < len(command)),
            "shown_lifted": bool(shown[a:b + 1, 2].max() >= table + LIFTED_M),
            "lifted": bool(where[a:b + 1, 2].max() >= table + LIFTED_M),
            "off_shown_mm": round(float(np.linalg.norm(off)) * 1000, 1),
            "lean_deg": round(float(lean[after]), 1)})

    def held(height: np.ndarray, needed_m: float, hold_s: float) -> bool:
        """Raised by the needed height without a break for the needed time."""
        longest = count = 0
        for up in height >= table + needed_m:
            count = count + 1 if up else 0
            longest = max(longest, count)
        return bool(longest > hold_s * CONTROL_HZ)

    def placed(spot: np.ndarray, lifted: str, tilt: float) -> bool:
        return bool(np.linalg.norm(spot[:2] - mark[:2]) <= MARK_RADIUS_M * scale
                    and tilt <= UPRIGHT_DEG and grips and grips[-1]["released"]
                    and any(grip[lifted] for grip in grips))

    report |= {
        "grips": len(grips),
        "first_grip_lifted": bool(grips and grips[0]["lifted"]),
        "first_set_down_off_shown_mm": grips[0]["off_shown_mm"] if grips else None,
        "first_set_down_lean_deg": grips[0]["lean_deg"] if grips else None,
    }
    report |= {
        "held": held(where[:, 2], take["policy"]["lift_m"] * scale, take["policy"]["hold_s"]),
        "shown_held": take["policy"]["success"],
        "highest_lift_mm": round(float(where[:, 2].max() - table) * 1000, 1),
    } if mark is None else {
        "part_off_mark_mm": round(float(np.linalg.norm(where[-1, :2] - mark[:2])) * 1000, 1),
        "part_lean_deg": round(float(lean[-1]), 1),
        "placed": placed(where[-1], "lifted", float(lean[-1])),
        "shown_placed": placed(shown[-1], "shown_lifted", 0.0),
    }
replay = {
    "schema": "simulation_replay_v1",
    "run_id": f"arm_transfer_ep{plan['episode']:03d}_x{plan['scale']:g}_pace{args.pace:g}{'_grip' if args.grip else ''}",
    "lane": "simulation",
    "task": "cup pick and place, scaled" if mark is not None else "cup pick up and hold, scaled",
    "policy": "human demonstration on the Synria leader arm, joint path solved by inverse kinematics" if mark is not None else (
        f"recorded motion of {take['policy']['policy_id']} on the simulated Synria arm, joint path solved by inverse "
        "kinematics; the policy does not run on this arm"),
    "seed": 0, "episode": plan["episode"],
    "provenance": {
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "-uno")),
        "config_sha256": plan["arm_config_sha256"], "plan_sha256": sha256(args.plan),
        "take_sha256": plan["take_sha256"], "checkpoint_sha256": take.get("policy", {}).get("checkpoint_sha256"), "simulator": "Isaac Sim",
        "simulator_version": app.app.get_app_version() if hasattr(app, "app") else "6.2",
        "board": board_label(), "started_utc": started},
    "conventions": {"length": "m", "angle": "rad", "time": "s", "up_axis": "Z", "handedness": "right",
                    "origin": "robot base" if table else "robot base, level with the work surface", "quaternion_order": "wxyz",
                    "dt": 1 / CONTROL_HZ},
    **({"setup": {k: v for k, v in setup.items() if k != "note"}} if args.setup else {}),
    "steps": steps, "bodies": tracks,
    "joints": {"names": names, "positions": measured.round(6).tolist(),
               "targets": wanted.round(6).tolist(),
               "description": {"path": f"config/{args.arm.name}", "sha256": plan["arm_config_sha256"]},
               "limits": np.column_stack([target_arm.lower_rad, target_arm.upper_rad]).tolist()},
    "grips": grips,
    "state": {"part_position": part_row, **({"finger_travel": finger} if args.grip else {})},
    "events": [{"type": "contact", "start": min(v), "end": max(v), "body": " and ".join(k),
                "outcome": "touched"} for k, v in touches.items()],
    "scene": {"objects": [f"work surface, {span_x[1] - span_x[0]:.1f} x {span_y[1] - span_y[0]:.1f} m, " + (
                  f"{table:g} m above the robot base" if table else "level with the robot base")],
              "scale": plan["scale"], "distance_m": plan["distance_m"], "yaw_deg": plan["yaw_deg"],
              "surface_height_m": table, "lift_m": plan.get("lift_m", 0.0), "surface_raised_m": args.raise_surface,
              **({"arm_collision_shape": "convex decomposition"} if args.arm_shape == "fine" else {}),
              "assets": [{"path": setup["asset"],
                          "sha256": sha256(args.robot_usd), "licence": setup["licence"]}]},
    "outcome": report,
    **({"grip": {"force_n": args.grip_force, "part_mass_kg": args.part_mass,
                 "friction": args.friction, "opening_m": 2 * half_open}} if args.grip else {}),
    "recorded": [*(["fingers and part, held by friction"] if args.grip else []),
                 "joint angles and link poses of the simulated arm at every control step",
                 "contacts between the arm's links and with the work surface"],
    "not_simulated": [*(["any maker's gripper: this one is plain boxes with a set force",
                         "the hollow of the cup: the part is a solid cylinder of the cup's size",
                         "state.part_position is where the part was in the Synria take, scaled"]
                        if args.grip else
                        ["the part: its position is the one recorded with the Synria arm, scaled",
                         f"the gripper: {length * 100:.0f} cm of tool length with no weight or shape"]),
                      "the seed is unused: nothing in the run is random"],
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(replay) + "\n")
args.out.with_suffix(".report.json").write_text(json.dumps(report, indent=1) + "\n")
print("RESULT", json.dumps(report), {" and ".join(k): len(v) for k, v in touches.items()}, flush=True)
omni.timeline.get_timeline_interface().stop()
app.close()
