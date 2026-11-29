#!/usr/bin/env python3
"""Build the static layers of the layered Synria cell twin.

Writes, all with ``metersPerUnit = 1`` and Z up:

* ``isaac/usd/robots/synria_6dof_arm_primitive/synria_6dof_arm_primitive.usda``:
  the tracked first-party primitive URDF
  (``ros2_ws/src/synria_arm_description/urdf/synria_6dof_arm.urdf``) as a
  PhysX articulation on the cell's arm mount, one collider per link, posed
  at the URDF zero configuration with the fingers open and the base yawed
  180 degrees (see ``BASE_YAW_DEG``). The vendor
  v2 arm USD used by the Isaac Lab env is not used here: its colliders sit in
  an untracked ``configuration/`` payload that a fresh checkout does not have.
* ``isaac/usd/props/die.usda`` and ``isaac/usd/props/tray.usda``: the die and
  the tray, beside the existing ``dice_cup.usda``.
* ``isaac/usd/scenes/synria_cell_twin/``: ``robot.usda``,
  ``table_props.usda``, ``cameras_lights.usda`` and the root ``cell.usda``
  that sublayers them together with ``layouts.usda`` (written by
  ``cell_twin_layouts.py``). Props and the robot come in by reference.

Run with any Python that has ``pxr`` (``usd-core``) and numpy::

    python isaac/scripts/cell_twin_build.py
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "exts" / "embodiededge.cell_twin"))

from embodiededge.cell_twin import twin  # noqa: E402

URDF = REPO / "ros2_ws" / "src" / "synria_arm_description" / "urdf" / "synria_6dof_arm.urdf"
ARM_DIR = REPO / "isaac" / "usd" / "robots" / "synria_6dof_arm_primitive"
ARM_USD = ARM_DIR / "synria_6dof_arm_primitive.usda"
PROPS_DIR = REPO / "isaac" / "usd" / "props"
CELL_DIR = REPO / "isaac" / "usd" / "scenes" / "synria_cell_twin"

#: Authored joint state: URDF zero with the fingers open. The env's rest pose
#: (Joint3 = 1.3 rad, isaac/isaaclab_tasks/synria_pickplace/env_cfg.py) is
#: defined on the vendor model, whose Joint3 zero differs from this
#: approximate URDF; on this URDF Joint3 = 1.3 lifts the gripper 0.58 m above
#: the base, so it is not reused.
REST_POSE = {
    "Joint1": 0.0,
    "Joint2": 0.0,
    "Joint3": 0.0,
    "Joint4": 0.0,
    "Joint5": 0.0,
    "Joint6": 0.0,
    "left_finger": 0.025,
    "right_finger": -0.025,
}
#: The approximate URDF's zero pose reaches toward its own -X (gripper link at
#: (-0.311, 0, 0.095) from the base); the vendor asset's recorded gripper link
#: sits at (+0.313, +-0.025, 0.107) (reports/gripper_phase1_composition.json).
#: A 180 degree base yaw makes the twin reach over the props toward +X.
BASE_YAW_DEG = 180.0
COLORS = {
    "synria_dark": (0.08, 0.09, 0.10),
    "synria_silver": (0.70, 0.72, 0.69),
    "synria_blue": (0.10, 0.28, 0.52),
}


# ---------------------------------------------------------------------------
# Small rigid-transform helpers (column-vector convention, 4x4)
# ---------------------------------------------------------------------------


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """Return the URDF rotation Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Return the rotation matrix of ``angle`` about unit ``axis``."""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def transform(rot: np.ndarray, pos) -> np.ndarray:
    """Return a 4x4 transform from a rotation and a translation."""
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


def x_to_axis(axis: np.ndarray) -> np.ndarray:
    """Return a rotation that maps +X onto ``axis`` (USD joints use a named axis)."""
    a = axis / np.linalg.norm(axis)
    x = np.array([1.0, 0.0, 0.0])
    c = float(np.dot(x, a))
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return axis_angle(np.array([0.0, 0.0, 1.0]), math.pi)
    v = np.cross(x, a)
    return axis_angle(v, math.atan2(np.linalg.norm(v), c))


def quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Return the unit quaternion (w, x, y, z) of a rotation matrix."""
    m = rot
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def _floats(text: str | None, default: str = "0 0 0") -> list[float]:
    """Parse a URDF space-separated vector."""
    return [float(v) for v in (text or default).split()]


# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------


def _set_pose(xformable, mat: np.ndarray) -> None:
    """Author translate and orient ops from a 4x4 transform."""
    from pxr import Gf, UsdGeom

    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, mat[:3, 3])))
    w, x, y, z = quat_wxyz(mat[:3, :3])
    xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))


def _add_shape(stage, path: str, geom: ET.Element, origin: np.ndarray, color) -> object:
    """Create a Cube or Cylinder from a URDF <geometry> at a local origin."""
    from pxr import Gf, UsdGeom

    box, cyl = geom.find("box"), geom.find("cylinder")
    if box is not None:
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.0)
        _set_pose(shape, origin)
        shape.AddScaleOp().Set(Gf.Vec3f(*_floats(box.get("size"))))
    elif cyl is not None:
        shape = UsdGeom.Cylinder.Define(stage, path)
        shape.CreateRadiusAttr(float(cyl.get("radius")))
        shape.CreateHeightAttr(float(cyl.get("length")))
        shape.CreateAxisAttr(UsdGeom.Tokens.z)
        _set_pose(shape, origin)
    else:
        raise ValueError(f"unsupported URDF geometry at {path}")
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return shape


def build_robot(base_xyz: tuple[float, float, float], base_yaw_deg: float = BASE_YAW_DEG) -> dict:
    """Convert the first-party URDF into a posed PhysX articulation layer."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    root = ET.parse(URDF).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    joints = root.findall("joint")

    base_rot = axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(base_yaw_deg))
    world: dict[str, np.ndarray] = {"base_link": transform(base_rot, base_xyz)}
    joint_frames = []
    pending = list(joints)
    while pending:
        progressed = False
        for j in list(pending):
            parent, child = j.find("parent").get("link"), j.find("child").get("link")
            if parent not in world:
                continue
            org = j.find("origin")
            t_po = transform(rpy_matrix(*_floats(org.get("rpy"))), _floats(org.get("xyz")))
            jtype = j.get("type")
            axis = np.array(
                _floats(j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0")
            )
            q = REST_POSE.get(j.get("name"), 0.0)
            if jtype == "revolute":
                motion = transform(axis_angle(axis, q), [0, 0, 0])
            elif jtype == "prismatic":
                motion = transform(np.eye(3), axis / np.linalg.norm(axis) * q)
            else:
                motion = np.eye(4)
            world[child] = world[parent] @ t_po @ motion
            joint_frames.append((j, parent, child, t_po, axis, q))
            pending.remove(j)
            progressed = True
        if not progressed:
            raise ValueError("URDF joint tree is not connected to base_link")

    ARM_DIR.mkdir(parents=True, exist_ok=True)
    if ARM_USD.exists():
        ARM_USD.unlink()
    stage = Usd.Stage.CreateNew(str(ARM_USD))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetRootLayer().documentation = (
        "Synria 6-DOF arm from the first-party primitive URDF, posed at URDF zero with "
        "the fingers open on the cell mount. Generated by isaac/scripts/cell_twin_build.py; "
        "do not hand-edit."
    )
    arm = UsdGeom.Xform.Define(stage, "/SynriaArm")
    stage.SetDefaultPrim(arm.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(arm.GetPrim())

    rigid = []
    for name, link in links.items():
        col, vis = link.find("collision"), link.find("visual")
        if col is None:
            continue  # frame-only links (tool0) become plain Xforms below
        rigid.append(name)
        xf = UsdGeom.Xform.Define(stage, f"/SynriaArm/{name}")
        _set_pose(xf, world[name])
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        inertial = link.find("inertial")
        if inertial is not None:
            mass = UsdPhysics.MassAPI.Apply(xf.GetPrim())
            mass.CreateMassAttr(float(inertial.find("mass").get("value")))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*_floats(inertial.find("origin").get("xyz"))))
            ine = inertial.find("inertia")
            mass.CreateDiagonalInertiaAttr(
                Gf.Vec3f(float(ine.get("ixx")), float(ine.get("iyy")), float(ine.get("izz")))
            )
        corg = col.find("origin")
        origin = transform(rpy_matrix(*_floats(corg.get("rpy"))), _floats(corg.get("xyz")))
        mat_el = vis.find("material") if vis is not None else None
        color = COLORS.get(mat_el.get("name") if mat_el is not None else "", (0.5, 0.5, 0.5))
        shape = _add_shape(
            stage, f"/SynriaArm/{name}/collider", col.find("geometry"), origin, color
        )
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())

    UsdGeom.Scope.Define(stage, "/SynriaArm/joints")
    fixed = UsdPhysics.FixedJoint.Define(stage, "/SynriaArm/joints/root_joint")
    fixed.CreateBody1Rel().SetTargets([Sdf.Path("/SynriaArm/base_link")])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*map(float, base_xyz)))
    fixed.CreateLocalRot0Attr(Gf.Quatf(*quat_wxyz(base_rot)))
    fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    fixed.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))

    for j, parent, child, t_po, axis, q in joint_frames:
        name, jtype = j.get("name"), j.get("type")
        if jtype == "fixed" or child not in rigid:
            xf = UsdGeom.Xform.Define(stage, f"/SynriaArm/{parent}/{child}")
            _set_pose(xf, t_po)
            continue
        a_rot = x_to_axis(axis)
        frame0 = t_po[:3, :3] @ a_rot
        path = f"/SynriaArm/joints/{name}"
        lim = j.find("limit")
        lo, hi = float(lim.get("lower")), float(lim.get("upper"))
        if jtype == "revolute":
            joint = UsdPhysics.RevoluteJoint.Define(stage, path)
            joint.CreateLowerLimitAttr(math.degrees(lo))
            joint.CreateUpperLimitAttr(math.degrees(hi))
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
            drive.CreateTargetPositionAttr(math.degrees(q))
            drive.CreateStiffnessAttr(400.0)
            drive.CreateDampingAttr(40.0)
        else:
            joint = UsdPhysics.PrismaticJoint.Define(stage, path)
            joint.CreateLowerLimitAttr(lo)
            joint.CreateUpperLimitAttr(hi)
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
            drive.CreateTargetPositionAttr(q)
            drive.CreateStiffnessAttr(2000.0)
            drive.CreateDampingAttr(100.0)
        drive.CreateMaxForceAttr(float(lim.get("effort")))
        joint.CreateAxisAttr("X")
        joint.CreateBody0Rel().SetTargets([Sdf.Path(f"/SynriaArm/{parent}")])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(f"/SynriaArm/{child}")])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, t_po[:3, 3])))
        joint.CreateLocalRot0Attr(Gf.Quatf(*quat_wxyz(frame0)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalRot1Attr(Gf.Quatf(*quat_wxyz(a_rot)))
    stage.GetRootLayer().Save()
    return {
        "rigid_links": rigid,
        "joints": [j.get("name") for j, *_ in joint_frames],
        "gripper_tip_z": float(world["left_gripper"][2, 3]),
    }


# ---------------------------------------------------------------------------
# Props
# ---------------------------------------------------------------------------


def _new_stage(path: Path, doc: str):
    """Create a fresh Z-up metre stage at ``path``."""
    from pxr import Usd, UsdGeom

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetRootLayer().documentation = doc + " Generated by isaac/scripts/cell_twin_build.py."
    return stage


def _box(stage, path: str, size, center, color, collider: bool = True):
    """Define a scaled unit cube with an optional collider."""
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def build_props() -> None:
    """Write the die and the tray as rigid-body prop assets."""
    from pxr import UsdGeom, UsdPhysics

    stage = _new_stage(PROPS_DIR / "die.usda", "18 mm die, origin at its centre.")
    root = UsdGeom.Xform.Define(stage, "/Die")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.006)
    s = twin.DIE_SIZE
    _box(stage, "/Die/body", (s, s, s), (0, 0, 0), (0.95, 0.95, 0.92))
    stage.GetRootLayer().Save()

    stage = _new_stage(PROPS_DIR / "tray.usda", "Shallow tray, origin at the centre of its base.")
    root = UsdGeom.Xform.Define(stage, "/Tray")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.08)
    sx, sy, h = twin.TRAY_SIZE
    f, w = twin.TRAY_FLOOR, twin.TRAY_WALL
    color = (0.55, 0.42, 0.28)
    _box(stage, "/Tray/floor", (sx, sy, f), (0, 0, f / 2), color)
    _box(stage, "/Tray/wall_px", (w, sy, h - f), (sx / 2 - w / 2, 0, f + (h - f) / 2), color)
    _box(stage, "/Tray/wall_nx", (w, sy, h - f), (-sx / 2 + w / 2, 0, f + (h - f) / 2), color)
    _box(
        stage, "/Tray/wall_py", (sx - 2 * w, w, h - f), (0, sy / 2 - w / 2, f + (h - f) / 2), color
    )
    _box(
        stage, "/Tray/wall_ny", (sx - 2 * w, w, h - f), (0, -sy / 2 + w / 2, f + (h - f) / 2), color
    )
    stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# Cell layers
# ---------------------------------------------------------------------------


def build_robot_layer() -> None:
    """Write robot.usda: /World/Robot references the posed arm asset."""
    from pxr import UsdGeom

    stage = _new_stage(CELL_DIR / "robot.usda", "Robot sublayer of the Synria cell twin.")

    UsdGeom.Xform.Define(stage, "/World")
    robot = UsdGeom.Xform.Define(stage, twin.ROBOT_PATH)
    robot.GetPrim().GetReferences().AddReference(
        "../../robots/synria_6dof_arm_primitive/synria_6dof_arm_primitive.usda"
    )
    stage.GetRootLayer().Save()


def build_table_props_layer() -> None:
    """Write table_props.usda: physics scene, floor, table and referenced props.

    Prop poses are left unauthored here; each layout variant in layouts.usda
    supplies them (local opinions would override variant opinions).
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    stage = _new_stage(
        CELL_DIR / "table_props.usda", "Table and props sublayer of the Synria cell twin."
    )
    UsdGeom.Xform.Define(stage, "/World")
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    _box(stage, "/World/Floor", (6.0, 6.0, 0.02), (0, 0, -0.01), (0.35, 0.35, 0.36))

    UsdGeom.Xform.Define(stage, twin.TABLE_PATH)
    thick = 0.04
    height = twin.TABLE_SURFACE_Z - thick
    _box(
        stage,
        twin.TABLE_PATH + "/Top",
        (2 * twin.TABLE_HALF_X, 2 * twin.TABLE_HALF_Y, thick),
        (0, 0, height + thick / 2),
        (0.62, 0.52, 0.40),
    )
    inset = 0.05
    for sx in (-1, 1):
        for sy in (-1, 1):
            name = f"Leg_{'p' if sx > 0 else 'n'}x_{'p' if sy > 0 else 'n'}y"
            _box(
                stage,
                f"{twin.TABLE_PATH}/{name}",
                (0.04, 0.04, height),
                (sx * (twin.TABLE_HALF_X - inset), sy * (twin.TABLE_HALF_Y - inset), height / 2),
                (0.30, 0.25, 0.20),
            )

    UsdGeom.Xform.Define(stage, twin.PROPS_PATH)
    for name, asset in (("Cup", "dice_cup.usda"), ("Die", "die.usda"), ("Tray", "tray.usda")):
        prim = UsdGeom.Xform.Define(stage, f"{twin.PROPS_PATH}/{name}")
        prim.GetPrim().GetReferences().AddReference(f"../../props/{asset}")
        prim.GetPrim().CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray).Set(
            ["xformOp:translate", "xformOp:rotateZ"]
        )
    stage.GetRootLayer().Save()


def _look_at(stage, path: str, eye, target, focal: float) -> None:
    """Define a camera at ``eye`` looking at ``target`` with world Z up."""
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    cam.AddTransformOp().Set(view.GetInverse())
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * 9 / 16)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))


def build_cameras_lights_layer() -> None:
    """Write cameras_lights.usda with two cameras and the lighting variant set."""
    from pxr import Gf, UsdGeom, UsdLux

    stage = _new_stage(
        CELL_DIR / "cameras_lights.usda", "Cameras and lights sublayer of the Synria cell twin."
    )
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Cameras")
    cx = twin.ARM_BASE_XYZ[0] + 0.25
    _look_at(
        stage, "/World/Cameras/Overhead", (cx, 0.0, 1.95), (cx, 0.0001, twin.TABLE_SURFACE_Z), 18.0
    )
    _look_at(stage, "/World/Cameras/Front", (0.55, -0.62, 1.30), (-0.05, 0.0, 0.82), 18.0)

    lights = UsdGeom.Xform.Define(stage, twin.LIGHTS_PATH).GetPrim()
    vset = lights.GetVariantSets().AddVariantSet(twin.LIGHTING_VARIANT_SET)
    for name in twin.LIGHTING_VARIANTS:
        vset.AddVariant(name)
        vset.SetVariantSelection(name)
        with vset.GetVariantEditContext():
            if name == "studio":
                UsdLux.DomeLight.Define(stage, twin.LIGHTS_PATH + "/Dome").CreateIntensityAttr(
                    400.0
                )
                key = UsdLux.DistantLight.Define(stage, twin.LIGHTS_PATH + "/Key")
                key.CreateIntensityAttr(1500.0)
                key.CreateAngleAttr(1.0)
                key.AddRotateXYZOp().Set(Gf.Vec3f(35.0, 0.0, 30.0))
            elif name == "dim":
                UsdLux.DomeLight.Define(stage, twin.LIGHTS_PATH + "/Dome").CreateIntensityAttr(
                    250.0
                )
            else:
                UsdLux.DomeLight.Define(stage, twin.LIGHTS_PATH + "/Dome").CreateIntensityAttr(
                    150.0
                )
                rect = UsdLux.RectLight.Define(stage, twin.LIGHTS_PATH + "/Panel")
                rect.CreateWidthAttr(0.8)
                rect.CreateHeightAttr(0.5)
                rect.CreateIntensityAttr(12000.0)
                rect.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.9))
    vset.ClearVariantSelection()
    stage.GetRootLayer().Save()


def build_root_layer() -> None:
    """Write cell.usda: sublayers plus the default variant selections."""
    stage = _new_stage(CELL_DIR / "cell.usda", "Root stage of the Synria cell twin.")
    layer = stage.GetRootLayer()
    # Strongest first: layout and lighting choices, then the static content.
    layer.subLayerPaths = ["layouts.usda", "cameras_lights.usda", "table_props.usda", "robot.usda"]
    world = stage.OverridePrim("/World")
    stage.SetDefaultPrim(world)
    props = stage.OverridePrim(twin.PROPS_PATH)
    props.GetVariantSets().AddVariantSet(twin.LAYOUT_VARIANT_SET).SetVariantSelection(
        twin.layout_name(0)
    )
    lights = stage.OverridePrim(twin.LIGHTS_PATH)
    lights.GetVariantSets().AddVariantSet(twin.LIGHTING_VARIANT_SET).SetVariantSelection(
        twin.LIGHTING_VARIANTS[0]
    )
    layer.Save()


def main() -> int:
    """Build every static layer and print a one-line summary per asset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    info = build_robot(twin.ARM_BASE_XYZ)
    build_props()
    build_robot_layer()
    build_table_props_layer()
    build_cameras_lights_layer()
    build_root_layer()
    print(f"arm: {len(info['rigid_links'])} rigid links, joints {info['joints']}")
    print(f"layers written under {CELL_DIR.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
