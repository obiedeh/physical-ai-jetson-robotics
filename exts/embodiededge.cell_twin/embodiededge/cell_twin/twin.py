"""Layout sampling and validation for the layered Synria cell twin.

This module is the single source of the cell twin's rules. The Kit extension
panel, the layout generator (``isaac/scripts/cell_twin_layouts.py``) and the
Isaac Sim measurement script all call it, so a layout means the same thing in
every tool.

The sampler is pure Python. The layer writer and the validator need ``pxr``
(OpenUSD): inside Kit it comes with the app, offline it comes from
``usd-core``. ``pxr`` is imported inside the functions that need it, so the
sampler stays importable on a machine without OpenUSD.

Geometry constants mirror ``isaac/isaaclab_tasks/synria_pickplace/task_geometry.py``
(training frame: arm base at (-0.22, 0, 0.79), graspable spawn radius 0.35 m);
``tests/test_cell_twin.py`` checks that they still agree.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Cell geometry (metres, world frame, Z up)
# ---------------------------------------------------------------------------

#: Table top surface height, TABLE_HEIGHT 0.75 + TABLE_THICKNESS 0.04.
TABLE_SURFACE_Z: float = 0.79
#: Table top half extents in X and Y (1.20 m by 0.80 m table).
TABLE_HALF_X: float = 0.60
TABLE_HALF_Y: float = 0.40
#: Arm base mount, task_geometry.TRAIN_ARM_BASE_XY at the table surface.
ARM_BASE_XYZ: tuple[float, float, float] = (-0.22, 0.0, TABLE_SURFACE_Z)
#: Radius of the arm's base column collider (first-party URDF base_link).
ARM_BASE_COLUMN_R: float = 0.06
#: Reachable placement band around the arm base. The outer radius is
#: task_geometry.GRASPABLE_SPAWN_RADIUS_M; the inner radius keeps props clear
#: of the base column; the angle keeps them in front of the arm.
REACH_MIN_R: float = 0.15
REACH_MAX_R: float = 0.35
REACH_MAX_ANGLE_DEG: float = 70.0
#: Free space kept between prop footprints and to the table edge.
PROP_CLEARANCE: float = 0.01

#: Prop footprint: bounding-circle radius in XY and the height of the prop's
#: origin above the table surface.
CUP_RADIUS: float = 0.021  # dice_cup.usda outer radius, origin at its base
DIE_SIZE: float = 0.018  # build_synria_ludo_scene.DIE_SIZE, origin at its centre
TRAY_SIZE: tuple[float, float, float] = (0.12, 0.09, 0.015)  # outer x, y, wall height
TRAY_FLOOR: float = 0.004
TRAY_WALL: float = 0.004

PROP_FOOTPRINT_R: dict[str, float] = {
    "Tray": math.hypot(TRAY_SIZE[0], TRAY_SIZE[1]) / 2.0,
    "Cup": CUP_RADIUS,
    "Die": DIE_SIZE * math.sqrt(2.0) / 2.0,
}
PROP_ORIGIN_DZ: dict[str, float] = {"Tray": 0.0, "Cup": 0.0, "Die": DIE_SIZE / 2.0}
#: Sampling order: the largest footprint first gives rejection sampling room.
PROP_ORDER: tuple[str, ...] = ("Tray", "Cup", "Die")

# ---------------------------------------------------------------------------
# Stage contract
# ---------------------------------------------------------------------------

PROPS_PATH = "/World/Props"
LIGHTS_PATH = "/World/Lights"
ROBOT_PATH = "/World/Robot"
TABLE_PATH = "/World/Table"
LAYOUT_VARIANT_SET = "layout"
LIGHTING_VARIANT_SET = "lighting"
LIGHTING_VARIANTS: tuple[str, ...] = ("studio", "dim", "overhead_rect")

REQUIRED_PRIMS: tuple[str, ...] = (
    "/World",
    "/World/PhysicsScene",
    "/World/Floor",
    TABLE_PATH,
    TABLE_PATH + "/Top",
    ROBOT_PATH,
    PROPS_PATH,
    PROPS_PATH + "/Cup",
    PROPS_PATH + "/Die",
    PROPS_PATH + "/Tray",
    "/World/Cameras/Overhead",
    "/World/Cameras/Front",
    LIGHTS_PATH,
)
#: Rigid links the first-party Synria URDF gives a collision body.
EXPECTED_ROBOT_LINKS: tuple[str, ...] = (
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "left_gripper",
    "right_gripper",
)
#: Overlap deeper than this on every separating axis counts as interpenetration.
#: Resting contact (a prop's base on the table top) overlaps by zero.
PENETRATION_TOL_M: float = 1e-4

#: Prop transform attributes a layout variant authors.
POSE_ATTRS: tuple[str, ...] = ("xformOp:translate", "xformOp:rotateZ")

CHECK_NAMES: tuple[str, ...] = (
    "required_prims",
    "layout_applied",
    "meters_per_unit",
    "robot_link_colliders",
    "props_in_reach",
    "no_interpenetration_t0",
)


def layout_name(index: int) -> str:
    """Return the variant name for layout ``index`` (``layout_000`` style)."""
    return f"layout_{index:03d}"


# ---------------------------------------------------------------------------
# Sampling (pure Python)
# ---------------------------------------------------------------------------


@dataclass
class PropPose:
    """Position (metres) and yaw (degrees) of one prop's origin."""

    x: float
    y: float
    z: float
    yaw_deg: float


@dataclass
class Layout:
    """One seeded cell layout: a pose per prop and the seed that made it."""

    name: str
    seed: int
    attempts: int
    props: dict[str, PropPose] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return a JSON-ready dict."""
        return asdict(self)


def in_reach(x: float, y: float) -> bool:
    """Return True when (x, y) lies in the reachable band in front of the arm."""
    dx, dy = x - ARM_BASE_XYZ[0], y - ARM_BASE_XYZ[1]
    r = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx))
    return REACH_MIN_R <= r <= REACH_MAX_R and abs(ang) <= REACH_MAX_ANGLE_DEG


def sample_layout(index: int, base_seed: int, max_attempts: int = 10000) -> Layout:
    """Sample one layout by rejection: centres in reach, footprints apart.

    Each layout has its own seed (``base_seed + index``), so any single layout
    can be regenerated without the others.

    Raises:
        RuntimeError: when no layout is found in ``max_attempts`` draws.
    """
    seed = base_seed + index
    rng = random.Random(seed)
    for attempt in range(1, max_attempts + 1):
        placed: dict[str, PropPose] = {}
        ok = True
        for name in PROP_ORDER:
            fp = PROP_FOOTPRINT_R[name]
            r = rng.uniform(REACH_MIN_R, REACH_MAX_R)
            ang = math.radians(rng.uniform(-REACH_MAX_ANGLE_DEG, REACH_MAX_ANGLE_DEG))
            x = ARM_BASE_XYZ[0] + r * math.cos(ang)
            y = ARM_BASE_XYZ[1] + r * math.sin(ang)
            yaw = 0.0 if name == "Cup" else rng.uniform(-90.0, 90.0)
            if (
                abs(x) > TABLE_HALF_X - fp - PROP_CLEARANCE
                or abs(y) > TABLE_HALF_Y - fp - PROP_CLEARANCE
            ):
                ok = False
                break
            if (
                math.hypot(x - ARM_BASE_XYZ[0], y - ARM_BASE_XYZ[1])
                < ARM_BASE_COLUMN_R + fp + PROP_CLEARANCE
            ):
                ok = False
                break
            for other, pose in placed.items():
                gap = math.hypot(x - pose.x, y - pose.y)
                if gap < fp + PROP_FOOTPRINT_R[other] + PROP_CLEARANCE:
                    ok = False
                    break
            if not ok:
                break
            placed[name] = PropPose(
                round(x, 6),
                round(y, 6),
                round(TABLE_SURFACE_Z + PROP_ORIGIN_DZ[name], 6),
                round(yaw, 3),
            )
        if ok:
            return Layout(layout_name(index), seed, attempt, placed)
    raise RuntimeError(f"no layout found for seed {seed} in {max_attempts} attempts")


def sample_layouts(count: int, base_seed: int) -> list[Layout]:
    """Sample ``count`` layouts with seeds ``base_seed .. base_seed + count - 1``."""
    return [sample_layout(i, base_seed) for i in range(count)]


# ---------------------------------------------------------------------------
# Layer writing (needs pxr)
# ---------------------------------------------------------------------------


def write_layouts_layer(layouts: list[Layout], path: str | Path) -> None:
    """Write the layout variant set on ``/World/Props`` as its own layer.

    Each variant authors only the props' ``xformOp:translate`` and
    ``xformOp:rotateZ``; the props themselves are defined, by reference, in
    ``table_props.usda``. The layer is a sublayer of the root cell stage.
    """
    from pxr import Sdf, Usd, UsdGeom

    path = Path(path)
    layer = Sdf.Layer.CreateNew(str(path)) if not path.exists() else Sdf.Layer.FindOrOpen(str(path))
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    layer.documentation = (
        "Seeded cell layouts, one variant per layout. Generated by "
        "isaac/scripts/cell_twin_layouts.py; do not hand-edit."
    )
    stage.OverridePrim("/World")
    props = stage.OverridePrim(PROPS_PATH)
    vset = props.GetVariantSets().AddVariantSet(LAYOUT_VARIANT_SET)
    for layout in layouts:
        vset.AddVariant(layout.name)
        vset.SetVariantSelection(layout.name)
        with vset.GetVariantEditContext():
            for name, pose in layout.props.items():
                prim = stage.OverridePrim(f"{PROPS_PATH}/{name}")
                prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(
                    (pose.x, pose.y, pose.z)
                )
                prim.CreateAttribute("xformOp:rotateZ", Sdf.ValueTypeNames.Double).Set(pose.yaw_deg)
    vset.ClearVariantSelection()
    layer.Save()


# ---------------------------------------------------------------------------
# Validation (needs pxr)
# ---------------------------------------------------------------------------


def _check(passed: bool, detail: str, **extra) -> dict:
    """Return one check result."""
    return {"passed": bool(passed), "detail": detail, **extra}


def _collider_prims(root_prim) -> list:
    """Return descendants of ``root_prim`` (itself included) with an enabled collider."""
    from pxr import Usd, UsdPhysics

    found = []
    for prim in Usd.PrimRange(root_prim):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            if enabled is None or enabled:
                found.append(prim)
    return found


def _rigid_links(robot_prim) -> list:
    """Return prims under the robot that carry RigidBodyAPI."""
    from pxr import Usd, UsdPhysics

    return [p for p in Usd.PrimRange(robot_prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]


def _obb(cache, prim) -> tuple[list, list]:
    """Return the world corners and face axes of the prim's oriented bound.

    The box is the prim's local extent carried by its local-to-world matrix,
    so a rotated tray or a tilted link keeps a tight box.
    """
    from pxr import Gf

    box = cache.ComputeWorldBound(prim)
    rng, mat = box.GetRange(), box.GetMatrix()
    lo, hi = rng.GetMin(), rng.GetMax()
    corners = [
        mat.Transform(Gf.Vec3d(x, y, z))
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
    ]
    axes = []
    for unit in (Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1)):
        v = mat.TransformDir(unit)
        if v.GetLength() > 1e-12:
            axes.append(v.GetNormalized())
    return corners, axes


def _penetration_depth(a, b) -> float:
    """Return the separating-axis overlap of two oriented boxes.

    The result is the smallest overlap over the 15 candidate axes (face
    normals of both boxes and their pairwise cross products): negative when
    the boxes are apart, zero when they touch, positive when they intersect.
    """
    (ca, axa), (cb, axb) = a, b
    axes = list(axa) + list(axb)
    for u in axa:
        for v in axb:
            w = u ^ v  # Gf cross product
            if w.GetLength() > 1e-9:
                axes.append(w.GetNormalized())
    depth = float("inf")
    for ax in axes:
        pa = [c * ax for c in ca]
        pb = [c * ax for c in cb]
        depth = min(depth, min(max(pa), max(pb)) - max(min(pa), min(pb)))
        if depth < -1.0:
            break
    return depth


def validate_stage(stage, layout: str | None = None) -> dict:
    """Run every cell check on a composed stage and return the results.

    Checks:
      required_prims: every prim in ``REQUIRED_PRIMS`` exists and is active,
        and the lights variant defines at least one light.
      layout_applied: each prop's pose attributes take their strongest
        opinion from the selected layout variant, so a stronger local
        opinion (for example a pose PhysX wrote back to the edit target when
        the timeline stopped) cannot silently replace the layout.
      meters_per_unit: the stage and every used layer that authors
        ``metersPerUnit`` say 1.0, and the stage's up axis is Z.
      robot_link_colliders: each rigid link under ``/World/Robot`` has an
        enabled collider of its own, and the expected links are all there.
      props_in_reach: each prop origin lies in the reachable band.
      no_interpenetration_t0: no collider pair among props, robot links and
        table or floor overlaps deeper than ``PENETRATION_TOL_M``, using a
        separating-axis test on each collider's oriented bounding box at the
        authored (t = 0) pose. Exact for boxes; for cylinders and the cup mesh
        the box is larger than the shape, so a pass means no overlap and a
        fail may be a near miss. Robot-to-robot and static-to-static pairs
        are not checked.

    Args:
        stage: an open ``Usd.Stage`` with the wanted variants selected.
        layout: the selected layout name, recorded in the result only.
    """
    from pxr import Usd, UsdGeom, UsdLux, UsdPhysics

    checks: dict[str, dict] = {}

    # required_prims
    missing = [
        p
        for p in REQUIRED_PRIMS
        if not (stage.GetPrimAtPath(p) and stage.GetPrimAtPath(p).IsActive())
    ]
    lights_root = stage.GetPrimAtPath(LIGHTS_PATH)
    n_lights = 0
    if lights_root:
        n_lights = sum(1 for p in Usd.PrimRange(lights_root) if p.HasAPI(UsdLux.LightAPI))
    if n_lights == 0:
        missing.append(LIGHTS_PATH + "/<any light>")
    checks["required_prims"] = _check(
        not missing,
        "all present" if not missing else "missing: " + ", ".join(missing),
        checked=len(REQUIRED_PRIMS) + 1,
        lights=n_lights,
    )

    # layout_applied
    stale = []
    if layout is not None:
        tag = f"{{{LAYOUT_VARIANT_SET}={layout}}}"
        for name in PROP_ORDER:
            prim = stage.GetPrimAtPath(f"{PROPS_PATH}/{name}")
            for attr_name in POSE_ATTRS:
                attr = prim.GetAttribute(attr_name) if prim else None
                stack = attr.GetPropertyStack() if attr else []
                if not stack or tag not in str(stack[0].path):
                    src = (
                        f"{Path(stack[0].layer.identifier).name}:{stack[0].path}"
                        if stack
                        else "none"
                    )
                    stale.append(f"{name}.{attr_name} from {src}")
    checks["layout_applied"] = _check(
        not stale,
        ("layout not given" if layout is None else f"prop poses come from variant {layout}")
        if not stale
        else "overridden: " + "; ".join(stale),
        overridden=stale,
    )

    # meters_per_unit
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    up = UsdGeom.GetStageUpAxis(stage)
    bad_layers = []
    for layer in stage.GetUsedLayers():
        if layer.anonymous:
            continue
        root = layer.pseudoRoot
        if root.HasInfo("metersPerUnit") and abs(root.GetInfo("metersPerUnit") - 1.0) > 1e-12:
            bad_layers.append(f"{Path(layer.realPath).name}={root.GetInfo('metersPerUnit')}")
    mpu_ok = abs(mpu - 1.0) < 1e-12 and up == UsdGeom.Tokens.z and not bad_layers
    checks["meters_per_unit"] = _check(
        mpu_ok,
        f"stage metersPerUnit={mpu}, upAxis={up}"
        + (f"; layers off: {bad_layers}" if bad_layers else ""),
        meters_per_unit=mpu,
        up_axis=str(up),
    )

    # robot_link_colliders
    robot = stage.GetPrimAtPath(ROBOT_PATH)
    links = _rigid_links(robot) if robot else []
    no_collider = []
    for link in links:
        own = [
            c
            for c in _collider_prims(link)
            if not (c != link and c.HasAPI(UsdPhysics.RigidBodyAPI))
            and not any(o.HasAPI(UsdPhysics.RigidBodyAPI) for o in _ancestors_until(c, link))
        ]
        if not own:
            no_collider.append(link.GetName())
    names = {link.GetName() for link in links}
    absent = [n for n in EXPECTED_ROBOT_LINKS if n not in names]
    checks["robot_link_colliders"] = _check(
        bool(links) and not no_collider and not absent,
        f"{len(links)} rigid links, {len(links) - len(no_collider)} with a collider"
        + (f"; without: {no_collider}" if no_collider else "")
        + (f"; expected but absent: {absent}" if absent else ""),
        links=len(links),
        links_with_collider=len(links) - len(no_collider),
    )

    # props_in_reach
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    out_of_reach = []
    prop_xy = {}
    for name in PROP_ORDER:
        prim = stage.GetPrimAtPath(f"{PROPS_PATH}/{name}")
        if not prim:
            out_of_reach.append(f"{name} missing")
            continue
        t = xcache.GetLocalToWorldTransform(prim).ExtractTranslation()
        prop_xy[name] = (round(t[0], 4), round(t[1], 4))
        if not in_reach(t[0], t[1]):
            out_of_reach.append(f"{name} at ({t[0]:.3f}, {t[1]:.3f})")
    checks["props_in_reach"] = _check(
        not out_of_reach,
        "all in reach" if not out_of_reach else "; ".join(out_of_reach),
        prop_xy=prop_xy,
    )

    # no_interpenetration_t0
    bcache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
            UsdGeom.Tokens.proxy,
            UsdGeom.Tokens.guide,
        ],
        useExtentsHint=False,
    )
    groups: dict[str, list] = {}
    for name in PROP_ORDER:
        prim = stage.GetPrimAtPath(f"{PROPS_PATH}/{name}")
        if prim:
            groups[f"prop:{name}"] = [(c, _obb(bcache, c)) for c in _collider_prims(prim)]
    robot_boxes = [(c, _obb(bcache, c)) for c in (_collider_prims(robot) if robot else [])]
    static_boxes = []
    for path in (TABLE_PATH, "/World/Floor"):
        prim = stage.GetPrimAtPath(path)
        if prim:
            static_boxes += [(c, _obb(bcache, c)) for c in _collider_prims(prim)]
    hits = []
    worst = -math.inf
    pairs = 0
    prop_keys = list(groups)

    def _test(a_list, b_list):
        nonlocal worst, pairs
        for pa, ba in a_list:
            for pb, bb in b_list:
                pairs += 1
                d = _penetration_depth(ba, bb)
                worst = max(worst, d)
                if d > PENETRATION_TOL_M:
                    hits.append(f"{pa.GetPath()} x {pb.GetPath()} ({d * 1000:.2f} mm)")

    for i, ka in enumerate(prop_keys):
        for kb in prop_keys[i + 1 :]:
            _test(groups[ka], groups[kb])
        _test(groups[ka], robot_boxes)
        _test(groups[ka], static_boxes)
    _test(robot_boxes, static_boxes)
    checks["no_interpenetration_t0"] = _check(
        not hits,
        f"{pairs} collider pairs, deepest overlap {worst * 1000:.3f} mm"
        + (f"; overlapping: {hits[:6]}" if hits else ""),
        pairs=pairs,
        deepest_overlap_mm=round(worst * 1000, 4),
        overlaps=hits,
    )

    return {
        "layout": layout,
        "passed": all(c["passed"] for c in checks.values()),
        "checks": checks,
    }


def _ancestors_until(prim, stop):
    """Yield the ancestors of ``prim`` up to, not including, ``stop``."""
    p = prim.GetParent()
    while p and p != stop:
        yield p
        p = p.GetParent()


def select_variants(stage, layout: str | None = None, lighting: str | None = None) -> None:
    """Select layout and lighting variants in the stage's session layer.

    The session layer keeps the selection out of the files on disk, so the
    panel and the scripts can switch variants without dirtying the cell.
    Selecting a layout first drops prop pose opinions left in the root or
    session layer (see :func:`clear_pose_overrides`), which would otherwise
    hide the variant's poses.
    """
    from pxr import Usd

    if layout is not None:
        clear_pose_overrides(stage)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        if layout is not None:
            stage.GetPrimAtPath(PROPS_PATH).GetVariantSet(LAYOUT_VARIANT_SET).SetVariantSelection(
                layout
            )
        if lighting is not None:
            stage.GetPrimAtPath(LIGHTS_PATH).GetVariantSet(
                LIGHTING_VARIANT_SET
            ).SetVariantSelection(lighting)


def clear_pose_overrides(stage) -> list[str]:
    """Remove prop pose opinions from the stage's root and session layers.

    No file of the cell authors a prop pose outside the layout variants, so
    any such opinion in these two layers is transient. In Kit, stopping the
    timeline makes PhysX write each rigid body's pose back to the edit
    target (the root layer, in memory); replicator's ``orchestrator.step``
    plays and stops the timeline too. That local opinion is stronger than
    the variant, so every later layout switch would keep the old pose.

    Returns:
        The attribute paths that were cleared.
    """
    cleared = []
    for layer in (stage.GetRootLayer(), stage.GetSessionLayer()):
        for name in PROP_ORDER:
            prim_spec = layer.GetPrimAtPath(f"{PROPS_PATH}/{name}")
            if prim_spec is None:
                continue
            for attr_name in POSE_ATTRS:
                if attr_name in prim_spec.attributes:
                    prim_spec.RemoveProperty(prim_spec.attributes[attr_name])
                    cleared.append(f"{Path(layer.identifier).name}:{PROPS_PATH}/{name}.{attr_name}")
    return cleared


def variant_names(stage, prim_path: str, set_name: str) -> list[str]:
    """Return the variant names of one variant set, empty when it is absent."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.GetVariantSets().HasVariantSet(set_name):
        return []
    return list(prim.GetVariantSet(set_name).GetVariantNames())


def validate_layout_file(cell_path: str | Path, layout: str, lighting: str | None = None) -> dict:
    """Open the cell stage, select one layout and validate it."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(cell_path))
    select_variants(stage, layout, lighting)
    return validate_stage(stage, layout)
