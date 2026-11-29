"""Tests for the Synria cell twin layout sampler and validator.

The sampler tests run anywhere. The validator tests need OpenUSD (``pxr``,
from ``usd-core`` or Isaac Sim's Python) and are skipped without it. Each
validator check is shown to fail on a deliberately broken stage, so a 50/50
pass is not a check that cannot fail.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "exts" / "embodiededge.cell_twin"))

from embodiededge.cell_twin import twin  # noqa: E402

CELL = REPO / "isaac" / "usd" / "scenes" / "synria_cell_twin" / "cell.usda"


def test_sampler_is_seeded_and_per_layout() -> None:
    a = twin.sample_layouts(5, 2026)
    b = twin.sample_layouts(5, 2026)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]
    # Layout i depends only on its own seed.
    assert twin.sample_layout(3, 2026).to_dict() == a[3].to_dict()
    assert twin.sample_layout(0, 7).to_dict() != a[0].to_dict()


def test_sampled_layouts_are_in_reach_and_apart() -> None:
    for layout in twin.sample_layouts(50, 2026):
        poses = layout.props
        assert set(poses) == set(twin.PROP_ORDER)
        for name, p in poses.items():
            assert twin.in_reach(p.x, p.y), (layout.name, name)
            assert math.isclose(p.z, twin.TABLE_SURFACE_Z + twin.PROP_ORIGIN_DZ[name])
        names = list(poses)
        for i, n1 in enumerate(names):
            for n2 in names[i + 1 :]:
                gap = math.hypot(poses[n1].x - poses[n2].x, poses[n1].y - poses[n2].y)
                assert gap >= twin.PROP_FOOTPRINT_R[n1] + twin.PROP_FOOTPRINT_R[n2]


def test_in_reach_band() -> None:
    bx, by, _ = twin.ARM_BASE_XYZ
    assert twin.in_reach(bx + 0.25, by)
    assert not twin.in_reach(bx + 0.10, by)  # inside the base clearance
    assert not twin.in_reach(bx + 0.40, by)  # beyond the spawn radius
    assert not twin.in_reach(bx - 0.25, by)  # behind the arm


def test_geometry_matches_training_task() -> None:
    from isaac.isaaclab_tasks.synria_pickplace import task_geometry as tg

    assert twin.TABLE_SURFACE_Z == pytest.approx(tg.TABLE_SURFACE_Z)
    assert twin.ARM_BASE_XYZ[:2] == pytest.approx(tg.TRAIN_ARM_BASE_XY)
    assert twin.REACH_MAX_R == pytest.approx(tg.GRASPABLE_SPAWN_RADIUS_M)


# ---------------------------------------------------------------------------
# Validator (needs pxr)
# ---------------------------------------------------------------------------


@pytest.fixture()
def stage():
    usd = pytest.importorskip("pxr.Usd")
    stage = usd.Stage.Open(str(CELL))
    twin.select_variants(stage, twin.layout_name(0), twin.LIGHTING_VARIANTS[0])
    yield stage
    # Edits made in the root layer stay in the shared layer registry; drop them.
    for layer in stage.GetUsedLayers():
        if layer.dirty:
            layer.Reload(force=True)


def _failed(result: dict) -> list[str]:
    return [k for k, c in result["checks"].items() if not c["passed"]]


def test_committed_layouts_validate(stage) -> None:
    names = twin.variant_names(stage, twin.PROPS_PATH, twin.LAYOUT_VARIANT_SET)
    assert names == [twin.layout_name(i) for i in range(50)]
    for name in names:
        twin.select_variants(stage, name)
        result = twin.validate_stage(stage, name)
        assert result["passed"], (name, _failed(result))
        assert set(result["checks"]) == set(twin.CHECK_NAMES)


def test_committed_layouts_match_sampler(stage) -> None:
    for layout in twin.sample_layouts(50, 2026):
        twin.select_variants(stage, layout.name)
        cup = stage.GetPrimAtPath(twin.PROPS_PATH + "/Cup").GetAttribute("xformOp:translate").Get()
        assert tuple(cup) == pytest.approx(
            (layout.props["Cup"].x, layout.props["Cup"].y, layout.props["Cup"].z)
        )


def test_overlap_is_detected(stage) -> None:
    from pxr import Usd

    cup = stage.GetPrimAtPath(twin.PROPS_PATH + "/Cup")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        die = stage.GetPrimAtPath(twin.PROPS_PATH + "/Die").GetAttribute("xformOp:translate")
        x, y, _ = cup.GetAttribute("xformOp:translate").Get()
        die.Set((x, y, twin.TABLE_SURFACE_Z + 0.02))
    result = twin.validate_stage(stage)  # no layout name: layout_applied is skipped
    assert "no_interpenetration_t0" in _failed(result)
    assert "layout_applied" not in _failed(result)


def test_stale_pose_override_is_detected_and_cleared(stage) -> None:
    from pxr import Usd

    cup = stage.GetPrimAtPath(twin.PROPS_PATH + "/Cup").GetAttribute("xformOp:translate")
    with Usd.EditContext(stage, stage.GetRootLayer()):
        cup.Set(cup.Get())  # what PhysX writes back when the timeline stops
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(twin.PROPS_PATH).GetVariantSet(
            twin.LAYOUT_VARIANT_SET
        ).SetVariantSelection(twin.layout_name(1))
    assert "layout_applied" in _failed(twin.validate_stage(stage, twin.layout_name(1)))
    twin.select_variants(stage, twin.layout_name(1))  # clears the override
    assert twin.validate_stage(stage, twin.layout_name(1))["passed"]


def test_missing_link_collider_is_detected(stage) -> None:
    prim = stage.GetPrimAtPath(twin.ROBOT_PATH + "/link3/collider")
    assert prim
    prim.SetActive(False)
    assert "robot_link_colliders" in _failed(twin.validate_stage(stage, twin.layout_name(0)))


def test_units_are_checked(stage) -> None:
    from pxr import UsdGeom

    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    assert "meters_per_unit" in _failed(twin.validate_stage(stage, twin.layout_name(0)))


def test_missing_prim_and_out_of_reach_are_detected(stage) -> None:
    from pxr import Usd

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath("/World/Cameras/Front").SetActive(False)
        stage.GetPrimAtPath(twin.PROPS_PATH + "/Tray").GetAttribute("xformOp:translate").Set(
            (0.5, 0.3, twin.TABLE_SURFACE_Z)
        )
    failed = _failed(twin.validate_stage(stage))
    assert "required_prims" in failed
    assert "props_in_reach" in failed
