"""Tests for the CAD/BIM twin scripts (isaac/scan_to_twin/cad/).

They need OpenUSD (``pxr``) and are skipped without it. The stage built here mimics the
converter's output where it matters: elements are instanceable prims carrying metadata for
both the IFC occurrence and its type object, and furniture sits under its space.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pxr")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "isaac" / "scan_to_twin" / "cad"))

import prepare_cad_twin as pct  # noqa: E402
from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402


def _element(stage: Usd.Stage, path: str, cls: str, gid: str, name: str, type_gid: str) -> Usd.Prim:
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    for c, g, n in ((cls, gid, name), (cls + "TYPE", type_gid, name + " type")):
        prim.CreateAttribute(f"omni:hoops:metadata:{c}:GlobalId", Sdf.ValueTypeNames.String).Set(g)
        prim.CreateAttribute(f"omni:hoops:metadata:{c}:Name", Sdf.ValueTypeNames.String).Set(n)
    return prim


def _converted(tmp: Path) -> Path:
    """A converted-like stage: a wall (instanced mesh), a space holding furniture, a marker."""
    path = tmp / "converted.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/b").GetPrim()
    stage.SetDefaultPrim(root)
    proto = UsdGeom.Mesh.Define(stage, "/proto/Mesh")
    proto.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    proto.CreateFaceVertexCountsAttr([3])
    proto.CreateFaceVertexIndicesAttr([0, 1, 2])
    wall = _element(stage, "/b/wall", "IFCWALL", "W1", "wall", "WT")
    wall.GetReferences().AddInternalReference("/proto")
    wall.SetInstanceable(True)
    space = _element(stage, "/b/space", "IFCSPACE", "S1", "room", "ST")
    UsdGeom.Mesh.Define(stage, "/b/space/Mesh")  # air volume geometry
    sofa = _element(stage, "/b/space/sofa", "IFCFURNITURE", "F1", "sofa", "FT")
    UsdGeom.Mesh.Define(stage, "/b/space/sofa/Mesh")
    marker = _element(stage, "/b/marker", "IFCBUILDINGELEMENTPROXY", "M1", "origin", "MT")
    UsdGeom.Mesh.Define(stage, "/b/marker/Mesh")
    assert space and sofa and marker
    stage.GetRootLayer().Save()
    return path


def test_identity_prefers_the_occurrence_over_its_type(tmp_path: Path) -> None:
    stage = Usd.Stage.Open(str(_converted(tmp_path)))
    assert pct.ifc_identity(stage.GetPrimAtPath("/b/wall")) == ("IFCWALL", "W1", "wall")
    assert pct.ifc_identity(stage.GetPrimAtPath("/b/space")) == ("IFCSPACE", "S1", "room")


def test_prepare_overlay(tmp_path: Path) -> None:
    conv = _converted(tmp_path)
    out = tmp_path / "twin"
    script = REPO / "isaac" / "scan_to_twin" / "cad" / "prepare_cad_twin.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--converted",
            str(conv),
            "--out",
            str(out),
            "--exclude-name",
            "origin",
        ],
        check=True,
        capture_output=True,
    )
    rec = json.loads((out / "prepare.json").read_text())
    stage = Usd.Stage.Open(str(out / "twin.usda"))
    # the instanced wall became a real prim with a triangle-mesh collider
    wall_mesh = stage.GetPrimAtPath("/b/wall/Mesh")
    assert wall_mesh.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(wall_mesh).GetApproximationAttr().Get() == "none"
    # furniture under a space keeps its collider; the space's own volume is hidden, not collided
    assert stage.GetPrimAtPath("/b/space/sofa/Mesh").HasAPI(UsdPhysics.CollisionAPI)
    air = stage.GetPrimAtPath("/b/space/Mesh")
    assert not air.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdGeom.Imageable(air).ComputeVisibility() == UsdGeom.Tokens.invisible
    # excluded marker is inactive; the converter's file is untouched
    assert not stage.GetPrimAtPath("/b/marker").IsActive()
    assert sorted(c["name"] for c in rec["colliders"]) == ["sofa", "wall"]
    assert not Usd.Stage.Open(str(conv)).GetPrimAtPath("/b/marker").HasAuthoredActive()


def _compare(tmp: Path, offset_m: float) -> dict:
    """Run compare_cad_twin.py on a one-box stage against a reference shifted by offset_m in x."""
    pytest.importorskip("trimesh")
    usd = tmp / "box.usda"
    stage = Usd.Stage.CreateNew(str(usd))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/b").GetPrim()
    stage.SetDefaultPrim(root)
    _element(stage, "/b/wall", "IFCWALL", "W1", "wall", "WT")
    cube = UsdGeom.Mesh.Define(stage, "/b/wall/Mesh")
    pts = [(x, y, z) for z in (0.0, 2.0) for y in (0.0, 0.2) for x in (0.0, 4.0)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    cube.CreatePointsAttr(pts)
    cube.CreateFaceVertexCountsAttr([4] * 6)
    cube.CreateFaceVertexIndicesAttr([i for q in quads for i in reversed(q)])  # outward normals
    stage.GetRootLayer().Save()
    ref = {
        "kernel": "test",
        "source": {},
        "elements": [
            {
                "global_id": "W1",
                "ifc_class": "IfcWall",
                "name": "wall",
                "bbox_min_m": [offset_m, 0.0, 0.0],
                "bbox_max_m": [4.0 + offset_m, 0.2, 2.0],
                "area_m2": 2 * (4 * 0.2 + 4 * 2 + 0.2 * 2),
                "volume_m3": 1.6,
            }
        ],
    }
    (tmp / "ref.json").write_text(json.dumps(ref))
    script = REPO / "isaac" / "scan_to_twin" / "cad" / "compare_cad_twin.py"
    out = tmp / "cmp.json"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--usd",
            str(usd),
            "--reference",
            str(tmp / "ref.json"),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return json.loads(out.read_text())


def test_compare_passes_an_exact_match(tmp_path: Path) -> None:
    rec = _compare(tmp_path, 0.0)
    row = rec["elements"][0]
    assert row["bbox_match"] and row["area_match"] and abs(row["volume_rel_diff"]) < 1e-9


def test_compare_flags_a_one_centimetre_shift(tmp_path: Path) -> None:
    rec = _compare(tmp_path, 0.01)
    assert rec["summary"]["bbox_match"] == 0
    assert rec["elements"][0]["bbox_max_corner_diff_m"] == pytest.approx(0.01)


def test_compare_flags_inside_out_winding(tmp_path: Path) -> None:
    """A mesh wound inside-out has negative signed volume; the comparison must not hide it."""
    usd = tmp_path / "box.usda"
    rec = _compare(tmp_path, 0.0)
    assert rec["elements"][0]["volume_rel_diff"] == pytest.approx(0.0)
    layer = Sdf.Layer.FindOrOpen(str(usd))
    stage = Usd.Stage.Open(layer)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/b/wall/Mesh"))
    idx = list(mesh.GetFaceVertexIndicesAttr().Get())
    mesh.GetFaceVertexIndicesAttr().Set(
        [i for k in range(0, len(idx), 4) for i in reversed(idx[k : k + 4])]
    )
    layer.Save()
    script = REPO / "isaac" / "scan_to_twin" / "cad" / "compare_cad_twin.py"
    out = tmp_path / "cmp2.json"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--usd",
            str(usd),
            "--reference",
            str(tmp_path / "ref.json"),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    assert json.loads(out.read_text())["elements"][0]["volume_rel_diff"] == pytest.approx(-2.0)
