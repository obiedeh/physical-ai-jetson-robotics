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
