#!/usr/bin/env python3
"""Make a converted CAD/BIM USD simulation-ready without editing the converter's output.

Writes a small root stage (``twin.usda``) whose strongest layer is a physics overlay and
whose weaker layer is the converted file, unchanged. The overlay:

* adds a PhysicsScene (gravity -Z, metres);
* applies a static triangle-mesh collider to every Mesh under a physical IFC element;
* makes the instanceable element prims ordinary prims, since nothing can be authored inside
  an instance prototype;
* hides, without collision, the geometry of IfcSpace and IfcSpatialZone volumes (air). They are
  not deactivated: in the converted hierarchy furniture is a child of its space;
* deactivates elements named with ``--exclude-name`` (survey markers in the sample model);
* records which IFC class and GlobalId every collider came from.

Keeping the converter's file untouched means a re-conversion drops straight in, and every
simulation property is visible in one reviewable layer.

Run with any Python that has usd-core::

    uv run --no-project --with usd-core python isaac/scan_to_twin/cad/prepare_cad_twin.py \\
        --converted /mnt/backup/scan_to_twin/cad/converted/building_architecture.usd \\
        --out /mnt/backup/scan_to_twin/cad/twin --exclude-name origin --exclude-name geo-reference
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

NON_PHYSICAL_CLASSES = ("IFCSPACE", "IFCSPATIALZONE")


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ifc_identity(prim: Usd.Prim) -> tuple[str, str, str] | None:
    """(IFC class, GlobalId, Name) of the element occurrence a prim stands for, if any.

    The converter writes metadata for the occurrence (for example IFCWALL) and for its type
    object (IFCWALLTYPE), each with a GlobalId and a Name; the occurrence is the element.
    """
    found: dict[str, dict[str, str]] = {}
    for attr in prim.GetAttributes():
        parts = attr.GetName().split(":")
        if (
            len(parts) == 5
            and parts[:3] == ["omni", "hoops", "metadata"]
            and parts[4] in ("GlobalId", "Name")
        ):
            found.setdefault(parts[3], {})[parts[4]] = str(attr.Get())
    occurrences = [c for c in found if not c.endswith("TYPE") and "GlobalId" in found[c]]
    if not occurrences:
        return None
    cls = occurrences[0]
    return cls, found[cls]["GlobalId"], found[cls].get("Name", "")


def main() -> None:
    """Write twin.usda and physics_overlay.usda, and a record of what was applied."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--converted", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--exclude-name", action="append", default=[], help="IFC element Name to deactivate"
    )
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for stale in ("twin.usda", "physics_overlay.usda"):
        (args.out / stale).unlink(missing_ok=True)
    src = Usd.Stage.Open(str(args.converted))
    root_path = src.GetDefaultPrim().GetPath()

    overlay_path = args.out / "physics_overlay.usda"
    overlay = Sdf.Layer.CreateNew(str(overlay_path))
    twin_path = args.out / "twin.usda"
    twin_layer = Sdf.Layer.CreateNew(str(twin_path))
    twin_layer.subLayerPaths.append(os.path.relpath(overlay_path, args.out))
    twin_layer.subLayerPaths.append(os.path.relpath(args.converted, args.out))
    # stage metadata lives on the root layer, copied from the converter's output
    twin_layer.defaultPrim = root_path.name
    twin_layer.pseudoRoot.SetInfo("metersPerUnit", UsdGeom.GetStageMetersPerUnit(src))
    twin_layer.pseudoRoot.SetInfo("upAxis", UsdGeom.GetStageUpAxis(src))
    twin_layer.Save()

    stage = Usd.Stage.Open(twin_layer)
    stage.SetEditTarget(Usd.EditTarget(overlay))
    scene = UsdPhysics.Scene.Define(stage, root_path.AppendChild("PhysicsScene"))
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    # Element meshes sit in instance prototypes, where nothing can be authored; make the
    # instanceable element prims ordinary prims in the overlay first.
    instanced = [p for p in stage.Traverse() if p.IsInstance()]
    for p in instanced:
        p.SetInstanceable(False)

    deactivated, colliders, hidden = [], [], []

    def walk(prim: Usd.Prim, owner: tuple[str, str, str] | None) -> None:
        """Assign each mesh to the nearest IFC element above it and author physics accordingly."""
        ident = ifc_identity(prim)
        if ident:
            cls, gid, name = ident
            if name in args.exclude_name:  # survey markers: not part of the building
                prim.SetActive(False)
                deactivated.append(
                    {"path": str(prim.GetPath()), "ifc_class": cls, "global_id": gid, "name": name}
                )
                return
            owner = ident
        if prim.IsA(UsdGeom.Mesh) and owner is not None:
            entry = {
                "path": str(prim.GetPath()),
                "ifc_class": owner[0],
                "global_id": owner[1],
                "name": owner[2],
            }
            if owner[0] in NON_PHYSICAL_CLASSES:  # air volumes: no collision, not rendered
                UsdGeom.Imageable(prim).MakeInvisible()
                hidden.append(entry)
            else:
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
                colliders.append(entry)
        for child in prim.GetChildren():
            walk(child, owner)

    walk(stage.GetPrimAtPath(root_path), None)
    overlay.Save()

    rec = {
        "schema": "cad-twin-prepare-v1",
        "converted": {"file": args.converted.name, "sha256": sha256(args.converted)},
        "metersPerUnit": UsdGeom.GetStageMetersPerUnit(stage),
        "upAxis": str(UsdGeom.GetStageUpAxis(stage)),
        "colliders": colliders,
        "deactivated": deactivated,
        "hidden_non_physical": hidden,
        "de_instanced_prims": len(instanced),
        "outputs": {"twin.usda": sha256(twin_path), "physics_overlay.usda": sha256(overlay_path)},
    }
    (args.out / "prepare.json").write_text(json.dumps(rec, indent=2))
    print(
        json.dumps(
            {
                "colliders": len(colliders),
                "hidden": [(d["ifc_class"], d["name"]) for d in hidden],
                "deactivated": [(d["ifc_class"], d["name"]) for d in deactivated],
                "de_instanced": len(instanced),
            }
        )
    )
    for c in colliders:
        print("  collider", c["ifc_class"], c["name"])


if __name__ == "__main__":
    main()
