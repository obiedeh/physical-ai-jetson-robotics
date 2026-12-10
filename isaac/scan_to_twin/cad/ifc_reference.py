#!/usr/bin/env python3
"""Independent reference geometry for an IFC model, from IfcOpenShell (not the Omniverse converter).

The CAD-to-twin path converts an IFC file to USD with the HOOPS converter in Isaac Sim.
To check that conversion, this script reads the same IFC file with a different geometry
kernel (IfcOpenShell) and writes, in metres and world coordinates:

* ``reference.json``: per element (GlobalId, IFC class, name) the axis-aligned bounding box,
  surface area, volume (when the mesh is closed) and triangle count; per IfcSpace its centroid
  and floor height; the model's length unit as declared in the file.
* ``reference_mesh.npz``: all element triangles in one array with an element index per
  triangle, so other scripts can ray cast against the reference without IfcOpenShell.

Run with a Python that has ifcopenshell, trimesh and numpy::

    /mnt/backup/scan_to_twin/venv_ifc/bin/python isaac/scan_to_twin/cad/ifc_reference.py \\
        --ifc /mnt/backup/scan_to_twin/cad/src/Building-Architecture.ifc \\
        --out /mnt/backup/scan_to_twin/cad/reference
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.unit
import numpy as np
import trimesh


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Tessellate every product with geometry and write the reference record."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ifc", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    model = ifcopenshell.open(str(args.ifc))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)  # vertices come back in metres, world placement applied
    unit_scale = ifcopenshell.util.unit.calculate_unit_scale(model)

    elements = []
    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    tri_owner: list[np.ndarray] = []
    offset = 0
    skipped: list[dict] = []
    for prod in model.by_type("IfcProduct"):
        if prod.is_a("IfcOpeningElement"):
            continue
        if not prod.Representation:
            if not prod.is_a("IfcSpatialStructureElement"):
                skipped.append(
                    {
                        "global_id": prod.GlobalId,
                        "ifc_class": prod.is_a(),
                        "name": prod.Name,
                        "reason": "no representation in the source file",
                    }
                )
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, prod)
        except RuntimeError as exc:
            skipped.append(
                {
                    "global_id": prod.GlobalId,
                    "ifc_class": prod.is_a(),
                    "name": prod.Name,
                    "reason": f"tessellation failed: {exc}",
                }
            )
            continue
        V = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
        F = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
        if len(F) == 0:
            continue
        mesh = trimesh.Trimesh(V, F, process=True)
        idx = len(elements)
        rec = {
            "index": idx,
            "global_id": prod.GlobalId,
            "ifc_class": prod.is_a(),
            "name": prod.Name,
            "bbox_min_m": [round(float(x), 5) for x in mesh.bounds[0]],
            "bbox_max_m": [round(float(x), 5) for x in mesh.bounds[1]],
            "area_m2": round(float(mesh.area), 5),
            "volume_m3": round(float(mesh.volume), 6) if mesh.is_watertight else None,
            "watertight": bool(mesh.is_watertight),
            "triangles": int(len(mesh.faces)),
        }
        if prod.is_a("IfcSpace"):
            rec["centroid_m"] = [round(float(x), 5) for x in mesh.bounds.mean(0)]
            rec["floor_z_m"] = round(float(mesh.bounds[0][2]), 5)
            rec["ceiling_z_m"] = round(float(mesh.bounds[1][2]), 5)
        elements.append(rec)
        if not prod.is_a(
            "IfcSpace"
        ):  # spaces are volumes of air: not surfaces a sensor or body meets
            all_v.append(mesh.vertices)
            all_f.append(mesh.faces + offset)
            tri_owner.append(np.full(len(mesh.faces), idx))
            offset += len(mesh.vertices)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "reference_mesh.npz",
        vertices=np.vstack(all_v),
        faces=np.vstack(all_f),
        owner=np.concatenate(tri_owner),
    )
    record = {
        "schema": "ifc-reference-v1",
        "source": {
            "file": args.ifc.name,
            "sha256": sha256(args.ifc),
            "schema": model.schema,
            "licence": "CC BY 4.0, buildingSMART International (Sample-Test-Files)",
        },
        "kernel": f"ifcopenshell {ifcopenshell.version}",
        "length_unit_to_metre": unit_scale,
        "elements": elements,
        "skipped_products": skipped,
        "solid_elements": sum(1 for e in elements if e["ifc_class"] != "IfcSpace"),
        "bbox_all_solids_m": {
            "min": [round(float(x), 5) for x in np.vstack(all_v).min(0)],
            "max": [round(float(x), 5) for x in np.vstack(all_v).max(0)],
        },
    }
    (args.out / "reference.json").write_text(json.dumps(record, indent=2))
    print(
        json.dumps(
            {k: record[k] for k in ("length_unit_to_metre", "solid_elements", "bbox_all_solids_m")}
        )
    )
    for e in elements:
        print(e["ifc_class"], e["name"], e["bbox_min_m"], e["bbox_max_m"], e["volume_m3"])


if __name__ == "__main__":
    main()
