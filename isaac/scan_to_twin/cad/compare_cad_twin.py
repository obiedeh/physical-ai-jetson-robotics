#!/usr/bin/env python3
"""Compare a converted CAD USD with the IfcOpenShell reference, element by element.

Matches USD prims to IFC elements by the GlobalId the converter keeps as prim metadata
(``omni:hoops:metadata:<IFCCLASS>:GlobalId``), then compares, in metres and world space:
bounding box corners, surface area and enclosed volume. It also checks the stage
(metersPerUnit, upAxis) and lists IFC elements with geometry that the USD lacks, and USD
prims with geometry that have no IFC counterpart.

Geometry under an element prim is gathered from every Mesh below it (instance proxies
included) down to the next prim that carries its own GlobalId.

Run with a Python that has usd-core, trimesh and numpy::

    /mnt/backup/scan_to_twin/venv_ifc/bin/python isaac/scan_to_twin/cad/compare_cad_twin.py \\
        --usd /mnt/backup/scan_to_twin/cad/converted/building_architecture.usd \\
        --reference /mnt/backup/scan_to_twin/cad/reference/reference.json \\
        --out reports/scan_to_twin/cad_compare_building_architecture.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom

BBOX_TOL_M = 0.005  # a corner more than 5 mm from the reference counts as a mismatch
REL_TOL = 0.01  # area and volume within 1 percent


def global_id(prim: Usd.Prim) -> str | None:
    """IFC GlobalId of the element occurrence a prim stands for (not of its IFC type object)."""
    for attr in prim.GetAttributes():
        parts = attr.GetName().split(":")
        if (
            len(parts) == 5
            and parts[:3] == ["omni", "hoops", "metadata"]
            and parts[4] == "GlobalId"
            and not parts[3].endswith("TYPE")
        ):
            value = attr.Get()
            return str(value) if value else None
    return None


def mesh_world(prim: Usd.Prim, xf_cache: UsdGeom.XformCache) -> tuple[np.ndarray, np.ndarray]:
    """World-space vertices and triangulated faces of one UsdGeom.Mesh (fan triangulation)."""
    mesh = UsdGeom.Mesh(prim)
    pts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    if len(pts) == 0 or len(counts) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    M = np.asarray(xf_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    V = pts @ M[:3, :3] + M[3, :3]  # Gf matrices are row-vector convention
    tris = []
    start = 0
    for c in counts:
        f = idx[start : start + c]
        for k in range(1, c - 1):
            tris.append((f[0], f[k], f[k + 1]))
        start += c
    return V, np.asarray(tris, dtype=np.int64)


def gather(prim: Usd.Prim, xf_cache: UsdGeom.XformCache) -> trimesh.Trimesh | None:
    """All mesh geometry below an element prim, down to child elements with their own GlobalId."""
    vs, fs, off = [], [], 0
    stack = [prim]
    while stack:
        p = stack.pop()
        if p != prim and global_id(p):
            continue
        if p.IsA(UsdGeom.Mesh):
            V, F = mesh_world(p, xf_cache)
            if len(F):
                vs.append(V)
                fs.append(F + off)
                off += len(V)
        stack.extend(p.GetFilteredChildren(Usd.TraverseInstanceProxies()))
    if not vs:
        return None
    return trimesh.Trimesh(np.vstack(vs), np.vstack(fs), process=True)


def rel(a: float | None, b: float | None) -> float | None:
    """Relative difference (a - b) / b, or None when either is missing."""
    if a is None or b is None or b == 0:
        return None
    return (a - b) / b


def main() -> None:
    """Write the element-by-element comparison record."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--usd", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ref = json.loads(args.reference.read_text())
    ref_by_id = {e["global_id"]: e for e in ref["elements"]}
    stage = Usd.Stage.Open(str(args.usd))
    xf_cache = UsdGeom.XformCache()

    usd_by_id: dict[str, Usd.Prim] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        gid = global_id(prim)
        if gid:
            usd_by_id.setdefault(gid, prim)

    rows = []
    for gid, e in ref_by_id.items():
        prim = usd_by_id.get(gid)
        mesh = gather(prim, xf_cache) if prim else None
        row = {
            "global_id": gid,
            "ifc_class": e["ifc_class"],
            "name": e["name"],
            "usd_prim": str(prim.GetPath()) if prim else None,
            "usd_has_geometry": mesh is not None,
        }
        if mesh is not None and e["ifc_class"] != "IfcSpace":
            dmin = np.asarray(mesh.bounds[0]) - np.asarray(e["bbox_min_m"])
            dmax = np.asarray(mesh.bounds[1]) - np.asarray(e["bbox_max_m"])
            vol = float(mesh.volume) if mesh.is_watertight else None
            row.update(
                {
                    "usd_bbox_min_m": [round(float(x), 5) for x in mesh.bounds[0]],
                    "usd_bbox_max_m": [round(float(x), 5) for x in mesh.bounds[1]],
                    "bbox_max_corner_diff_m": round(
                        float(max(np.abs(dmin).max(), np.abs(dmax).max())), 5
                    ),
                    "area_rel_diff": None
                    if rel(mesh.area, e["area_m2"]) is None
                    else round(rel(mesh.area, e["area_m2"]), 5),
                    "usd_volume_m3": None if vol is None else round(vol, 6),
                    "volume_rel_diff": None
                    if rel(vol, e["volume_m3"]) is None
                    else round(rel(vol, e["volume_m3"]), 5),
                    "usd_triangles": int(len(mesh.faces)),
                }
            )
            row["bbox_match"] = bool(row["bbox_max_corner_diff_m"] <= BBOX_TOL_M)
            row["area_match"] = bool(
                row["area_rel_diff"] is not None and abs(row["area_rel_diff"]) <= REL_TOL
            )
        rows.append(row)

    solids = [r for r in rows if r["ifc_class"] != "IfcSpace"]
    extra = [
        str(p.GetPath())
        for gid, p in usd_by_id.items()
        if gid not in ref_by_id and gather(p, xf_cache) is not None
    ]
    rec = {
        "schema": "cad-compare-v1",
        "usd": {
            "file": args.usd.name,
            "metersPerUnit": UsdGeom.GetStageMetersPerUnit(stage),
            "upAxis": str(UsdGeom.GetStageUpAxis(stage)),
        },
        "reference_kernel": ref["kernel"],
        "source": ref["source"],
        "tolerances": {"bbox_corner_m": BBOX_TOL_M, "area_and_volume_relative": REL_TOL},
        "summary": {
            "reference_solid_elements": len(solids),
            "found_in_usd_by_global_id": sum(1 for r in solids if r["usd_prim"]),
            "with_geometry_in_usd": sum(1 for r in solids if r["usd_has_geometry"]),
            "bbox_match": sum(1 for r in solids if r.get("bbox_match")),
            "area_match": sum(1 for r in solids if r.get("area_match")),
            "usd_elements_with_geometry_not_in_reference": extra,
        },
        "elements": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec["summary"], indent=1))
    for r in solids:
        print(
            f"{r['ifc_class']:24s} {str(r['name'])[:34]:34s} geom={r['usd_has_geometry']!s:5s} "
            f"bbox_diff={r.get('bbox_max_corner_diff_m')} area={r.get('area_rel_diff')} "
            f"vol={r.get('volume_rel_diff')}"
        )


if __name__ == "__main__":
    main()
