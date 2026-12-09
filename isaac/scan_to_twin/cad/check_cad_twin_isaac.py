#!/usr/bin/env python3
"""Validate a CAD/BIM twin inside Isaac Sim against the source IFC geometry.

One headless Isaac Sim process on the ``twin.usda`` written by ``prepare_cad_twin.py``:

1. Stage checks: metres, Z up, the expected number of active colliders, stage open time.
2. Simulated LiDAR against the source: in each IfcSpace, a planar 360 degree scan
   (``--beams`` rays, ``--lidar-height`` above the space floor) is cast with PhysX scene
   queries on the twin's colliders, and the same rays are cast with trimesh on the
   IfcOpenShell reference mesh of the same physical elements. Two geometry kernels and the
   physics engine must agree beam by beam: same hit or miss, same range.
3. Physics drop: 5 cm cubes released over the floor slab inside each space (clear of
   furniture) must come to rest on the slab, centre at floor height plus half their size.

Run with Isaac Sim 6.2's Python::

    OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.2/venv/bin/python \\
        isaac/scan_to_twin/cad/check_cad_twin_isaac.py \\
        --twin /mnt/backup/scan_to_twin/cad/twin \\
        --reference /mnt/backup/scan_to_twin/cad/reference \\
        --out reports/scan_to_twin/cad_check_building_architecture.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CUBE = 0.05
MAX_RANGE = 30.0


def _gpu() -> str:
    """GPU name and driver from nvidia-smi."""
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unknown ({exc})"


def reference_ranges(
    ref_dir: Path, physical_ids: set[str], origins: np.ndarray, dirs: np.ndarray
) -> np.ndarray:
    """Ranges from the IfcOpenShell reference mesh (physical elements only); NaN where no hit."""
    import trimesh

    ref = json.loads((ref_dir / "reference.json").read_text())
    mesh = np.load(ref_dir / "reference_mesh.npz")
    keep_idx = {e["index"] for e in ref["elements"] if e["global_id"] in physical_ids}
    sel = np.isin(mesh["owner"], list(keep_idx))
    tm = trimesh.Trimesh(mesh["vertices"], mesh["faces"][sel], process=False)
    locs, ray_idx, _ = tm.ray.intersects_location(origins, dirs, multiple_hits=True)
    out = np.full(len(origins), np.nan)
    for loc, r in zip(locs, ray_idx, strict=True):
        d = float(np.linalg.norm(loc - origins[r]))
        if d <= MAX_RANGE and (np.isnan(out[r]) or d < out[r]):
            out[r] = d
    return out


def main() -> None:
    """Run the checks and write the JSON record."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--twin", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--beams", type=int, default=720)
    ap.add_argument("--lidar-height", type=float, default=1.0)
    ap.add_argument("--cubes-per-space", type=int, default=4)
    ap.add_argument(
        "--expected-prepare",
        type=Path,
        default=None,
        help=(
            "prepare.json whose colliders define the reference elements (negative control: "
            "point it at the full twin while --twin lacks a collider); default: the twin's own"
        ),
    )
    args = ap.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    import omni.timeline
    import omni.usd
    from omni.physx import get_physx_scene_query_interface
    from pxr import Gf, UsdGeom, UsdPhysics

    prep = json.loads((args.twin / "prepare.json").read_text())
    ref = json.loads((args.reference / "reference.json").read_text())
    rec: dict = {
        "schema": "cad-twin-isaac-check-v1",
        "board": "rtx-5090-workstation",
        "gpu": _gpu(),
        "isaac_sim": app.app.get_build_version(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "twin_sha256": prep["outputs"],
        "source": ref["source"],
    }

    ctx = omni.usd.get_context()
    t0 = time.perf_counter()
    ctx.open_stage(str(args.twin / "twin.usda"))
    while ctx.get_stage_loading_status()[2] > 0:
        app.update()
    app.update()
    rec["stage_open_s"] = round(time.perf_counter() - t0, 3)
    stage = ctx.get_stage()
    active_colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    rec["stage_checks"] = {
        "metersPerUnit_is_1": UsdGeom.GetStageMetersPerUnit(stage) == 1.0,
        "upAxis_is_Z": UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z,
        "active_colliders": len(active_colliders),
        "expected_colliders": len(prep["colliders"]),
        "colliders_match": len(active_colliders) == len(prep["colliders"]),
    }

    # cubes go in before play so PhysX sees them from the first step
    kitchen = [e for e in ref["elements"] if e["ifc_class"] == "IfcFurniture"]
    spaces = [e for e in ref["elements"] if e["ifc_class"] == "IfcSpace"]
    cubes = []
    for s in spaces:
        lo, hi = np.asarray(s["bbox_min_m"]), np.asarray(s["bbox_max_m"])
        xs = np.linspace(lo[0] + 0.5, hi[0] - 0.5, 2)
        ys = np.linspace(lo[1] + 0.5, hi[1] - 0.5, max(2, args.cubes_per_space // 2))
        for x in xs:
            for y in ys:
                if any(
                    f["bbox_min_m"][0] - 0.1 < x < f["bbox_max_m"][0] + 0.1
                    and f["bbox_min_m"][1] - 0.1 < y < f["bbox_max_m"][1] + 0.1
                    for f in kitchen
                ):
                    continue
                path = f"/Drops/Cube_{len(cubes):02d}"
                c = UsdGeom.Cube.Define(stage, path)
                c.CreateSizeAttr(CUBE)
                c.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), s["floor_z_m"] + 0.3))
                UsdPhysics.RigidBodyAPI.Apply(c.GetPrim())
                UsdPhysics.CollisionAPI.Apply(c.GetPrim())
                UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(0.1)
                cubes.append((s["name"], path, float(x), float(y), s["floor_z_m"]))

    tl = omni.timeline.get_timeline_interface()
    tl.play()
    for _ in range(5):
        app.update()

    # 2. simulated LiDAR, PhysX against the IfcOpenShell reference
    expected = json.loads(args.expected_prepare.read_text()) if args.expected_prepare else prep
    physical_ids = {c["global_id"] for c in expected["colliders"]}
    rec["reference_elements_from"] = (
        str(args.expected_prepare.name) if args.expected_prepare else "twin prepare.json"
    )
    sq = get_physx_scene_query_interface()
    ang = np.linspace(0, 2 * np.pi, args.beams, endpoint=False)
    dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], 1)
    lidar = []
    for s in spaces:
        o = np.array([s["centroid_m"][0], s["centroid_m"][1], s["floor_z_m"] + args.lidar_height])
        origins = np.tile(o, (len(dirs), 1))
        sim = np.full(len(dirs), np.nan)
        hit_body: list[str | None] = []
        for i, d in enumerate(dirs):
            h = sq.raycast_closest(tuple(map(float, o)), tuple(map(float, d)), MAX_RANGE, True)
            if h["hit"]:
                sim[i] = h["distance"]
                hit_body.append(h.get("collision"))
            else:
                hit_body.append(None)
        refr = reference_ranges(args.reference, physical_ids, origins, dirs)
        both = ~np.isnan(sim) & ~np.isnan(refr)
        err = np.abs(sim[both] - refr[both])
        lidar.append(
            {
                "space": s["name"],
                "origin_m": [round(float(x), 4) for x in o],
                "beams": len(dirs),
                "hits_sim": int((~np.isnan(sim)).sum()),
                "hits_reference": int((~np.isnan(refr)).sum()),
                "hit_miss_agreement": round(float((np.isnan(sim) == np.isnan(refr)).mean()), 4),
                "range_abs_err_mm_median": round(float(np.median(err)) * 1000, 3)
                if len(err)
                else None,
                "range_abs_err_mm_max": round(float(err.max()) * 1000, 3) if len(err) else None,
                "beams_over_5mm": int((err > 0.005).sum()),
                "range_min_max_m": [
                    round(float(np.nanmin(refr)), 3),
                    round(float(np.nanmax(refr)), 3),
                ]
                if both.any()
                else None,
                "colliders_hit": sorted({b for b in hit_body if b}),
            }
        )
    rec["lidar_vs_source"] = lidar

    # 3. physics drop
    for _ in range(240):
        app.update()
    tl.pause()
    drops = []
    for space, path, x, y, fz in cubes:
        p = (
            UsdGeom.Xformable(stage.GetPrimAtPath(path))
            .ComputeLocalToWorldTransform(0)
            .ExtractTranslation()
        )
        drops.append(
            {
                "space": space,
                "drop_xy": [round(x, 3), round(y, 3)],
                "rest_minus_expected_mm": round((p[2] - (fz + CUBE / 2)) * 1000, 2),
                "xy_drift_mm": round(float(np.hypot(p[0] - x, p[1] - y)) * 1000, 1),
                "fell_through": bool(p[2] < fz - 0.05),
            }
        )
    tl.stop()
    rec["physics_drop"] = {
        "cube_size_m": CUBE,
        "drop_height_m": 0.3,
        "cubes": drops,
        "max_abs_rest_err_mm": max(abs(d["rest_minus_expected_mm"]) for d in drops)
        if drops
        else None,
        "any_fell_through": any(d["fell_through"] for d in drops),
    }
    rec["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2))
    print(
        json.dumps(
            {
                k: rec[k]
                for k in ("stage_open_s", "stage_checks", "lidar_vs_source", "physics_drop")
            },
            indent=1,
        )
    )
    app.close()


if __name__ == "__main__":
    main()
