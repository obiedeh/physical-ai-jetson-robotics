#!/usr/bin/env python3
"""Validate a scan twin inside Isaac Sim: stage checks, depth closure, physics drop.

One headless Isaac Sim process on the twin written by ``build_scan_twin.py``:

1. Stage checks: metres, Z up, a collider on the scanned surface, the capture
   camera present; stage open time.
2. Depth closure: renders ``distance_to_image_plane`` from the twin's capture
   camera (same intrinsics and pose as the real camera) and compares it pixel
   by pixel with the real median depth the twin was built from. This tests the
   chain (intrinsics, units, axes, pose, mesh) end to end. It is not an accuracy
   claim about the real world: the twin was made from the same depth, so a large
   error means a broken pipeline, and a small one means only that the chain
   closes. The report says so.
3. Physics drop (z sampled every 10 steps is kept): 5 cm cubes released above flat
   patches of the scanned floor and
   desk top. Each must come to rest on the scanned surface (centre at surface
   height plus half its size) and none may fall through the triangle-mesh
   collider.

Run with Isaac Sim 6.2's Python::

    OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.2/venv/bin/python \\
        isaac/scan_to_twin/check_scan_twin_isaac.py \\
        --twin /mnt/backup/scan_to_twin/twins/2026-12-08_static_a \\
        --out reports/scan_to_twin/scan_check_2026-12-08_static_a.json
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


def residual_shift(sim: np.ndarray, real: np.ndarray, mask: np.ndarray, sim_ok: np.ndarray) -> dict:
    """Search sub-pixel shifts of the render against the real depth; a camera model error shows as
    a best shift away from (0, 0). Returns the best shift and the mean absolute error at (0, 0)
    and at the best shift, over pixels valid in both images after shifting."""
    from scipy.ndimage import shift as nd_shift

    s0 = np.where(sim_ok, sim, 0.0)
    r0 = np.nan_to_num(real)
    steps = np.arange(-3.0, 3.01, 0.5)
    grid = []
    for dy in steps:
        for dx in steps:
            s = nd_shift(s0, (dy, dx), order=1, mode="constant")
            g = nd_shift(sim_ok.astype(float), (dy, dx), order=1, mode="constant") > 0.999
            ok = mask & g
            grid.append((float(np.abs(s - r0)[ok].mean()), float(dx), float(dy)))
    best = min(grid)
    at0 = next(e for e, dx, dy in grid if dx == 0 and dy == 0)
    return {
        "search_px": [-3.0, 3.0, 0.5],
        "best_dx_px": best[1],
        "best_dy_px": best[2],
        "mean_abs_err_mm_at_best": round(best[0] * 1000, 3),
        "mean_abs_err_mm_at_zero_same_mask": round(at0 * 1000, 3),
        "note": "shift in image pixels applied to the render; x right, y down",
    }


def flat_patches(
    V: np.ndarray,
    Vc: np.ndarray,
    Fc: np.ndarray,
    z_lo: float,
    z_hi: float,
    n: int,
    radius: float,
    flat_tol: float,
    rng: np.random.Generator,
    half_extent: float = 0.045,
) -> list[tuple[float, float, float]]:
    """Pick n drop points in a height band on flat, fully covered surface: (x, y, surface_z).

    Flatness uses the dense render-mesh vertices ``V``; coverage uses the collider (``Vc``, ``Fc``).

    A point qualifies when the vertices within ``radius`` span at most ``flat_tol`` in height and a
    19 x 19 grid of downward rays over a square of +/- ``half_extent`` (wider than the cube) hits
    the mesh everywhere. The coverage test matters: run 3 (2026-12-08) showed cubes whose
    footprint was under about 55 percent covered tipping into holes in the scan (masked or
    occluded areas).
    """
    import trimesh
    from scipy.spatial import cKDTree

    tm = trimesh.Trimesh(Vc, Fc, process=False)  # coverage is tested on the collider
    band = V[(V[:, 2] >= z_lo) & (V[:, 2] < z_hi)]
    tree = cKDTree(V[:, :2])
    g = np.linspace(-half_extent, half_extent, 19)
    gx, gy = np.meshgrid(g, g)
    picks: list[tuple[float, float, float]] = []
    for i in rng.permutation(len(band)):
        x, y, _ = band[i]
        if any((x - px) ** 2 + (y - py) ** 2 < (3 * radius) ** 2 for px, py, _ in picks):
            continue
        nb = V[tree.query_ball_point([x, y], radius)]
        if len(nb) < 30 or nb[:, 2].max() - nb[:, 2].min() > flat_tol:
            continue
        zs = float(np.median(nb[:, 2]))
        origins = np.stack([x + gx.ravel(), y + gy.ravel(), np.full(gx.size, zs + 0.3)], 1)
        hits = tm.ray.intersects_first(origins, np.tile([0.0, 0.0, -1.0], (len(origins), 1)))
        if (hits < 0).any():
            continue
        picks.append((float(x), float(y), zs))
        if len(picks) == n:
            break
    return picks


def main() -> None:
    """Run the three checks and write the JSON record."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--twin", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--render-dir", type=Path, default=None, help="where to save depth and RGB renders"
    )
    ap.add_argument("--cubes-per-surface", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--drop-height", type=float, default=0.25, help="release height above the surface, m"
    )
    ap.add_argument(
        "--ccd", action="store_true", help="continuous collision detection on scene and cubes"
    )
    ap.add_argument(
        "--floor-flat-tol", type=float, default=0.01, help="max height spread of a floor patch, m"
    )
    args = ap.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 480})
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics

    build = json.loads((args.twin / "twin_build.json").read_text())
    W, H = build["intrinsics"]["width"], build["intrinsics"]["height"]
    rec: dict = {
        "schema": "scan-to-twin-isaac-check-v1",
        "board": "rtx-5090-workstation",
        "gpu": _gpu(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "isaac_sim": app.app.get_build_version() if hasattr(app, "app") else "6.2",
        "twin_usda_sha256": build["outputs"]["scan_twin.usda"],
    }

    # 1. stage checks
    ctx = omni.usd.get_context()
    t0 = time.perf_counter()
    ctx.open_stage(str(args.twin / "scan_twin.usda"))
    while ctx.get_stage_loading_status()[2] > 0:
        app.update()
    app.update()
    rec["stage_open_s"] = round(time.perf_counter() - t0, 3)
    stage = ctx.get_stage()
    surf = stage.GetPrimAtPath("/World/ScanTwin/Surface")
    cam = stage.GetPrimAtPath("/World/Cameras/Capture")
    col_path = (
        "/World/ScanTwin/Collider"
        if stage.GetPrimAtPath("/World/ScanTwin/Collider").IsValid()
        else "/World/ScanTwin/Surface"
    )
    col = stage.GetPrimAtPath(col_path)
    rec["stage_checks"] = {
        "metersPerUnit_is_1": UsdGeom.GetStageMetersPerUnit(stage) == 1.0,
        "upAxis_is_Z": UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z,
        "collider_prim": col_path,
        "collider_present": col.IsValid() and col.HasAPI(UsdPhysics.CollisionAPI),
        "collider_is_triangle_mesh": col.IsValid()
        and UsdPhysics.MeshCollisionAPI(col).GetApproximationAttr().Get() == "none",
        "collider_triangles": len(UsdGeom.Mesh(col).GetFaceVertexCountsAttr().Get())
        if col.IsValid()
        else 0,
        "capture_camera_present": cam.IsValid() and cam.IsA(UsdGeom.Camera),
    }
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(1000.0)

    # 2. depth closure
    rp = rep.create.render_product("/World/Cameras/Capture", (W, H))
    dann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    cann = rep.AnnotatorRegistry.get_annotator("rgb")
    dann.attach([rp])
    cann.attach([rp])
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=4)
    sim = np.asarray(dann.get_data(), dtype=np.float64).reshape(H, W)
    rgb = np.asarray(cann.get_data())
    real = np.load(args.twin / "real_depth_m.npy").astype(np.float64)
    mask = np.load(args.twin / "valid_mask.npy")
    sim_ok = np.isfinite(sim) & (sim > 0) & (sim < 100)
    both = mask & sim_ok
    err = sim[both] - real[both]
    ae = np.abs(err)
    rec["depth_closure"] = {
        "what_it_tests": (
            "pipeline closure (intrinsics, units, axes, pose, mesh); not real-world accuracy"
        ),
        "real_valid_pixels": int(mask.sum()),
        "sim_covers_real_fraction": round(float(both.sum() / mask.sum()), 4),
        "sim_hits_outside_real_mask": int((sim_ok & ~mask).sum()),
        "median_abs_err_mm": round(float(np.median(ae) * 1000), 2),
        "mean_err_mm": round(float(err.mean() * 1000), 2),
        "p95_abs_err_mm": round(float(np.percentile(ae, 95) * 1000), 2),
        "p99_abs_err_mm": round(float(np.percentile(ae, 99) * 1000), 2),
        "within_5mm_fraction": round(float((ae < 0.005).mean()), 4),
        "mean_abs_err_mm": round(float(ae.mean() * 1000), 3),
        "residual_shift": residual_shift(sim, real, mask, sim_ok),
        "sensor_noise_std_mm_p50": build["depth_filter"]["per_pixel_std_mm_p50_kept"],
    }
    if args.render_dir:
        from PIL import Image

        args.render_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb[..., :3].astype(np.uint8)).save(args.render_dir / "sim_rgb.png")
        np.save(args.render_dir / "sim_depth_m.npy", sim.astype(np.float32))
        em = np.zeros((H, W), dtype=np.float32)
        em[both] = np.clip(np.abs(sim[both] - real[both]) / 0.02, 0, 1)
        Image.fromarray((em * 255).astype(np.uint8)).save(args.render_dir / "abs_err_0_to_20mm.png")

    # 3. physics drop
    V = np.array(UsdGeom.Mesh(surf).GetPointsAttr().Get(), dtype=np.float64)
    cm = UsdGeom.Mesh(col)
    Vc = np.array(cm.GetPointsAttr().Get(), dtype=np.float64)
    Fc = np.array(cm.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
    desk_h = build["camera_height_above_floor_m"] - min(
        p["camera_height_m"]
        for i, p in enumerate(build["gravity_from_scene"]["planes"])
        if i in build["gravity_from_scene"]["up_group"]
    )
    rng = np.random.default_rng(args.seed)
    targets = [
        ("floor", p)
        for p in flat_patches(
            V, Vc, Fc, -0.02, 0.02, args.cubes_per_surface, 0.04, args.floor_flat_tol, rng
        )
    ]
    targets += [
        ("desk_top", p)
        for p in flat_patches(
            V, Vc, Fc, desk_h - 0.03, desk_h + 0.03, args.cubes_per_surface, 0.04, 0.01, rng
        )
    ]
    if args.ccd:
        PhysxSchema.PhysxSceneAPI.Apply(
            stage.GetPrimAtPath("/World/PhysicsScene")
        ).CreateEnableCCDAttr(True)
    cubes = []
    for i, (kind, (x, y, zs)) in enumerate(targets):
        path = f"/World/Drops/Cube_{i:02d}"
        c = UsdGeom.Cube.Define(stage, path)
        c.CreateSizeAttr(CUBE)
        c.AddTranslateOp().Set(Gf.Vec3d(x, y, zs + args.drop_height))
        UsdPhysics.RigidBodyAPI.Apply(c.GetPrim())
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(0.1)
        if args.ccd:
            PhysxSchema.PhysxRigidBodyAPI.Apply(c.GetPrim()).CreateEnableCCDAttr(True)
        cubes.append((kind, path, x, y, zs))
    tl = omni.timeline.get_timeline_interface()
    tl.play()
    traj: dict[str, list[float]] = {path: [] for _, path, *_ in cubes}
    for step in range(240):  # about 4 s at the default 60 Hz
        app.update()
        if step % 10 == 9:
            for _, path, *_ in cubes:
                q = (
                    UsdGeom.Xformable(stage.GetPrimAtPath(path))
                    .ComputeLocalToWorldTransform(0)
                    .ExtractTranslation()
                )
                traj[path].append(round(float(q[2]), 4))
    tl.pause()
    drops = []
    for kind, path, x, y, zs in cubes:
        p = (
            UsdGeom.Xformable(stage.GetPrimAtPath(path))
            .ComputeLocalToWorldTransform(0)
            .ExtractTranslation()
        )
        expected = zs + CUBE / 2
        drops.append(
            {
                "surface": kind,
                "drop_xy": [round(x, 4), round(y, 4)],
                "surface_z": round(zs, 4),
                "rest_z": round(p[2], 4),
                "rest_minus_expected_mm": round((p[2] - expected) * 1000, 2),
                "xy_drift_mm": round(float(np.hypot(p[0] - x, p[1] - y)) * 1000, 1),
                "fell_through": bool(p[2] < zs - 0.05),
                "z_every_10_steps": traj[path],
            }
        )
    tl.stop()
    errs = [abs(d["rest_minus_expected_mm"]) for d in drops]
    rec["physics_drop"] = {
        "cube_size_m": CUBE,
        "drop_height_m": args.drop_height,
        "ccd": args.ccd,
        "desk_top_height_from_scan_m": round(desk_h, 4),
        "cubes": drops,
        "max_abs_rest_err_mm": round(max(errs), 2) if errs else None,
        "any_fell_through": any(d["fell_through"] for d in drops),
    }
    rec["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2))
    print(
        json.dumps(
            {k: rec[k] for k in ("stage_open_s", "stage_checks", "depth_closure", "physics_drop")},
            indent=1,
        )
    )
    app.close()


if __name__ == "__main__":
    main()
