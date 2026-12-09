#!/usr/bin/env python3
"""Build an OpenUSD twin from one static RGB-D capture (scan-to-twin, scan path).

Input is a capture directory written by ``capture/capture_static_rgbd.py``
(``capture.npz`` and ``capture.json``). Output is a twin directory with:

* ``scan_twin.usda``: a gravity-aligned stage in metres (Z up, floor at z = 0)
  with the scanned surface as one triangle mesh (vertex colours from the
  colour camera, a static triangle-mesh collider) and a pinhole camera at the
  capture pose whose intrinsics match the real camera.
* ``real_depth_m.npy`` and ``valid_mask.npy``: the per-pixel median depth the
  twin was built from and the pixels that passed the stability filter, used by
  the in-simulation checks.
* ``twin_build.json``: every number the build decided (filter thresholds and
  counts, plane fits, the camera pose, mesh size, hashes of inputs and outputs).

Steps and why:

1. Median of N depth frames per pixel. A pixel is kept only when it is valid in
   most frames and its spread is small, which removes sensor dropouts and
   anything that moved during the capture (for example a person in view).
2. Back-projection with the colour camera's intrinsics (the driver aligns depth
   to colour). Lens distortion is ignored and recorded as such: the published
   coefficients are under 0.02.
3. Gravity from the scene, not from a calibration we do not have: sequential
   RANSAC finds the large planes; the group of mutually parallel planes with
   the most support gives the up direction, and the farthest plane of that
   group, seen from above, is the floor. The camera to IMU rotation is
   unmeasured, so the IMU is only used to confirm the base was level.
4. An organized-grid mesh: neighbouring kept pixels form triangles unless the
   depth jumps between them (an occlusion edge), so no surface is invented
   across gaps.

Run with any Python that has usd-core, numpy and scipy::

    uv run --no-project --with usd-core --with numpy --with scipy python \\
        isaac/scan_to_twin/build_scan_twin.py \\
        --capture /mnt/backup/scan_to_twin/captures/2026-12-08_static_a \\
        --out /mnt/backup/scan_to_twin/twins/2026-12-08_static_a
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

#: Millimetres of aperture per image pixel used to express intrinsics in USD camera units.
APERTURE_MM_PER_PX = 0.01


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def median_depth(
    depth_mm: np.ndarray,
    min_valid_frac: float,
    max_std_mm: float,
    max_std_rel: float,
    z_min: float,
    z_max: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-pixel median depth in metres and the mask of stable pixels, with filter counts."""
    z = depth_mm.astype(np.float64) / 1000.0
    z[z <= 0] = np.nan
    n = z.shape[0]
    valid_count = np.isfinite(z).sum(0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(z, 0)
        std = np.nanstd(z, 0)
    seen = valid_count >= min_valid_frac * n
    stable = std <= np.maximum(max_std_mm / 1000.0, max_std_rel * med)
    in_range = (med >= z_min) & (med <= z_max)
    mask = seen & stable & in_range
    stats = {
        "frames": int(n),
        "pixels": int(med.size),
        "seen_in_min_fraction": int(seen.sum()),
        "rejected_unstable": int((seen & ~stable).sum()),
        "rejected_out_of_range": int((seen & stable & ~in_range).sum()),
        "kept": int(mask.sum()),
        "kept_fraction": round(float(mask.mean()), 4),
        "per_pixel_std_mm_p50_kept": round(float(np.nanpercentile(std[mask], 50) * 1000), 2),
        "per_pixel_std_mm_p95_kept": round(float(np.nanpercentile(std[mask], 95) * 1000), 2),
    }
    med = np.where(mask, med, np.nan)
    return med, mask, stats


def backproject(z: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Return an (H, W, 3) array of optical-frame points (x right, y down, z forward)."""
    h, w = z.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.dstack([x, y, z])


def ransac_plane(
    pts: np.ndarray, rng: np.random.Generator, iters: int, tol: float
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit a plane n.x + d = 0 by RANSAC, refine on the inliers; returns (n, d, inlier mask)."""
    best = None
    best_count = -1
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        d = -n @ s[0]
        count = int((np.abs(pts @ n + d) < tol).sum())
        if count > best_count:
            best_count, best = count, (n, d)
    n, d = best
    inl = np.abs(pts @ n + d) < tol
    c = pts[inl].mean(0)
    _, _, vt = np.linalg.svd(pts[inl] - c, full_matrices=False)
    n = vt[2]
    d = -n @ c
    inl = np.abs(pts @ n + d) < tol
    return n, float(d), inl


def find_floor(
    pts: np.ndarray,
    seed: int,
    n_planes: int,
    tol: float,
    parallel_deg: float,
    up_hint: str = "support",
) -> dict:
    """Sequential RANSAC; one parallel group gives 'up', its farthest plane is the floor.

    up_hint "support" (default) takes the group with the most inliers, preferring pairs.
    up_hint "image-up" takes the group whose normal points most along optical -y
    (image up); use it when the camera looks roughly level (pitch under 45 degrees),
    where a large wall and box faces parallel to it can outvote the floor.
    """
    rng = np.random.default_rng(seed)
    remaining = pts.copy()
    planes = []
    for _ in range(n_planes):
        if len(remaining) < 500:
            break
        n, d, inl = ransac_plane(remaining, rng, iters=400, tol=tol)
        if (
            d > 0
        ):  # orient every normal toward the camera (origin): n.0 + d > 0 means camera on + side
            pass
        else:
            n, d = -n, -d
        planes.append({"normal": n, "d": d, "support": int(inl.sum())})
        remaining = remaining[~inl]
    cos_tol = np.cos(np.radians(parallel_deg))
    groups: list[list[int]] = []
    for i, p in enumerate(planes):
        for g in groups:
            if abs(planes[g[0]]["normal"] @ p["normal"]) >= cos_tol:
                g.append(i)
                break
        else:
            groups.append([i])
    if up_hint == "image-up":
        groups.sort(key=lambda g: abs(planes[g[0]]["normal"][1]), reverse=True)
    elif up_hint == "support":
        groups.sort(key=lambda g: (len(g) > 1, sum(planes[i]["support"] for i in g)), reverse=True)
    else:
        raise ValueError(f"unknown up_hint {up_hint!r}")
    best = groups[0]
    floor_i = max(
        best, key=lambda i: planes[i]["d"]
    )  # distance from camera to the plane along its normal
    return {
        "planes": [
            {
                "normal": [round(float(x), 5) for x in p["normal"]],
                "camera_height_m": round(p["d"], 4),
                "support": p["support"],
            }
            for p in planes
        ],
        "up_group": best,
        "floor_index": floor_i,
        "up_from_parallel_pair": len(best) > 1,
        "up_hint": up_hint,
        "normal": planes[floor_i]["normal"],
        "d": planes[floor_i]["d"],
    }


def world_from_optical(n_up: np.ndarray, d: float) -> np.ndarray:
    """4x4 pose of the optical frame in a world frame: z up, floor z = 0, origin under the camera.

    World x is the camera's viewing direction projected onto the floor.
    """
    z_w = n_up / np.linalg.norm(n_up)
    fwd = np.array([0.0, 0.0, 1.0]) - z_w[2] * z_w  # optical z projected on the floor plane
    x_w = fwd / np.linalg.norm(fwd)
    y_w = np.cross(z_w, x_w)
    R_wo = np.vstack(
        [x_w, y_w, z_w]
    )  # rows: world axes in optical coordinates -> maps optical to world
    T = np.eye(4)
    T[:3, :3] = R_wo
    T[:3, 3] = [0.0, 0.0, d]  # camera height above the floor
    return T


def grid_mesh(
    P: np.ndarray, mask: np.ndarray, stride: int, max_jump_abs: float, max_jump_rel: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate an organized point grid; returns (vertices, faces, kept flat-grid indices)."""
    Ps = P[::stride, ::stride]
    ms = mask[::stride, ::stride]
    h, w = ms.shape
    idx = np.arange(h * w).reshape(h, w)
    z = Ps[..., 2]
    faces = []
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    za, zb, zc, zd = z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]
    ma, mb, mc, md = ms[:-1, :-1], ms[:-1, 1:], ms[1:, :-1], ms[1:, 1:]

    def ok(z1, z2, z3, m1, m2, m3):
        zmax = np.fmax(np.fmax(z1, z2), z3)
        zmin = np.fmin(np.fmin(z1, z2), z3)
        return m1 & m2 & m3 & ((zmax - zmin) <= max_jump_abs + max_jump_rel * zmin)

    t1 = ok(za, zc, zb, ma, mc, mb)
    t2 = ok(zb, zc, zd, mb, mc, md)
    faces.append(np.stack([a[t1], c[t1], b[t1]], 1))
    faces.append(np.stack([b[t2], c[t2], d[t2]], 1))
    F = np.concatenate(faces)
    used = np.unique(F)
    remap = -np.ones(h * w, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return Ps.reshape(-1, 3)[used], remap[F], used


def write_usd(
    path: Path,
    V_w: np.ndarray,
    F: np.ndarray,
    colors: np.ndarray,
    T_wo: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    collider: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Write the twin stage: render mesh with vertex colours, collider, matched capture camera.

    With ``collider`` given, the collider is a separate, invisible, coarser triangle mesh and the
    dense render mesh carries no physics; otherwise the render mesh itself is the collider.
    """
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

    mesh = UsdGeom.Mesh.Define(stage, "/World/ScanTwin/Surface")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V_w.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.reshape(-1).astype(np.int32)))
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lo, hi = V_w.min(0), V_w.max(0)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
    )
    pv.Set(Vt.Vec3fArray.FromNumpy(colors.astype(np.float32)))
    target = mesh
    if collider is not None:
        Vc, Fc = collider
        target = UsdGeom.Mesh.Define(stage, "/World/ScanTwin/Collider")
        target.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Vc.astype(np.float32)))
        target.CreateFaceVertexCountsAttr(
            Vt.IntArray.FromNumpy(np.full(len(Fc), 3, dtype=np.int32))
        )
        target.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(Fc.reshape(-1).astype(np.int32)))
        target.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        target.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        target.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(target.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(target.GetPrim()).CreateApproximationAttr("none")

    # USD cameras look down -Z with +Y up; the optical frame looks down +Z with +Y down.
    cam = UsdGeom.Camera.Define(stage, "/World/Cameras/Capture")
    flip = np.diag([1.0, -1.0, -1.0])
    R = T_wo[:3, :3] @ flip
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = T_wo[:3, 3]
    cam.AddTransformOp().Set(Gf.Matrix4d(M.T.tolist()))  # Gf matrices are row-vector convention
    # Intrinsics in USD camera units. OpenCV puts pixel i's centre at i; USD's film spans whole
    # pixels, so pixel i's centre sits at i + 0.5. USD places the principal point at
    # W/2 - h_offset and H/2 + v_offset (in pixels, v down). Signs and the half pixel were
    # found by measurement on 2026-12-08: depth closure in Isaac Sim 6.2 and the USD frustum
    # (tests/test_scan_to_twin.py).
    s = APERTURE_MM_PER_PX
    focal = float(K[0, 0] * s)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(width * s)
    cam.CreateVerticalApertureAttr(
        float(focal * height / K[1, 1])
    )  # keeps fy, not fx, on the vertical
    cam.CreateHorizontalApertureOffsetAttr(float((width / 2.0 - (K[0, 2] + 0.5)) * s))
    cam.CreateVerticalApertureOffsetAttr(float(((K[1, 2] + 0.5) - height / 2.0) * focal / K[1, 1]))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 20.0))
    stage.GetRootLayer().customLayerData = {
        "scan_to_twin": "single-view RGB-D twin; see twin_build.json"
    }
    stage.Save()


def main() -> None:
    """Build the twin and write its record."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=2, help="pixel stride for the mesh grid")
    ap.add_argument("--min-valid-frac", type=float, default=0.8)
    ap.add_argument("--max-std-mm", type=float, default=10.0)
    ap.add_argument("--max-std-rel", type=float, default=0.01)
    ap.add_argument("--z-min", type=float, default=0.15)
    ap.add_argument("--z-max", type=float, default=4.0)
    ap.add_argument("--plane-tol", type=float, default=0.012)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--collider-stride",
        type=int,
        default=0,
        help="pixel stride of a separate coarse collider mesh; 0 = render mesh is the collider",
    )
    ap.add_argument(
        "--up-hint",
        choices=("support", "image-up"),
        default="support",
        help="how to choose the floor's plane group; image-up for a roughly level camera",
    )
    args = ap.parse_args()

    meta = json.loads((args.capture / "capture.json").read_text())
    data = np.load(args.capture / "capture.npz")
    ci = meta["color_info"]
    K = np.array(ci["K"], dtype=np.float64).reshape(3, 3)
    W, H = ci["width"], ci["height"]

    z, mask, filt = median_depth(
        data["depth_mm"],
        args.min_valid_frac,
        args.max_std_mm,
        args.max_std_rel,
        args.z_min,
        args.z_max,
    )
    P = backproject(np.nan_to_num(z), K)
    pts = P[mask]
    floor = find_floor(
        pts[:: max(1, len(pts) // 60000)],
        args.seed,
        n_planes=5,
        tol=args.plane_tol,
        parallel_deg=8.0,
        up_hint=args.up_hint,
    )
    T_wo = world_from_optical(np.asarray(floor["normal"]), floor["d"])

    V_o, F, used = grid_mesh(P, mask, args.stride, max_jump_abs=0.02, max_jump_rel=0.04)
    V_w = V_o @ T_wo[:3, :3].T + T_wo[:3, 3]
    color = np.median(data["color"], axis=0).astype(np.float64) / 255.0
    C = color[:: args.stride, :: args.stride].reshape(-1, 3)[used]
    C = C**2.2  # sRGB-ish to linear for displayColor

    floor_pts_w = pts @ T_wo[:3, :3].T + T_wo[:3, 3]
    floor_inl = np.abs(floor_pts_w[:, 2]) < args.plane_tol
    acc = data["imu_acc"].mean(0) if "imu_acc" in data else None

    args.out.mkdir(parents=True, exist_ok=True)
    usd = args.out / "scan_twin.usda"
    collider = None
    if args.collider_stride:
        Vc_o, Fc, _ = grid_mesh(P, mask, args.collider_stride, max_jump_abs=0.02, max_jump_rel=0.04)
        collider = (Vc_o @ T_wo[:3, :3].T + T_wo[:3, 3], Fc)
    write_usd(usd, V_w, F, C, T_wo, K, W, H, collider)
    np.save(args.out / "real_depth_m.npy", z.astype(np.float32))
    np.save(args.out / "valid_mask.npy", mask)
    np.save(args.out / "T_world_optical.npy", T_wo)

    rec = {
        "schema": "scan-to-twin-build-v1",
        "capture": {
            "dir": str(args.capture),
            "board": meta.get("board"),
            "captured_at_utc": meta.get("captured_at_utc"),
            "capture_npz_sha256": sha256(args.capture / "capture.npz"),
        },
        "intrinsics": {
            "width": W,
            "height": H,
            "fx": K[0, 0],
            "fy": K[1, 1],
            "cx": K[0, 2],
            "cy": K[1, 2],
            "distortion_ignored": ci["D"],
            "frame_id": ci["frame_id"],
        },
        "depth_filter": {
            **filt,
            "min_valid_frac": args.min_valid_frac,
            "max_std_mm": args.max_std_mm,
            "max_std_rel": args.max_std_rel,
            "z_range_m": [args.z_min, args.z_max],
        },
        "gravity_from_scene": {
            k: floor[k]
            for k in ("planes", "up_group", "floor_index", "up_from_parallel_pair", "up_hint")
        },
        "camera_height_above_floor_m": round(floor["d"], 4),
        "camera_pitch_down_deg": round(
            float(np.degrees(np.arcsin(np.clip(-T_wo[2, 2], -1, 1)))), 2
        ),
        "floor_points_within_tol": int(floor_inl.sum()),
        "imu_mean_acc_mps2": None if acc is None else [round(float(x), 4) for x in acc],
        "imu_tilt_from_vertical_deg": None
        if acc is None
        else round(float(np.degrees(np.arccos(abs(acc[2]) / np.linalg.norm(acc)))), 3),
        "mesh": {
            "stride": args.stride,
            "vertices": int(len(V_w)),
            "triangles": int(len(F)),
            "extent_min_m": [round(float(x), 4) for x in V_w.min(0)],
            "extent_max_m": [round(float(x), 4) for x in V_w.max(0)],
        },
        "collider": {
            "separate": bool(collider),
            "stride": args.collider_stride or args.stride,
            "triangles": int(len(collider[1])) if collider else int(len(F)),
        },
        "units": {"metersPerUnit": 1.0, "upAxis": "Z"},
        "outputs": {
            "scan_twin.usda": sha256(usd),
            "real_depth_m.npy": sha256(args.out / "real_depth_m.npy"),
        },
    }
    (args.out / "twin_build.json").write_text(json.dumps(rec, indent=2))
    print(
        json.dumps(
            {
                k: rec[k]
                for k in (
                    "depth_filter",
                    "camera_height_above_floor_m",
                    "camera_pitch_down_deg",
                    "gravity_from_scene",
                    "mesh",
                    "imu_tilt_from_vertical_deg",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
