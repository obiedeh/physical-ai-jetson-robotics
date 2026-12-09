"""Measure box-like objects standing on the floor of a built scan twin.

Reads the builder's outputs (real_depth_m.npy, T_world_optical.npy, twin_build.json),
places every kept pixel in the gravity-aligned world frame (z up, floor z = 0) and
reports, for the largest blobs above the floor and in front of the wall, the top height,
the width of the face nearest the camera and the horizontal distance from the camera to
that face. Distances are along the camera's viewing direction projected on the floor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def world_points(twin: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    z = np.load(twin / "real_depth_m.npy")
    T = np.load(twin / "T_world_optical.npy")
    meta = json.loads((twin / "twin_build.json").read_text())
    i = meta["intrinsics"]
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W]
    ok = z > 0
    x = np.where(ok, (u - i["cx"]) / i["fx"] * z, 0.0)
    y = np.where(ok, (v - i["cy"]) / i["fy"] * z, 0.0)
    P = (np.stack([x, y, z, np.ones_like(z)], -1) @ T.T)[..., :3]
    return P, ok, T, meta


def measure(twin: Path, wall_rows: int, n_boxes: int) -> dict:
    P, ok, T, meta = world_points(twin)
    H, W = ok.shape
    u = np.mgrid[0:H, 0:W][1]
    cam = T[:3, 3]
    fwd = T[:3, 2].copy()
    fwd[2] = 0.0
    fwd /= np.linalg.norm(fwd)
    side = np.array([-fwd[1], fwd[0], 0.0])
    dist = (P[..., :2] - cam[:2]) @ fwd[:2]
    h = P[..., 2]
    wall_mask = ok.copy()
    wall_mask[wall_rows:] = False
    wall_mask[:, : W // 6] = False
    wall_mask[:, W - W // 6 :] = False
    wall = float(np.median(dist[wall_mask]))
    blobs = ndimage.binary_opening(ok & (h > 0.03) & (dist < wall - 0.10), iterations=2)
    lab, n = ndimage.label(blobs)
    sizes = ndimage.sum(blobs, lab, range(1, n + 1))
    keep = np.argsort(sizes)[::-1][:n_boxes]
    boxes = []
    for k in sorted(keep, key=lambda k: float(u[lab == k + 1].mean())):
        sel = lab == k + 1
        d = dist[sel]
        front = sel & (dist < np.percentile(d, 10) + 0.01)
        fs = (P[front][:, :2] - cam[:2]) @ side[:2]
        boxes.append(
            {
                "image_cols": [int(u[sel].min()), int(u[sel].max())],
                "pixels": int(sel.sum()),
                "top_height_m": round(float(np.percentile(P[sel][:, 2], 99)), 4),
                "front_face_width_m": round(float(np.percentile(fs, 99) - np.percentile(fs, 1)), 4),
                "nearest_face_m": round(float(np.percentile(d, 2)), 4),
            }
        )
    return {
        "schema": "scan-to-twin-box-measure-v1",
        "twin": twin.name,
        "camera_height_m": round(float(cam[2]), 4),
        "camera_pitch_down_deg": meta.get("camera_pitch_down_deg"),
        "up_hint": meta.get("gravity_from_scene", {}).get("up_hint"),
        "wall_distance_m": round(wall, 4),
        "boxes": boxes,
        "notes": "front-face width is meaningful only for a box squarely facing the camera",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--twin", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--wall-rows", type=int, default=220, help="image rows above this see the wall")
    ap.add_argument("--boxes", type=int, default=3)
    a = ap.parse_args()
    rec = measure(a.twin, a.wall_rows, a.boxes)
    text = json.dumps(rec, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
