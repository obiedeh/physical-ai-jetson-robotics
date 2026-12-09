"""Tests for the scan-to-twin builder (isaac/scan_to_twin/build_scan_twin.py).

They need OpenUSD (``pxr`` from ``usd-core`` or Isaac Sim's Python) and are
skipped without it. Each test builds a synthetic input whose right answer is
known, so a pass means the function found it, not that it ran.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pxr")
pytest.importorskip("scipy")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "isaac" / "scan_to_twin"))

import build_scan_twin as bst  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

K = np.array([[480.0, 0.0, 319.0], [0.0, 479.5, 243.4], [0.0, 0.0, 1.0]])


def test_median_depth_rejects_moving_and_dropout_pixels() -> None:
    n, h, w = 20, 4, 4
    d = np.full((n, h, w), 1000, dtype=np.uint16)
    d[::2, 0, 0] = 1400  # something moves through pixel (0, 0)
    d[: n // 2, 1, 1] = 0  # pixel (1, 1) drops out half the time
    z, mask, stats = bst.median_depth(d, 0.8, 10.0, 0.01, 0.15, 4.0)
    assert not mask[0, 0] and not mask[1, 1]
    assert mask.sum() == h * w - 2
    assert np.isclose(z[2, 2], 1.0)
    assert stats["rejected_unstable"] == 1


def test_backproject_inverts_the_pinhole() -> None:
    z = np.full((480, 640), 2.0)
    P = bst.backproject(z, K)
    u, v = 500, 100
    x, y, zz = P[v, u]
    assert np.isclose(K[0, 0] * x / zz + K[0, 2], u)
    assert np.isclose(K[1, 1] * y / zz + K[1, 2], v)


def test_find_floor_picks_the_farther_of_two_parallel_planes() -> None:
    rng = np.random.default_rng(0)
    up = np.array([0.0, -0.6, -0.8])  # optical-frame normal pointing back toward the camera
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.cross(up, e1)

    def plane(dist: float, n: int) -> np.ndarray:
        a, b = rng.uniform(-1, 1, (2, n))
        return -dist * up + np.outer(a, e1) + np.outer(b, e2)

    desk, floor = plane(0.36, 4000), plane(1.14, 3000)
    wall_n = e1
    wall = (
        0.5 * wall_n
        + np.outer(rng.uniform(-1, 1, 2500), up)
        + np.outer(rng.uniform(-1, 1, 2500), e2)
    )
    res = bst.find_floor(
        np.vstack([desk, floor, wall]), seed=1, n_planes=4, tol=0.005, parallel_deg=5.0
    )
    assert res["up_from_parallel_pair"]
    assert np.isclose(res["d"], 1.14, atol=0.005)
    assert abs(np.asarray(res["normal"]) @ up) > 0.999


def test_find_floor_image_up_hint_beats_a_large_wall() -> None:
    """Level camera: wall and box fronts outvote the floor unless the image-up hint is set."""
    rng = np.random.default_rng(3)
    floor_n = np.array([0.0, -0.97, -0.25])  # floor seen from a camera pitched 15 degrees down
    wall_n = np.array([0.0, 0.25, -0.97])

    def plane(n: np.ndarray, dist: float, count: int) -> np.ndarray:
        e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.cross(n, e1)
        a, b = rng.uniform(-1, 1, (2, count))
        return -dist * n + np.outer(a, e1) + np.outer(b, e2)

    pts = np.vstack(
        [plane(wall_n, 1.04, 6000), plane(wall_n, 0.46, 1500), plane(floor_n, 0.36, 3500)]
    )
    by_support = bst.find_floor(pts, seed=1, n_planes=3, tol=0.005, parallel_deg=5.0)
    assert abs(np.asarray(by_support["normal"]) @ wall_n) > 0.999  # the failure mode
    hinted = bst.find_floor(
        pts, seed=1, n_planes=3, tol=0.005, parallel_deg=5.0, up_hint="image-up"
    )
    assert abs(np.asarray(hinted["normal"]) @ floor_n) > 0.999
    assert np.isclose(hinted["d"], 0.36, atol=0.005)


def test_grid_mesh_does_not_bridge_a_depth_jump() -> None:
    z = np.full((10, 10), 1.0)
    z[:, 5:] = 1.5  # an occlusion edge between columns 4 and 5
    P = bst.backproject(z, K)
    V, F, _ = bst.grid_mesh(P, np.ones_like(z, bool), 1, max_jump_abs=0.02, max_jump_rel=0.04)
    spans = np.ptp(V[F][:, :, 2], axis=1)
    assert len(F) == 2 * 9 * 8  # 9 x 4 + 9 x 4 quads on each side, none across the edge
    assert spans.max() < 1e-9


def test_usd_camera_projects_like_the_real_pinhole(tmp_path: Path) -> None:
    """Guards the aperture-offset signs: a world point must land on the same pixel as with K."""
    T = bst.world_from_optical(np.array([0.0, -0.59, -0.81]), 1.1)
    V = np.zeros((3, 3))
    F = np.array([[0, 1, 2]])
    out = tmp_path / "t.usda"
    bst.write_usd(out, V, F, np.zeros((3, 3)), T, K, 640, 480)
    stage = Usd.Stage.Open(str(out))
    cam = UsdGeom.Camera(stage.GetPrimAtPath("/World/Cameras/Capture")).GetCamera(0)
    fr = cam.frustum
    view, proj = fr.ComputeViewMatrix(), fr.ComputeProjectionMatrix()
    for u, v, depth in [(100.0, 50.0, 0.8), (600.0, 400.0, 1.5), (319.0, 243.4, 1.0)]:
        p_opt = np.array([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth])
        p_w = T[:3, :3] @ p_opt + T[:3, 3]
        ndc = proj.Transform(view.Transform(Gf.Vec3d(*p_w)))
        # USD film coordinates put pixel i's centre at i + 0.5; OpenCV puts it at i.
        u_usd = (ndc[0] + 1.0) / 2.0 * 640 - 0.5
        v_usd = (1.0 - ndc[1]) / 2.0 * 480 - 0.5
        assert abs(u_usd - u) < 0.01 and abs(v_usd - v) < 0.01, (u, v, u_usd, v_usd)
