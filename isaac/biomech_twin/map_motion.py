"""Map MuJoCo's sequential hinge angles to PhysX spherical-joint coordinates.

Where a MuJoCo body has several hinges, MuJoCo applies them one after the
other (``R = R(a1, q1) R(a2, q2) ...``). The importer turns such a body into
one PhysX D6 joint, and PhysX reads that joint's coordinates as a rotation
vector along the joint axes (``R = exp(q1 a1 + q2 a2 + ...)``; checked on the
replay, 0.000 degrees on the shoulder). Feeding MuJoCo's angles unchanged is
therefore wrong whenever two axes of one body move together.

This script writes a copy of the motion whose angles on multi-hinge bodies
are the projections of ``log(R_sequential)`` onto the joint axes. It also
records, per body, the part of the rotation vector the axes cannot express:
a two-hinge body's sequential rotation generally has a component along the
missing third axis, and non-orthogonal axes cannot be projected exactly.

Usage::

    python map_motion.py <myoarm_r_skeletal.xml> <motion.npz> <mapped.npz> <residual.json>
"""

from __future__ import annotations

import json
import sys

import mujoco
import numpy as np


def _rotvec_to_matrix(v: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(v)
    if angle < 1e-15:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx


def _matrix_to_rotvec(r: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, r.reshape(-1))
    vec = np.zeros(3)
    mujoco.mju_quat2Vel(vec, quat, 1.0)
    return vec


def main() -> None:
    """Command line entry point."""
    xml, motion_path, out_path, residual_path = sys.argv[1:5]
    m = mujoco.MjModel.from_xml_path(xml)
    motion = dict(np.load(motion_path))
    q = motion["qpos"].copy()
    residual = {}
    for b in range(m.nbody):
        n = m.body_jntnum[b]
        if n < 2:
            continue
        adr = m.body_jntadr[b]
        axes = m.jnt_axis[adr : adr + n]
        cols = [m.jnt_qposadr[j] for j in range(adr, adr + n)]
        worst = 0.0
        for k in range(len(q)):
            r = np.eye(3)
            for axis, angle in zip(axes, motion["qpos"][k, cols], strict=True):
                r = r @ _rotvec_to_matrix(axis * angle)
            vec = _matrix_to_rotvec(r)
            coords, *_ = np.linalg.lstsq(axes.T, vec, rcond=None)
            q[k, cols] = coords
            worst = max(worst, float(np.linalg.norm(axes.T @ coords - vec)))
        residual[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)] = {
            "hinges": int(n),
            "max_unrepresented_rotation_deg": float(np.degrees(worst)),
            "max_axis_cos": float(np.abs(axes @ axes.T - np.eye(n)).max()),
        }
    motion["qpos"] = q
    np.savez(out_path, **motion)
    open(residual_path, "w").write(json.dumps(residual, indent=1))
    for name, v in residual.items():
        print(
            f"{name:14s} {v['hinges']} hinges  unrepresented up to "
            f"{v['max_unrepresented_rotation_deg']:.3f} deg"
            f"  axis cos {v['max_axis_cos']:.3f}"
        )


if __name__ == "__main__":
    main()
