"""Compare the Isaac Sim replay of MyoArm with MuJoCo and write the report tables.

Inputs: the MuJoCo recording (``record_motion.py``), the MuJoCo PD run and
gains (``mujoco_pd.py``) and the Isaac Sim replay (``isaac_playback.py``).

* **Kinematic error per link.** With the same 38 joint angles, each link's
  position and orientation in Isaac against MuJoCo's body pose, both taken
  relative to the fixed root body (``Full Body``), over all 601 frames:
  maximum position error (mm) and maximum orientation error (degrees).
* **Single-axis probes.** Each joint alone at half its limit in Isaac and in
  MuJoCo's forward kinematics; the worst link error for each probe.
* **Driven error per joint.** RMS over the recording of Isaac's tracked
  angle against the recorded angle, MuJoCo's PD-tracked angle against the
  recorded angle, and Isaac against MuJoCo PD, in degrees.

Writes ``results.json`` and prints both tables as Markdown.

Usage::

    python compare.py <myoarm_r_skeletal.xml> <motion.npz> <mujoco_pd.npz> \
        <isaac_playback.npz> <gains.json> <results.json>
"""

from __future__ import annotations

import json
import sys

import mujoco
import numpy as np


def _quat_conj(q):
    return q * np.array([1, -1, -1, -1])


def _quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        -1,
    )


def _rotate(q, v):
    qv = np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], -1)
    return _quat_mul(_quat_mul(q, qv), _quat_conj(q))[..., 1:]


def _relative(pos, quat, root):
    """Poses of every body in the frame of body ``root``; quat is wxyz."""
    rq = _quat_conj(quat[:, root : root + 1])
    return _rotate(rq, pos - pos[:, root : root + 1]), _quat_mul(rq, quat)


def usd_name(mujoco_name: str) -> str:
    """The prim name the importer gives a MuJoCo body."""
    name = mujoco_name.replace(" ", "_")
    return "_" + name if name[0].isdigit() else name


def main() -> None:
    """Command line entry point."""
    xml_p, motion_p, pd_p, isaac_p, gains_p, out_p = sys.argv[1:7]
    mo, pd, isa = np.load(motion_p), np.load(pd_p), np.load(isaac_p)
    gains = json.loads(open(gains_p).read())
    meta = json.loads(str(isa["meta"]))

    # kinematic
    bodies = [usd_name(str(b)) for b in mo["bodies"]]
    links = [str(n) for n in isa["links"]]
    common = [b for b in bodies if b in links]
    mj_idx = [bodies.index(b) for b in common]
    is_idx = [links.index(b) for b in common]
    root = common.index("Full_Body")
    mp, mq = _relative(mo["xpos"][:, mj_idx], mo["xquat"][:, mj_idx], root)
    poses = isa["poses"][:, is_idx]
    ip = poses[..., :3]
    iq = poses[..., [6, 3, 4, 5]]  # tensor API gives xyzw
    ip, iq = _relative(ip, iq, root)
    pos_err = np.linalg.norm(ip - mp, axis=-1) * 1000
    dq = _quat_mul(_quat_conj(mq), iq)
    ang_err = np.degrees(2 * np.arccos(np.clip(np.abs(dq[..., 0]), 0, 1)))
    kin = {
        b: {"max_pos_mm": float(pos_err[:, i].max()), "max_rot_deg": float(ang_err[:, i].max())}
        for i, b in enumerate(common)
    }
    missing = sorted(set(b for b in bodies if b not in links) - {"world"})

    # single-axis probes
    model = mujoco.MjModel.from_xml_path(xml_p)
    data = mujoco.MjData(model)
    dof_names = [str(d) for d in isa["dofs"]]
    mj_joint_names = [str(j) for j in mo["joints"]]
    probes = {}
    for j, name in enumerate(dof_names):
        q_isaac = isa["probe_q"][j]
        data.qpos[:] = [q_isaac[dof_names.index(n)] for n in mj_joint_names]
        mujoco.mj_kinematics(model, data)
        pm, qm = _relative(data.xpos[None, mj_idx], data.xquat[None, mj_idx], root)
        pp = isa["probe_poses"][j][None, is_idx]
        pi, qi = _relative(pp[..., :3], pp[..., [6, 3, 4, 5]], root)
        dqp = _quat_mul(_quat_conj(qm), qi)
        probes[name] = {
            "angle_rad": float(q_isaac[j]),
            "max_pos_mm": float(np.linalg.norm(pi - pm, axis=-1).max() * 1000),
            "max_rot_deg": float(
                np.degrees(2 * np.arccos(np.clip(np.abs(dqp[..., 0]), 0, 1))).max()
            ),
        }

    # driven
    dofs = [str(d) for d in isa["dofs"]]
    joints = [str(j) for j in mo["joints"]]
    order = [dofs.index(j) for j in joints]
    q_rec, q_mj, q_is = mo["qpos"], pd["tracked"], isa["tracked"][:, order]
    rms = lambda e: np.degrees(np.sqrt((e**2).mean(0)))  # noqa: E731
    drv = {
        j: {
            "isaac_vs_recorded_deg": float(a),
            "mujoco_pd_vs_recorded_deg": float(b),
            "isaac_vs_mujoco_pd_deg": float(c),
            "range_deg": float(np.degrees(np.ptp(q_rec[:, i]))),
        }
        for i, (j, a, b, c) in enumerate(
            zip(joints, rms(q_is - q_rec), rms(q_mj - q_rec), rms(q_is - q_mj), strict=True)
        )
    }
    kp_back = (
        np.array(meta.get("gains_read_back_kp", [[]])[0])
        if meta.get("gains_read_back_kp")
        else None
    )
    kp_set = np.array([gains["kp"][d] for d in dofs])
    result = {
        "kinematic": kin,
        "probes": probes,
        "bodies_not_in_usd": missing,
        "driven": drv,
        "meta": meta,
        "gain_read_back_max_rel_diff": (
            float(np.max(np.abs(kp_back - kp_set) / kp_set))
            if kp_back is not None and kp_back.size
            else None
        ),
        "summary": {
            "kinematic_max_pos_mm": float(pos_err.max()),
            "kinematic_max_rot_deg": float(ang_err.max()),
            "driven_rms_all_isaac_vs_recorded_deg": float(
                np.degrees(np.sqrt(((q_is - q_rec) ** 2).mean()))
            ),
            "driven_rms_all_mujoco_pd_vs_recorded_deg": float(
                np.degrees(np.sqrt(((q_mj - q_rec) ** 2).mean()))
            ),
            "driven_rms_all_isaac_vs_mujoco_pd_deg": float(
                np.degrees(np.sqrt(((q_is - q_mj) ** 2).mean()))
            ),
            "links_compared": len(common),
        },
    }
    open(out_p, "w").write(json.dumps(result, indent=1))
    print(
        json.dumps(result["summary"], indent=1),
        "\nnot in USD:",
        missing,
        "\ngain read-back max relative difference:",
        result["gain_read_back_max_rel_diff"],
    )
    print("\n| Link | Max position error (mm) | Max orientation error (deg) |\n|---|---|---|")
    for b, v in kin.items():
        print(f"| {b} | {v['max_pos_mm']:.3f} | {v['max_rot_deg']:.3f} |")
    print(
        "\n| Joint alone | Angle (rad) | Max position error (mm) | Max orientation error (deg) |"
        "\n|---|---|---|---|"
    )
    for j, v in probes.items():
        print(f"| {j} | {v['angle_rad']:.3f} | {v['max_pos_mm']:.3f} | {v['max_rot_deg']:.3f} |")
    print(
        "\n| Joint | Range (deg) | Isaac vs recorded | MuJoCo PD vs recorded | Isaac vs MuJoCo PD |"
        "\n|---|---|---|---|---|"
    )
    for j, v in drv.items():
        print(
            f"| {j} | {v['range_deg']:.1f} | {v['isaac_vs_recorded_deg']:.2f} | "
            f"{v['mujoco_pd_vs_recorded_deg']:.2f} | {v['isaac_vs_mujoco_pd_deg']:.2f} |"
        )


if __name__ == "__main__":
    main()
