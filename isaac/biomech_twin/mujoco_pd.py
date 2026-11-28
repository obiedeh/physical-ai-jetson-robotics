"""Drive MyoArm's joints along the recorded motion with PD control in MuJoCo, and write the gains.

The Omniverse copy has no muscles, so the comparison drives joints, not
muscles, in both simulators. This script

1. sets one PD gain pair per joint for a 10 Hz, critically damped tracker:
   ``kp = I * w**2`` and ``kd = 2 * I * w`` with ``w = 2 pi 10`` and ``I`` the
   joint's diagonal of the mass matrix (armature included) at the reference
   pose. The same numbers go to Isaac Sim through ``gains.json``; PhysX's drive
   damping replaces the joint's own, so Isaac gets ``kd + damping``
   (``kd_total``) while MuJoCo keeps its passive damping and adds ``kd``;
2. runs the skeletal model (no muscles, joint couplings kept) at its 2 ms
   step with gravity, applying ``kp * (target - q) - kd * qdot`` as joint
   torque, the target interpolated linearly from the recording;
3. saves the tracked joint angles every 10 ms.

Usage::

    python mujoco_pd.py <myoarm_r_skeletal.xml> <motion.npz> <gains.json> <out.npz>
"""

from __future__ import annotations

import json
import sys

import mujoco
import numpy as np

BANDWIDTH_HZ = 10.0


def main() -> None:
    """Command line entry point."""
    xml, motion_path, gains_path, out_path = sys.argv[1:5]
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    motion = np.load(motion_path)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    assert names == [str(j) for j in motion["joints"]]
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full)  # MuJoCo 3.17 signature: (model, data, destination)
    inertia = np.diag(full).copy()
    w = 2 * np.pi * BANDWIDTH_HZ
    kp, kd = inertia * w**2, 2 * inertia * w
    damping = m.dof_damping.copy()
    gains = {
        "bandwidth_hz": BANDWIDTH_HZ,
        "kp": dict(zip(names, kp.tolist(), strict=True)),
        "kd": dict(zip(names, kd.tolist(), strict=True)),
        "kd_total": dict(zip(names, (kd + damping).tolist(), strict=True)),
        "inertia": dict(zip(names, inertia.tolist(), strict=True)),
        "passive_damping": dict(zip(names, damping.tolist(), strict=True)),
    }
    open(gains_path, "w").write(json.dumps(gains, indent=1))

    t_rec, q_rec = motion["t"], motion["qpos"]
    d.qpos[:] = q_rec[0]
    d.qvel[:] = 0
    every = int(round((t_rec[1] - t_rec[0]) / m.opt.timestep))
    steps = (len(t_rec) - 1) * every
    tracked = [d.qpos.copy()]
    for s in range(1, steps + 1):
        tnow = (s - 1) * m.opt.timestep
        target = np.array(
            [np.interp(tnow + m.opt.timestep, t_rec, q_rec[:, j]) for j in range(m.nq)]
        )
        d.qfrc_applied[:] = kp * (target - d.qpos) - kd * d.qvel
        mujoco.mj_step(m, d)
        if s % every == 0:
            tracked.append(d.qpos.copy())
    np.savez(out_path, joints=np.array(names), tracked=np.array(tracked), t=t_rec)
    err = np.array(tracked) - q_rec
    print(
        f"MuJoCo PD: RMS tracking error over all joints {np.sqrt((err**2).mean()):.4f} rad, "
        f"worst joint {np.sqrt((err**2).mean(0)).max():.4f} rad"
    )


if __name__ == "__main__":
    main()
