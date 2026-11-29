"""Clip a recorded MyoArm motion to its joint limits and recompute MuJoCo's body poses.

MuJoCo's joint limits are soft: the recording goes up to 4.8 degrees past
them on 23 joints. PhysX limits are hard and clamp any angle written past
them, so a kinematic comparison on the raw recording measures the clamp, not
the conversion. This writes a copy with every angle clipped to its range and
the body poses recomputed by MuJoCo's forward kinematics for those angles.

Usage::

    python clip_motion.py <myoarm_r_skeletal.xml> <motion.npz> <clipped.npz>
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np


def main() -> None:
    """Command line entry point."""
    xml, src, out = sys.argv[1:4]
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    motion = dict(np.load(src))
    q = motion["qpos"]
    lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
    over = np.maximum(lo - q, 0) + np.maximum(q - hi, 0)
    clipped = np.clip(q, lo, hi)
    xpos, xquat = [], []
    for row in clipped:
        d.qpos[:] = row
        mujoco.mj_kinematics(m, d)
        xpos.append(d.xpos.copy())
        xquat.append(d.xquat.copy())
    motion.update(qpos=clipped, xpos=np.array(xpos), xquat=np.array(xquat))
    np.savez(out, **motion)
    print(
        f"clipped {int((over.max(0) > 0).sum())} joints, "
        f"at most {np.degrees(over.max()):.2f} deg past a limit"
    )


if __name__ == "__main__":
    main()
