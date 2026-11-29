"""Give every multi-hinge body its own chain of single-hinge bodies, for PhysX.

MuJoCo applies the hinges of one body one after another. Isaac Sim's importer
turns such a body into one PhysX spherical (D6) joint whose coordinates are a
rotation vector, which cannot hold every rotation two sequential hinges make
(reports/biomech_twin: up to 51 degrees at the shoulder). This script writes
the same mechanism as revolute joints only: a body with hinges j1..jn becomes
n nested bodies. The first takes the body's position and orientation and
carries j1; each next one sits at the identity transform inside the previous
one and carries the next hinge; the last keeps the body's name and everything
the body held (inertial, geoms, sites, children). With identical frames the
chain rotates exactly as MuJoCo's sequential hinges.

The inserted bodies need mass for PhysX; they get ``LINK_MASS`` and an
inertia of ``LINK_INERTIA``. The script checks, over every frame of the
recorded motion, that each original body's world pose in the chain model
equals the original model's, and prints the largest difference.

Usage::

    python split_hinges.py <myoarm_r_skeletal.xml> <motion.npz> <myoarm_r_chain.xml>
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

LINK_MASS = 1e-4  # kg, for each inserted body
LINK_INERTIA = 1e-9  # kg m^2, each principal moment


def split(root: ET.Element) -> list[str]:
    """Split every body with more than one joint in place; return the split body names."""
    done = []
    parents = {child: parent for parent in root.iter() for child in parent}
    for body in list(root.find("worldbody").iter("body")):
        joints = body.findall("joint")
        if len(joints) < 2:
            continue
        parent = parents[body]
        index = list(parent).index(body)
        parent.remove(body)
        name = body.get("name")
        outer = ET.Element("body", {"name": f"{name}__hinge0"})
        for key in ("pos", "quat", "childclass"):
            if body.get(key) is not None:
                outer.set(key, body.attrib.pop(key))
        current = outer
        for k, joint in enumerate(joints):
            body.remove(joint)
            if k == len(joints) - 1:
                holder = body  # the original body carries the last hinge
            elif k == 0:
                holder = outer
            else:
                holder = ET.Element("body", {"name": f"{name}__hinge{k}"})
            if holder is not body:
                holder.insert(
                    0,
                    ET.Element(
                        "inertial",
                        {
                            "pos": "0 0 0",
                            "mass": repr(LINK_MASS),
                            "diaginertia": " ".join([repr(LINK_INERTIA)] * 3),
                        },
                    ),
                )
            holder.insert(1 if holder is not body else 0, joint)
            if holder is not outer:
                current.append(holder)
                current = holder
        body.set("pos", "0 0 0")
        body.set("quat", "1 0 0 0")
        parent.insert(index, outer)
        done.append(name)
    return done


def main() -> None:
    """Command line entry point."""
    src, motion_path, out = sys.argv[1:4]
    root = ET.parse(src).getroot()
    names = split(root)
    ET.ElementTree(root).write(out)
    a, b = mujoco.MjModel.from_xml_path(src), mujoco.MjModel.from_xml_path(out)
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    ja = [mujoco.mj_id2name(a, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(a.njnt)]
    cols = [b.jnt_qposadr[mujoco.mj_name2id(b, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ja]
    bodies = [mujoco.mj_id2name(a, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(a.nbody)]
    ids = [mujoco.mj_name2id(b, mujoco.mjtObj.mjOBJ_BODY, n) for n in bodies]
    worst_pos = worst_rot = 0.0
    for q in np.load(motion_path)["qpos"]:
        da.qpos[:] = q
        db.qpos[cols] = q
        mujoco.mj_kinematics(a, da)
        mujoco.mj_kinematics(b, db)
        worst_pos = max(worst_pos, float(np.abs(da.xpos - db.xpos[ids]).max()))
        dots = np.abs((da.xquat * db.xquat[ids]).sum(1)).clip(0, 1)
        worst_rot = max(worst_rot, float(np.degrees(2 * np.arccos(dots)).max()))
    print(f"split {len(names)} bodies: {names}")
    print(
        f"chain model: {b.nbody} bodies, {b.njnt} joints, mass added "
        f"{b.body_mass.sum() - a.body_mass.sum():.2e} kg; over the motion, largest body "
        f"pose difference {worst_pos * 1000:.2e} mm, {worst_rot:.2e} deg"
    )
    if worst_pos > 1e-9 or worst_rot > 1e-4:  # arccos near 1 turns float rounding into ~1e-5 deg
        raise SystemExit("chain model does not reproduce the original kinematics")


if __name__ == "__main__":
    main()
