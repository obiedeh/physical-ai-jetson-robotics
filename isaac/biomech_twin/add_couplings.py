"""Rebuild MyoArm's joint couplings as PhysX mimic joints, in an override layer.

MuJoCo couples 11 joints of the shoulder girdle to the arm with
``<equality><joint>`` constraints, all linear here: ``q1 = c0 + c1 q2``.
The importer drops them. PhysX's mimic joint enforces
``q1 + gearing q2 + offset = 0``, so each coupling becomes a
``PhysxMimicJointAPI`` on the coupled revolute joint with ``gearing = -c1``
and ``offset = -c0``.

The mimic joints are written to a new USD layer that sublayers the imported
chain USD, so the importer's output stays as it was. A coupling with
non-zero higher-order coefficients is refused rather than linearised.

Usage::

    python add_couplings.py <myoarm_r_chain.xml> <chain usd> <out.usda> <couplings.json>
"""

from __future__ import annotations

import json
import os
import sys

import mujoco
from pxr import Sdf, Usd, UsdPhysics


def main() -> None:
    """Command line entry point."""
    xml, base_usd, out, record = sys.argv[1:5]
    m = mujoco.MjModel.from_xml_path(xml)
    base = Usd.Stage.Open(base_usd)
    joints = {p.GetName(): p for p in base.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    layer = Sdf.Layer.CreateNew(out)
    layer.subLayerPaths.append(os.path.relpath(base_usd, os.path.dirname(os.path.abspath(out))))
    stage = Usd.Stage.Open(layer)
    rows = []
    for e in range(m.neq):
        if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
            raise SystemExit(f"equality {e} is not a joint coupling")
        c = m.eq_data[e][:5]
        if any(abs(x) > 0 for x in c[2:]):
            raise SystemExit(f"equality {e} is not linear: {c.tolist()}")
        follower = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.eq_obj1id[e])
        leader = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.eq_obj2id[e])
        f_prim, l_prim = joints[follower], joints[leader]
        f_axis = UsdPhysics.RevoluteJoint(f_prim).GetAxisAttr().Get()
        l_axis = UsdPhysics.RevoluteJoint(l_prim).GetAxisAttr().Get()
        inst = f"rot{f_axis}"
        prim = stage.OverridePrim(f_prim.GetPath())
        prim.AddAppliedSchema(f"PhysxMimicJointAPI:{inst}")
        prefix = f"physxMimicJoint:{inst}:"
        prim.CreateRelationship(prefix + "referenceJoint").SetTargets([l_prim.GetPath()])
        prim.CreateAttribute(prefix + "referenceJointAxis", Sdf.ValueTypeNames.Token).Set(
            f"rot{l_axis}"
        )
        prim.CreateAttribute(prefix + "gearing", Sdf.ValueTypeNames.Float).Set(float(-c[1]))
        prim.CreateAttribute(prefix + "offset", Sdf.ValueTypeNames.Float).Set(float(-c[0]))
        rows.append(
            {
                "follower": follower,
                "leader": leader,
                "c0": float(c[0]),
                "c1": float(c[1]),
                "gearing": float(-c[1]),
                "offset": float(-c[0]),
                "follower_axis": inst,
            }
        )
    layer.Save()
    with open(record, "w") as fh:
        json.dump(rows, fh, indent=1)
    print(f"{len(rows)} couplings written as mimic joints to {out}")


if __name__ == "__main__":
    main()
