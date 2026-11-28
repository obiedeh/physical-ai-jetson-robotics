"""Audit the imported USD against the MJCF: mass, inertia, joint armature, drive limits.

Reads the USD with plain ``usd-core`` (no Isaac Sim needed) and the MJCF with
MuJoCo, and lists for every body its mass and principal inertia in both, and
for every joint the armature and drive ``maxForce`` the importer wrote.
Writes ``audit.json`` and prints the bodies and joints that differ.

Usage::

    python audit_usd.py <myoarm_r_skeletal.xml> <myoarm_r.usd> <audit.json>
"""

from __future__ import annotations

import json
import sys

import mujoco
import numpy as np
from pxr import Usd, UsdPhysics


def usd_name(name: str) -> str:
    """The prim name the importer gives a MuJoCo body or joint."""
    name = name.replace(" ", "_")
    return "_" + name if name[0].isdigit() else name


def main() -> None:
    """Command line entry point."""
    xml, usd, out = sys.argv[1:4]
    m = mujoco.MjModel.from_xml_path(xml)
    stage = Usd.Stage.Open(usd)
    prims = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.MassAPI)}
    bodies = []
    for b in range(1, m.nbody):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        prim = prims.get(usd_name(name))
        usd_mass = prim.GetAttribute("physics:mass").Get() if prim else None
        usd_inertia = (
            list(prim.GetAttribute("physics:diagonalInertia").Get() or ()) if prim else None
        )
        row = {
            "body": name,
            "mujoco_mass": float(m.body_mass[b]),
            "usd_mass": usd_mass,
            "mujoco_inertia": sorted(m.body_inertia[b].tolist()),
            "usd_inertia": sorted(usd_inertia) if usd_inertia else usd_inertia,
        }
        row["mass_matches"] = (
            usd_mass is not None
            and abs(usd_mass - row["mujoco_mass"]) <= 1e-6 + 1e-4 * row["mujoco_mass"]
        )
        row["inertia_matches"] = bool(usd_inertia) and np.allclose(
            row["usd_inertia"], row["mujoco_inertia"], rtol=1e-3, atol=1e-9
        )
        bodies.append(row)
    joints = []
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint) or p.IsA(UsdPhysics.FixedJoint):
            continue
        attrs = {a.GetName(): a.Get() for a in p.GetAttributes()}
        joints.append(
            {
                "joint": p.GetName(),
                "type": p.GetTypeName(),
                "armature": attrs.get("physxJoint:armature"),
                "drive_max_force": sorted(
                    {v for k, v in attrs.items() if k.endswith("physics:maxForce")}
                ),
                "limits_deg": {
                    k: v for k, v in attrs.items() if "Limit" in k or k.startswith("limit:")
                },
            }
        )
    result = {
        "bodies": bodies,
        "joints": joints,
        "bodies_mass_mismatch": [r["body"] for r in bodies if not r["mass_matches"]],
        "bodies_inertia_mismatch": [r["body"] for r in bodies if not r["inertia_matches"]],
        "joints_zero_max_force": [j["joint"] for j in joints if j["drive_max_force"] == [0.0]],
    }
    open(out, "w").write(json.dumps(result, indent=1, default=str))
    for r in bodies:
        if not (r["mass_matches"] and r["inertia_matches"]):
            print(
                f"{r['body']:16s} mass MJCF {r['mujoco_mass']:.4g} USD {r['usd_mass']}  "
                f"inertia MJCF {np.round(r['mujoco_inertia'], 7).tolist()} USD {r['usd_inertia']}"
            )
    print("joints with drive maxForce 0:", len(result["joints_zero_max_force"]), "of", len(joints))


if __name__ == "__main__":
    main()
