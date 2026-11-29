"""Export MyoSuite's MyoArm (``myoarm_r``) to one standalone MJCF for the Isaac Sim importer.

``myo_sim.load_spec("myoarm_r")`` composes the arm onto a torso scaffold in
memory. This script writes that spec as one XML file and makes five changes
the Isaac Sim 5.1 MJCF importer needs, then proves they do not change the
model:

1. The attached arm's unnamed nested ``<default>`` becomes
   ``class="myoarm_main"`` (MuJoCo refuses to reload an unnamed nested class).
2. Every geom and joint gets its compiled attributes written explicitly
   (geom type, size, position, orientation and collision flags; joint type,
   position, axis, range, limit flag, damping and armature). The importer
   does not resolve ``<default>`` classes or MJCF's implicit defaults:
   without this, ellipsoids and cylinders that take their type from a class
   import as spheres, and joints with no ``type`` attribute (MJCF's default
   is hinge) do not import as joints at all. Every body with mass also gets
   an explicit ``<inertial>`` from the compiled model: the importer does not
   derive mass from geoms, so the four bodies that rely on that (``neck``,
   ``head``, ``lunate_r``, ``capitate_r``) import with zero mass.
3. ``meshdir`` and ``texturedir`` become ``assets``, a link next to the XML to
   myo_sim's model directory. The importer appends an absolute mesh
   directory to its output path and fails.
4. A mesh file referenced by two ``<mesh>`` entries (``thorax.stl``) is
   copied to ``<out-dir>/dup/<mesh name>.stl`` for the second one: the
   importer writes one temporary USD layer per file name, and the second
   conversion of the same file fails.

5. Every ``<frame>`` (the arm is attached to the torso scaffold inside one) is
   removed and its transform folded into its children. The importer skips
   frames and everything in them: with the frame in place the whole arm is
   missing from the USD, without an error.

Before compiling, the two decorative scene geoms (``meshscene``, ``logo``,
MuJoCo binary ``.msh`` files) are deleted from the spec: the importer cannot
read ``.msh`` and aborts the whole import on it. They are not part of the
arm, and the reference motion is recorded from this same exported model.

The reloaded model is compared field by field with the in-memory one and the
script exits non-zero on any difference above 1e-6 (``MjSpec.to_xml`` itself
rounds to about six significant digits; the largest difference is printed),
and every body's world pose at the reference posture is compared too. The
inertial frame of the one massless body (``myoarm_r_root``) is left out: it
has no physical effect and moves when its frame is flattened.

A second file, ``myoarm_r_skeletal.xml``, is the same model with every
``<tendon>`` and ``<actuator>`` (the 63 muscles and their 67 tendons)
removed: bones, joints and joint couplings only. It is the fallback when the
importer cannot take the full model. In it, joint ranges beyond +-3.1415 rad
are clamped to that (``shoulder_elv_r``, [0, 3.142]): PhysX refuses a
spherical-joint limit outside [-pi, pi] and the joint then cannot move.

Usage::

    python export_myoarm.py <out-dir>   # writes myoarm_r.xml, myoarm_r_skeletal.xml, assets/, dup/
"""

from __future__ import annotations

import hashlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import myo_sim
import numpy as np

PHYSX_PI = 3.1415  # PhysX rejects spherical-joint limits beyond +-pi and then locks the joint
SCENE_MESHES = ("meshscene", "logo")  # decorative MuJoCo .msh backdrop and logo
TOL = 1e-6  # MjSpec.to_xml rounds to about six significant digits
GEOM_TYPES = {
    0: "plane",
    2: "sphere",
    3: "capsule",
    4: "ellipsoid",
    5: "cylinder",
    6: "box",
    7: "mesh",
}
JOINT_TYPES = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
SIZE_LEN = {"plane": 3, "sphere": 1, "capsule": 2, "ellipsoid": 3, "cylinder": 2, "box": 3}
CHECK = [
    "body_pos",
    "body_quat",
    "body_mass",
    "body_inertia",
    "body_ipos",
    "body_iquat",
    "jnt_range",
    "jnt_axis",
    "jnt_pos",
    "jnt_type",
    "jnt_limited",
    "dof_damping",
    "dof_armature",
    "geom_contype",
    "geom_conaffinity",
    "geom_size",
    "geom_type",
    "geom_pos",
    "geom_quat",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_trnid",
    "tendon_lengthspring",
    "eq_data",
    "eq_type",
    "eq_obj1id",
    "eq_obj2id",
    "qpos0",
]


def _fmt(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _flatten_frames(parent: ET.Element) -> int:
    """Replace every ``<frame>`` under ``parent`` by its children, moved into the frame's parent.

    Each child's ``pos`` and ``quat`` are composed with the frame's. Returns the
    number of frames removed. Orientation must be given as ``quat`` (what
    ``MjSpec.to_xml`` writes); anything else raises.
    """
    removed = 0
    for child in list(parent):
        removed += _flatten_frames(child)
    for frame in [c for c in list(parent) if c.tag == "frame"]:
        if any(k in frame.attrib for k in ("euler", "axisangle", "xyaxes", "zaxis")):
            raise ValueError("frame orientation other than quat")
        fp = np.array([float(v) for v in frame.get("pos", "0 0 0").split()])
        fq = np.array([float(v) for v in frame.get("quat", "1 0 0 0").split()])
        fq = fq / np.linalg.norm(fq)
        rot = np.array(
            [
                [
                    1 - 2 * (fq[2] ** 2 + fq[3] ** 2),
                    2 * (fq[1] * fq[2] - fq[0] * fq[3]),
                    2 * (fq[1] * fq[3] + fq[0] * fq[2]),
                ],
                [
                    2 * (fq[1] * fq[2] + fq[0] * fq[3]),
                    1 - 2 * (fq[1] ** 2 + fq[3] ** 2),
                    2 * (fq[2] * fq[3] - fq[0] * fq[1]),
                ],
                [
                    2 * (fq[1] * fq[3] - fq[0] * fq[2]),
                    2 * (fq[2] * fq[3] + fq[0] * fq[1]),
                    1 - 2 * (fq[1] ** 2 + fq[2] ** 2),
                ],
            ]
        )
        position = list(parent).index(frame)
        parent.remove(frame)
        for offset, child in enumerate(list(frame)):
            if any(k in child.attrib for k in ("euler", "axisangle", "xyaxes", "zaxis", "fromto")):
                raise ValueError(f"cannot move {child.tag} {child.get('name')} out of a frame")
            cp = np.array([float(v) for v in child.get("pos", "0 0 0").split()])
            cq = np.array([float(v) for v in child.get("quat", "1 0 0 0").split()])
            child.set("pos", _fmt(fp + rot @ cp))
            child.set("quat", _fmt(_quat_mul(fq, cq)))
            if frame.get("childclass") and child.tag == "body" and not child.get("childclass"):
                child.set("childclass", frame.get("childclass"))
            parent.insert(position + offset, child)
        removed += 1
    return removed


def export(out_dir: Path) -> Path:
    """Write the standalone MJCF and return its path; raise if it reloads differently."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = myo_sim.load_spec(
        "myoarm_r", build_kwargs={"postures": True} if myo_sim.list_postures("myoarm_r") else None
    )
    for geom in [g for g in spec.geoms if g.meshname in SCENE_MESHES]:
        spec.delete(geom)
    for mesh in [x for x in spec.meshes if x.name in SCENE_MESHES]:
        spec.delete(mesh)
    m = spec.compile()
    assets = out_dir / "assets"
    if not assets.exists():
        assets.symlink_to(Path(spec.meshdir))
    lines = spec.to_xml().split("\n")
    nested = [i for i, line in enumerate(lines) if line.strip() == "<default>"][1:]
    for i in nested:
        lines[i] = lines[i].replace("<default>", '<default class="myoarm_main">')
    root = ET.fromstring("\n".join(lines))
    frames = _flatten_frames(root.find("worldbody"))
    compiler = root.find("compiler")
    compiler.set("meshdir", "assets")
    compiler.set("texturedir", "assets")
    seen: set[str] = set()
    for mesh in root.find("asset").iter("mesh"):
        file = mesh.get("file")
        if file in seen:  # second reference to one file: give it its own copy
            copy = out_dir / "dup" / f"{mesh.get('name')}{Path(file).suffix}"
            copy.parent.mkdir(exist_ok=True)
            copy.write_bytes((assets / file).read_bytes())
            mesh.set("file", f"../dup/{copy.name}")
        seen.add(file)
    geoms = list(root.find("worldbody").iter("geom"))
    joints = list(root.find("worldbody").iter("joint"))
    assert len(geoms) == m.ngeom and len(joints) == m.njnt, (len(geoms), len(joints))
    for i, g in enumerate(geoms):
        kind = GEOM_TYPES[int(m.geom_type[i])]
        g.set("type", kind)
        g.set("contype", str(int(m.geom_contype[i])))
        g.set("conaffinity", str(int(m.geom_conaffinity[i])))
        if kind != "mesh":
            g.attrib.pop("fromto", None)
            g.set("size", _fmt(m.geom_size[i][: SIZE_LEN[kind]]))
            g.set("pos", _fmt(m.geom_pos[i]))
            g.set("quat", _fmt(m.geom_quat[i]))
    bodies = list(root.find("worldbody").iter("body"))
    assert len(bodies) == m.nbody - 1
    for b, body in enumerate(bodies, start=1):
        if m.body_mass[b] <= 0:
            continue
        inertial = body.find("inertial")
        if inertial is None:
            inertial = ET.Element("inertial")
            body.insert(0, inertial)
        inertial.attrib.clear()
        inertial.set("pos", _fmt(m.body_ipos[b]))
        inertial.set("quat", _fmt(m.body_iquat[b]))
        inertial.set("mass", repr(float(m.body_mass[b])))
        inertial.set("diaginertia", _fmt(m.body_inertia[b]))
    for i, j in enumerate(joints):
        j.set("type", JOINT_TYPES[int(m.jnt_type[i])])
        j.set("pos", _fmt(m.jnt_pos[i]))
        j.set("axis", _fmt(m.jnt_axis[i]))
        j.set("limited", "true" if m.jnt_limited[i] else "false")
        j.set("range", _fmt(m.jnt_range[i]))
        j.set("damping", repr(float(m.dof_damping[m.jnt_dofadr[i]])))
        j.set("armature", repr(float(m.dof_armature[m.jnt_dofadr[i]])))
    out = out_dir / "myoarm_r.xml"
    ET.ElementTree(root).write(out)
    m2 = mujoco.MjModel.from_xml_path(str(out))

    def compared(model, field):
        # A massless body's inertial frame has no physical meaning and moves
        # when its frame is flattened (myoarm_r_root); compare it for bodies with mass.
        value = getattr(model, field).astype(float)
        return value[m.body_mass > 0] if field in ("body_ipos", "body_iquat") else value

    bad = [
        f
        for f in CHECK
        if compared(m, f).shape != compared(m2, f).shape
        or not np.allclose(compared(m, f), compared(m2, f), rtol=0, atol=TOL)
    ]
    if bad or m.opt.timestep != m2.opt.timestep:
        raise SystemExit(
            f"exported model differs from the composed one by more than {TOL} in: {bad}"
        )
    d, d2 = mujoco.MjData(m), mujoco.MjData(m2)
    mujoco.mj_forward(m, d)
    mujoco.mj_forward(m2, d2)
    if np.abs(d.xpos - d2.xpos).max() > TOL or np.abs(d.xquat - d2.xquat).max() > TOL:
        raise SystemExit("exported model places bodies differently at the reference pose")
    skeletal = ET.fromstring(ET.tostring(root))
    for tag in ("tendon", "actuator"):
        for element in skeletal.findall(tag):
            skeletal.remove(element)
    clamped = []
    for j in skeletal.find("worldbody").iter("joint"):
        lo, hi = (float(v) for v in j.get("range").split())
        if lo < -PHYSX_PI or hi > PHYSX_PI:
            j.set("range", _fmt([max(lo, -PHYSX_PI), min(hi, PHYSX_PI)]))
            clamped.append(f"{j.get('name')} [{lo}, {hi}]")
    print("skeletal file: joint ranges clamped to +-", PHYSX_PI, ":", clamped or "none")
    ET.ElementTree(skeletal).write(out_dir / "myoarm_r_skeletal.xml")
    worst = max(float(np.abs(compared(m, f) - compared(m2, f)).max()) for f in CHECK)
    print(
        f"frames flattened: {frames}; largest difference after reload: {worst:.2e} "
        "(MjSpec.to_xml writes about six digits)"
    )
    return out


if __name__ == "__main__":
    path = export(Path(sys.argv[1]))
    print(
        f"{path} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; reloads within 1e-6 "
        f"(mujoco {mujoco.__version__})"
    )
