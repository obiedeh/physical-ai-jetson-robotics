"""Convert the MyoArm MJCF to USD with Isaac Sim's MJCF importer and list what came through.

Runs headless in Isaac Sim 5.1 (``~/isaacsim/python.sh``) with the bundled
``isaacsim.asset.importer.mjcf`` (2.5.13): fixed base, inertia tensors from
the MJCF, self-collision off. Times the conversion, opens the result and
counts prims by type and applied schema, so the report can say what
converted and what did not. Writes ``<out-dir>/myoarm_r.usd`` and
``<out-dir>/inventory.json``.

Usage::

    ~/isaacsim/python.sh import_mjcf.py <myoarm_r.xml> <out-dir>
"""

import collections
import json
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.kit.app  # noqa: E402
import omni.kit.commands  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
    "isaacsim.asset.importer.mjcf", True
)

from pxr import Usd  # noqa: E402

JOINT_TYPES = (
    "PhysicsRevoluteJoint",
    "PhysicsPrismaticJoint",
    "PhysicsSphericalJoint",
    "PhysicsFixedJoint",
    "PhysicsJoint",
    "PhysicsD6Joint",
)

mjcf, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
usd_path = out_dir / "myoarm_r.usd"
_, cfg = omni.kit.commands.execute("MJCFCreateImportConfig")
cfg.set_fix_base(True)
cfg.set_make_default_prim(True)
cfg.set_import_inertia_tensor(True)
cfg.set_self_collision(False)
t0 = time.perf_counter()
omni.kit.commands.execute(
    "MJCFCreateAsset",
    mjcf_path=str(mjcf),
    import_config=cfg,
    prim_path="/myoarm_r",
    dest_path=str(usd_path),
)
convert_s = time.perf_counter() - t0
t0 = time.perf_counter()
stage = Usd.Stage.Open(str(usd_path))
open_s = time.perf_counter() - t0
types, schemas = collections.Counter(), collections.Counter()
joints = collections.defaultdict(list)
for prim in stage.Traverse():
    types[prim.GetTypeName() or "(untyped)"] += 1
    for s in prim.GetAppliedSchemas():
        schemas[s] += 1
    if prim.GetTypeName() in JOINT_TYPES:
        joints[prim.GetTypeName()].append(prim.GetName())
inv = {
    "usd": usd_path.name,
    "importer": "isaacsim.asset.importer.mjcf 2.5.13 (Isaac Sim 5.1)",
    "convert_s": convert_s,
    "open_s": open_s,
    "prim_types": dict(types),
    "applied_schemas": dict(schemas),
    "joints": dict(joints),
}
(out_dir / "inventory.json").write_text(json.dumps(inv, indent=1))
print(json.dumps({k: inv[k] for k in ("convert_s", "open_s", "prim_types")}, indent=1))
print("schemas:", dict(schemas))
print("joints:", {k: len(v) for k, v in joints.items()})
app.close()
