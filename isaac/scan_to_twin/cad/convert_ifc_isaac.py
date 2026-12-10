#!/usr/bin/env python3
"""Convert an IFC (or other CAD) file to USD with the HOOPS converter shipped in Isaac Sim.

Runs the converter's core API (``omni.kit.converter.hoops_core``) inside a headless Isaac Sim
process, the same call the File > Import menu makes, with options set for simulation:
metres per unit 1.0, Z up, IFC metadata kept (so each prim can be traced to its IFC
GlobalId), preview-surface materials. Writes the USD and ``convert.json`` with the options,
the wall time, the converter status and the output's hash.

Run with Isaac Sim 6.2's Python::

    OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.2/venv/bin/python \\
        isaac/scan_to_twin/cad/convert_ifc_isaac.py \\
        --input /mnt/backup/scan_to_twin/cad/src/Building-Architecture.ifc \\
        --output /mnt/backup/scan_to_twin/cad/converted/building_architecture.usd
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

#: Converter options, by the names its option parser reads (hoops_core impl/options.py).
OPTIONS = {
    "sceneOpMetersPerUnit": 1.0,  # scene optimizer rescales to metres
    "sceneOpUpAxis": 2,  # 0 file default, 1 Y up, 2 Z up
    "convertMetadata": True,  # keeps IFC attributes, including GlobalId, on the prims
}


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Run one conversion and write its record."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("omni.kit.converter.hoops_core", True)
    for _ in range(5):
        app.update()
    from omni.kit.converter.common import dict_to_args
    from omni.kit.converter.hoops_core import get_instance

    args.output.parent.mkdir(parents=True, exist_ok=True)
    file_format_args = dict_to_args(OPTIONS)
    ext_id = manager.get_enabled_extension_id("omni.kit.converter.hoops_core")

    async def run() -> tuple[int, str]:
        _, status = await get_instance().create_converter_task(
            str(args.input), str(args.output), file_format_args
        )
        return int(status.error_code), str(status.error_msg)

    t0 = time.perf_counter()
    loop = asyncio.get_event_loop()
    task = loop.create_task(run())
    while not task.done():
        app.update()
    code, msg = task.result()
    wall = time.perf_counter() - t0

    rec = {
        "schema": "cad-convert-v1",
        "board": "rtx-5090-workstation",
        "converted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "converter": ext_id,
        "input": {"file": args.input.name, "sha256": sha256(args.input)},
        "options": OPTIONS,
        "file_format_args": file_format_args,
        "error_code": code,
        "error_msg": msg,
        "wall_s": round(wall, 3),
        "output": {"file": args.output.name, "sha256": sha256(args.output)}
        if args.output.exists()
        else None,
    }
    (args.output.parent / "convert.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=1))
    app.close()


if __name__ == "__main__":
    main()
