#!/usr/bin/env python3
"""Load the cell twin Kit extension from a clean Isaac Sim launch and use it.

Starts Isaac Sim headless with ``--ext-folder exts`` (nothing else added),
enables ``embodiededge.cell_twin`` through the extension manager, opens the
cell stage through the extension, calls its validator entry point on every
layout variant and writes what happened to a JSON file. Kit's ``print``
output does not reliably reach the log, so the JSON is the record.

Run with Isaac Sim's Python::

    OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.1/venv/bin/python \\
        isaac/scripts/cell_twin_ext_smoke.py --out reports/omniverse_twin/extension_smoke.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXT_ID = "embodiededge.cell_twin"


def _close(app, grace_s: float = 90.0) -> None:
    """Close the app; hard-exit if Kit shutdown hangs past ``grace_s``.

    Isaac Sim 6.1 headless shutdown has been seen to hang in
    ``SimulationApp.close`` after the work and the JSON record were done. The
    record is written before this runs, so the hard exit loses nothing.
    """
    timer = threading.Timer(grace_s, lambda: os._exit(0))
    timer.daemon = True
    timer.start()
    app.close()


def main() -> int:
    """Launch, enable, validate, record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    record: dict = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "board": "rtx-5090-workstation",
        "launch": {"headless": True, "extra_args": ["--ext-folder", "exts"]},
    }

    t0 = time.perf_counter()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "extra_args": ["--ext-folder", str(REPO / "exts")]})
    record["app_start_s"] = round(time.perf_counter() - t0, 3)
    try:
        import omni.kit.app

        kit = omni.kit.app.get_app()
        mgr = kit.get_extension_manager()
        record["kit_version"] = kit.get_build_version()
        record["isaacsim_version"] = (
            (Path(__import__("isaacsim").__file__).parent / "VERSION").read_text().strip()
        )
        try:
            from importlib.metadata import version

            record["warp_pip_version"] = version("warp-lang")
        except Exception:
            record["warp_pip_version"] = None
        # Kit loads its own Warp from the omni.warp.core extension.
        record["warp_loaded_version"] = getattr(sys.modules.get("warp"), "__version__", None)
        record["ext_found_before_enable"] = any(e["name"] == EXT_ID for e in mgr.get_extensions())
        record["ext_enabled_before"] = mgr.is_extension_enabled(EXT_ID)
        t1 = time.perf_counter()
        ok = mgr.set_extension_enabled_immediate(EXT_ID, True)
        record["enable_returned"] = bool(ok)
        record["enable_s"] = round(time.perf_counter() - t1, 3)
        record["ext_enabled_after"] = mgr.is_extension_enabled(EXT_ID)
        for _ in range(5):
            app.update()

        from embodiededge.cell_twin import get_instance, twin

        inst = get_instance()
        record["instance_running"] = inst is not None
        record["ui_window_built"] = bool(inst and inst.ui_built)
        record["ui_error"] = inst.ui_error if inst else None
        t1 = time.perf_counter()
        record["open_cell_returned"] = inst.open_cell()
        for _ in range(3):
            app.update()
        record["open_cell_s"] = round(time.perf_counter() - t1, 3)
        layouts = inst.layouts()
        record["layout_variants"] = len(layouts)
        results = []
        t1 = time.perf_counter()
        for i, name in enumerate(layouts):
            lighting = twin.LIGHTING_VARIANTS[i % len(twin.LIGHTING_VARIANTS)]
            res = inst.validate(name, lighting)
            results.append(
                {
                    "layout": name,
                    "lighting": lighting,
                    "passed": res["passed"],
                    "failed_checks": [k for k, c in res["checks"].items() if not c["passed"]],
                }
            )
        record["validate_all_s"] = round(time.perf_counter() - t1, 3)
        record["passed"] = sum(r["passed"] for r in results)
        record["results"] = results
    except Exception:
        record["error"] = traceback.format_exc()
    finally:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1) + "\n")
        _close(app)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
