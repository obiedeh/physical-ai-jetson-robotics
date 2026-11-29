#!/usr/bin/env python3
"""Generate seeded layout variants for the Synria cell twin and validate each.

Samples ``--count`` layouts (layout ``i`` uses seed ``--seed + i``), writes
them as the ``layout`` variant set in
``isaac/usd/scenes/synria_cell_twin/layouts.usda``, then opens the root
``cell.usda``, selects every variant in turn and runs the validator from
``exts/embodiededge.cell_twin`` on it. Results go to a JSON file.

Needs ``pxr``: plain ``usd-core`` works, so does Isaac Sim's Python. Run
``cell_twin_build.py`` first. Example::

    python isaac/scripts/cell_twin_layouts.py --count 50 --seed 2026 \\
        --out reports/omniverse_twin/layouts_usdcore.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "exts" / "embodiededge.cell_twin"))

from embodiededge.cell_twin import twin  # noqa: E402

CELL_DIR = REPO / "isaac" / "usd" / "scenes" / "synria_cell_twin"


def main() -> int:
    """Write the layouts layer, validate every layout and record the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True, help="JSON results path")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="validate the existing layouts.usda without rewriting it",
    )
    args = parser.parse_args()

    from pxr import Usd

    layouts = twin.sample_layouts(args.count, args.seed)
    if not args.no_write:
        twin.write_layouts_layer(layouts, CELL_DIR / "layouts.usda")

    t0 = time.perf_counter()
    stage = Usd.Stage.Open(str(CELL_DIR / "cell.usda"))
    open_s = time.perf_counter() - t0

    results = []
    t0 = time.perf_counter()
    for layout in layouts:
        twin.select_variants(stage, layout.name)
        res = twin.validate_stage(stage, layout.name)
        res["seed"] = layout.seed
        res["sampling_attempts"] = layout.attempts
        res["poses"] = {k: vars(v) for k, v in layout.props.items()}
        results.append(res)
    validate_s = time.perf_counter() - t0

    failures = {
        r["layout"]: [k for k, c in r["checks"].items() if not c["passed"]]
        for r in results
        if not r["passed"]
    }
    per_check = {
        name: sum(r["checks"][name]["passed"] for r in results) for name in twin.CHECK_NAMES
    }
    record = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "board": "rtx-5090-workstation",
        "runtime": {
            "python": platform.python_version(),
            "usd": ".".join(map(str, Usd.GetVersion())),
        },
        "cell": "isaac/usd/scenes/synria_cell_twin/cell.usda",
        "base_seed": args.seed,
        "count": len(layouts),
        "passed": sum(r["passed"] for r in results),
        "passed_per_check": per_check,
        "failures": failures,
        "stage_open_s": round(open_s, 4),
        "validate_all_s": round(validate_s, 4),
        "deepest_overlap_mm_max": max(
            r["checks"]["no_interpenetration_t0"]["deepest_overlap_mm"] for r in results
        ),
        "layouts": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"{record['passed']}/{record['count']} layouts passed; per check {per_check}")
    return 0 if record["passed"] == record["count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
