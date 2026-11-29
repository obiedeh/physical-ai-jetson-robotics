"""Find which layer holds the strongest opinion on a prop's pose after renders.

Probe behind ``physx_writeback_probe.json``. It opens the cell, switches the
layout variant, renders with replicator's ``orchestrator.step`` and records
the cup's ``xformOp:translate`` property stack after each step. The second
step leaves a float-precision opinion on ``cell.usda`` (the edit target),
stronger than any layout variant (``after_step2``). ``select_variants`` now
clears it, so the next switch (``sel3``) lands on the variant again; before
that fix every later layout kept the stale pose. See the README here.

Run from the repository root with Isaac Sim's Python::

    OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.1/venv/bin/python \\
        reports/omniverse_twin/physx_writeback_probe.py "$PWD"

The run hard-exits after writing the JSON instead of closing Kit.
"""

import json
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
REPO = sys.argv[1]
sys.path.insert(0, REPO + "/exts/embodiededge.cell_twin")
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from embodiededge.cell_twin import twin  # noqa: E402

out = []
ctx = omni.usd.get_context()
ctx.open_stage(REPO + "/isaac/usd/scenes/synria_cell_twin/cell.usda")
app.update()
stage = ctx.get_stage()


def attr():
    """Return the cup's translate attribute."""
    return stage.GetPrimAtPath("/World/Props/Cup").GetAttribute("xformOp:translate")


def snap(tag):
    """Record the composed value and the property stack under ``tag``."""
    out.append(
        {
            "tag": tag,
            "value": list(attr().Get()),
            "stack": [
                str(s.layer.identifier).rsplit("/", 1)[-1] + " " + str(s.path)
                for s in attr().GetPropertyStack()
            ],
            "edit_target": stage.GetEditTarget().GetLayer().identifier.rsplit("/", 1)[-1],
        }
    )


snap("open")
twin.select_variants(stage, "layout_001")
app.update()
snap("sel1")
rp = rep.create.render_product("/World/Cameras/Front", (320, 180))
snap("after_rp")
rep.orchestrator.step(rt_subframes=1)
snap("after_step")
twin.select_variants(stage, "layout_002")
app.update()
snap("sel2")
rep.orchestrator.step(rt_subframes=1)
snap("after_step2")
twin.select_variants(stage, "layout_003")
app.update()
snap("sel3")
snap("pre_play")
with open(os.path.join(REPO, "reports/omniverse_twin/physx_writeback_probe.json"), "w") as fh:
    json.dump(out, fh, indent=1)
os._exit(0)
