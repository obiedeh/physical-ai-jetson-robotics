#!/usr/bin/env python3
"""Measure the Synria cell twin inside Isaac Sim.

One headless Isaac Sim process:

1. Stage load time: opens ``cell.usda`` through the USD context ``--repeats``
   times; the first open is the cold one for this process. Each sample is the
   ``open_stage`` call plus the app updates until the loading status reports
   nothing pending, then one more update so the first frame is in.
2. One rendered PNG per layout variant (studio lighting, front camera) and
   one per extra lighting variant (layout_001), written to ``--render-dir``
   with their sha256 in the JSON. Each image is checked automatically: the
   cup's projected position must show cup-blue pixels, and the cup position
   of a different layout (control) must not, so a stale frame is caught.
3. Validator in Kit: every layout variant through the same validator the
   panel uses.
4. PhysX cross-check of the t = 0 state: per layout, plays the timeline for
   ``--physics-frames`` app updates, counts the physics steps taken, and
   reads each prop's and two robot links' rigid-body positions back from
   PhysX. An interpenetrating pair is pushed apart in the first steps, so
   large displacement flags a bad start state.

Run with Isaac Sim's Python::

    OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.1/venv/bin/python \\
        isaac/scripts/cell_twin_measure.py \\
        --out reports/omniverse_twin/isaac_measure.json \\
        --render-dir /mnt/backup/omniverse_twin/renders
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "exts" / "embodiededge.cell_twin"))
CELL = REPO / "isaac" / "usd" / "scenes" / "synria_cell_twin" / "cell.usda"
TRACKED_LINKS = ("base_link", "left_gripper")
CAMERA = "/World/Cameras/Front"
#: Cup mid-height above its origin (dice_cup.usda extent is 0 to 0.04 m).
CUP_MID_Z = 0.02
#: Half size, in pixels, of the box sampled around the projected cup.
CUP_BOX = 4


def _gpu() -> dict:
    """Return the GPU name and driver from nvidia-smi."""
    try:
        line = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[0]
        )
        name, driver = (v.strip() for v in line.split(","))
        return {"name": name, "driver": driver}
    except Exception as exc:  # recorded, not fatal
        return {"error": repr(exc)}


def _warp_version() -> str | None:
    """Return the pip-installed warp-lang version without importing it, or None."""
    try:
        from importlib.metadata import version

        return version("warp-lang")
    except Exception:
        return None


def _sha256(path: Path) -> str:
    """Return the file's sha256 hex digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    """Run the four measurements and write one JSON record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--render-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--physics-frames", type=int, default=30)
    parser.add_argument("--resolution", type=int, nargs=2, default=(640, 360))
    parser.add_argument("--rt-subframes", type=int, default=16)
    args = parser.parse_args()
    out = args.out.resolve()
    render_dir = args.render_dir.resolve()
    render_dir.mkdir(parents=True, exist_ok=True)

    record: dict = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "board": "rtx-5090-workstation",
        "gpu": _gpu(),
        "cell": "isaac/usd/scenes/synria_cell_twin/cell.usda",
        "settings": {
            "repeats": args.repeats,
            "physics_frames": args.physics_frames,
            "resolution": list(args.resolution),
            "rt_subframes": args.rt_subframes,
        },
    }

    t0 = time.perf_counter()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {"headless": True, "width": args.resolution[0], "height": args.resolution[1]}
    )
    record["app_start_s"] = round(time.perf_counter() - t0, 3)

    def write() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1) + "\n")

    try:
        import omni.kit.app
        import omni.physx
        import omni.timeline
        import omni.usd
        from embodiededge.cell_twin import twin
        from pxr import Usd

        kit = omni.kit.app.get_app()
        record["versions"] = {
            "isaacsim": (Path(__import__("isaacsim").__file__).parent / "VERSION")
            .read_text()
            .strip(),
            "kit": kit.get_build_version(),
            "usd": ".".join(map(str, Usd.GetVersion())),
            "python": sys.version.split()[0],
            "warp_pip": _warp_version(),
            # Kit loads its own Warp from the omni.warp.core extension.
            "warp_loaded": getattr(sys.modules.get("warp"), "__version__", None),
        }
        ctx = omni.usd.get_context()

        # 1. Stage load time ------------------------------------------------
        loads = []
        for i in range(args.repeats):
            if i:
                ctx.close_stage()
                for _ in range(3):
                    app.update()
            t1 = time.perf_counter()
            ok = ctx.open_stage(str(CELL))
            t_open = time.perf_counter() - t1
            updates = 0
            while True:
                app.update()
                updates += 1
                _, loaded, total = ctx.get_stage_loading_status()
                if total == 0 or loaded >= total or updates > 600:
                    break
            loads.append(
                {
                    "open_ok": bool(ok),
                    "open_stage_s": round(t_open, 4),
                    "to_first_frame_s": round(time.perf_counter() - t1, 4),
                    "updates": updates,
                }
            )
        record["stage_load"] = loads
        write()

        stage = ctx.get_stage()
        layouts = twin.variant_names(stage, twin.PROPS_PATH, twin.LAYOUT_VARIANT_SET)
        record["layout_variants"] = len(layouts)

        # 2. Renders -------------------------------------------------------
        # Rendered before any simulation: once the timeline has played, PhysX
        # owns the rigid-body poses in Fabric and later variant switches no
        # longer reach the renderer (seen in a first run, where every image
        # after the first showed the same prop positions).
        import numpy as np
        import omni.replicator.core as rep
        from PIL import Image
        from pxr import Gf, UsdGeom

        cam = UsdGeom.Camera(stage.GetPrimAtPath(CAMERA))
        width, height = args.resolution

        def cup_pixel(layout: str) -> tuple[int, int]:
            """Project the cup's mid-height for ``layout`` into the image."""
            twin.select_variants(stage, layout)
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            p = cache.GetLocalToWorldTransform(
                stage.GetPrimAtPath(twin.PROPS_PATH + "/Cup")
            ).ExtractTranslation()
            p = p + Gf.Vec3d(0, 0, CUP_MID_Z)
            frustum = cam.GetCamera(Usd.TimeCode.Default()).frustum
            ndc = frustum.ComputeProjectionMatrix().Transform(
                frustum.ComputeViewMatrix().Transform(p)
            )
            return round((ndc[0] + 1) / 2 * width), round((1 - ndc[1]) / 2 * height)

        def blue_fraction(img, xy: tuple[int, int]) -> float:
            """Fraction of cup-blue pixels in a small box around ``xy``."""
            x, y = xy
            box = img[
                max(0, y - CUP_BOX) : y + CUP_BOX + 1, max(0, x - CUP_BOX) : x + CUP_BOX + 1, :3
            ].astype(int)
            if box.size == 0:
                return 0.0
            blue = (box[..., 2] - box[..., 0] > 40) & (box[..., 2] > box[..., 1])
            return round(float(blue.mean()), 3)

        rp = rep.create.render_product(CAMERA, (width, height))
        annot = rep.AnnotatorRegistry.get_annotator("rgb")
        annot.attach(rp)
        shots = []
        jobs = [(n, twin.LIGHTING_VARIANTS[0]) for n in layouts] + [
            (layouts[1], light) for light in twin.LIGHTING_VARIANTS[1:]
        ]
        t1 = time.perf_counter()
        for name, light in jobs:
            # Control: the cup position of a different layout, which must not be blue.
            other = layouts[(layouts.index(name) + 1) % len(layouts)]
            xy_other = cup_pixel(other)
            xy = cup_pixel(name)
            twin.select_variants(stage, name, light)
            for _ in range(2):
                app.update()
            rep.orchestrator.step(rt_subframes=args.rt_subframes)
            data = np.asarray(annot.get_data())
            fname = f"{name}_{light}.png"
            path = render_dir / fname
            Image.fromarray(data[..., :3].astype(np.uint8)).save(path)
            shots.append(
                {
                    "file": fname,
                    "layout": name,
                    "lighting": light,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                    "mean_rgb": round(float(data[..., :3].mean()), 2),
                    "cup_px": list(xy),
                    "cup_blue_frac": blue_fraction(data, xy),
                    "control_layout": other,
                    "control_blue_frac": blue_fraction(data, xy_other),
                }
            )
        record["renders"] = shots
        record["render_s"] = round(time.perf_counter() - t1, 2)
        record["render_dir"] = "/mnt/backup/omniverse_twin/renders"
        record["renders_cup_found"] = sum(r["cup_blue_frac"] >= 0.3 for r in shots)
        record["renders_control_clear"] = sum(r["control_blue_frac"] < 0.3 for r in shots)
        annot.detach()
        rp.destroy()
        for _ in range(2):
            app.update()
        write()

        # 3 and 4. Validator and PhysX cross-check -------------------------
        timeline = omni.timeline.get_timeline_interface()
        timeline.set_start_time(0.0)
        timeline.set_end_time(
            1000.0
        )  # the cell has no time samples; without a range the clock stays at 0
        physx = omni.physx.get_physx_interface()
        steps = {"n": 0, "dt": 0.0}

        def on_step(dt: float) -> None:
            steps["n"] += 1
            steps["dt"] += dt

        step_sub = physx.subscribe_physics_step_events(on_step)
        bodies = [f"{twin.PROPS_PATH}/{n}" for n in twin.PROP_ORDER] + [
            f"{twin.ROBOT_PATH}/{n}" for n in TRACKED_LINKS
        ]
        rows = []
        for name in layouts:
            twin.select_variants(stage, name, twin.LIGHTING_VARIANTS[0])
            app.update()
            res = twin.validate_stage(stage, name)
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            start = {
                b: tuple(
                    cache.GetLocalToWorldTransform(stage.GetPrimAtPath(b)).ExtractTranslation()
                )
                for b in bodies
            }
            steps.update(n=0, dt=0.0)
            timeline.play()
            for _ in range(args.physics_frames):
                app.update()
            disp = {}
            for b in bodies:
                tf = physx.get_rigidbody_transformation(b)
                if tf and tf.get("ret_val"):
                    p = tf["position"]
                    disp[b.rsplit("/", 1)[-1]] = round(
                        sum((float(p[k]) - start[b][k]) ** 2 for k in range(3)) ** 0.5 * 1000, 3
                    )
                else:
                    disp[b.rsplit("/", 1)[-1]] = None
            timeline.stop()
            app.update()
            rows.append(
                {
                    "layout": name,
                    "validator_passed": res["passed"],
                    "failed_checks": [k for k, c in res["checks"].items() if not c["passed"]],
                    "physics_steps": steps["n"],
                    "simulated_s": round(steps["dt"], 4),
                    "displacement_mm": disp,
                }
            )
        step_sub = None  # noqa: F841  (drop the subscription)

        # Control for the layout_applied check. Replicator's step plays and
        # stops the timeline, and PhysX then writes each prop pose back to
        # the edit target (the root layer) as a local opinion that hides
        # every later variant. Reproduce that opinion by hand, switch the
        # variant without clearing it and confirm the validator reports it.
        twin.select_variants(stage, layouts[0])
        cup = stage.GetPrimAtPath(twin.PROPS_PATH + "/Cup")
        with Usd.EditContext(stage, stage.GetRootLayer()):
            cup.GetAttribute("xformOp:translate").Set(cup.GetAttribute("xformOp:translate").Get())
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stage.GetPrimAtPath(twin.PROPS_PATH).GetVariantSet(
                twin.LAYOUT_VARIANT_SET
            ).SetVariantSelection(layouts[1])
        control = twin.validate_stage(stage, layouts[1])
        cleared = twin.clear_pose_overrides(stage)
        after = twin.validate_stage(stage, layouts[1])
        record["stale_override_control"] = {
            "layout_applied_passed_with_override": control["checks"]["layout_applied"]["passed"],
            "detail": control["checks"]["layout_applied"]["detail"],
            "cleared": cleared,
            "layout_applied_passed_after_clear": after["checks"]["layout_applied"]["passed"],
        }
        record["layouts"] = rows
        record["validator_passed"] = sum(r["validator_passed"] for r in rows)
        record["min_physics_steps"] = min(r["physics_steps"] for r in rows)
        prop_disp = [
            v
            for r in rows
            for k, v in r["displacement_mm"].items()
            if k in twin.PROP_ORDER and v is not None
        ]
        record["max_prop_displacement_mm"] = max(prop_disp) if prop_disp else None
        record["prop_displacements_read"] = len(prop_disp)
    except Exception:
        record["error"] = traceback.format_exc()
    finally:
        write()
        try:
            omni.usd.get_context().close_stage()
        except Exception:
            pass
        _close(app)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
