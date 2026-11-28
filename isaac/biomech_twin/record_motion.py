"""Record a MyoArm motion in MuJoCo: the reference the Omniverse copy must replay.

Drives the 63 muscles of MyoSuite's MyoArm (``myoarm_r``, exported to a
standalone MJCF by ``export_myoarm.py``) with smooth, seeded excitations,
steps MuJoCo at the model's own 2 ms timestep, and saves every fifth step
(100 Hz): time, joint angles (qpos, radian), and the world position and
orientation of every body. The excitation is ``0.5 * a * (1 + sin(2 pi f t +
phi))`` per muscle with ``a`` in [0.1, 0.6], ``f`` in [0.2, 0.8] Hz and a
random phase, all drawn from ``--seed``. The elbow flexors (BIClong,
BICshort, BRA, BRD) instead get ``a`` in [0.8, 1.0], one shared frequency and
phase, and the triceps (TRIlong, TRIlat, TRImed) run in antiphase: with the
uniform draw alone the elbow stays at its extension limit all recording.

Usage::

    python record_motion.py <myoarm_r.xml> <out.npz> [--seconds 6] [--seed 0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

FLEXORS = ("BIClong", "BICshort", "BRA", "BRD")
EXTENSORS = ("TRIlong", "TRIlat", "TRImed")


def record(xml: Path, seconds: float, seed: int, every: int = 5) -> dict:
    """Simulate and return the recorded arrays and their metadata."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    amp = rng.uniform(0.1, 0.6, m.nu)
    freq = rng.uniform(0.2, 0.8, m.nu)
    phase = rng.uniform(0, 2 * np.pi, m.nu)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    flex = [names.index(n) for n in FLEXORS]
    ext = [names.index(n) for n in EXTENSORS]
    amp[flex] = rng.uniform(0.8, 1.0, len(flex))
    freq[flex + ext] = freq[flex[0]]
    phase[flex] = phase[flex[0]]
    phase[ext] = phase[flex[0]] + np.pi
    steps = int(round(seconds / m.opt.timestep))
    t, qpos, xpos, xquat = [], [], [], []
    mujoco.mj_forward(m, d)
    for k in range(steps + 1):
        if k % every == 0:
            t.append(d.time)
            qpos.append(d.qpos.copy())
            xpos.append(d.xpos.copy())
            xquat.append(d.xquat.copy())
        d.ctrl[:] = 0.5 * amp * (1 + np.sin(2 * np.pi * freq * d.time + phase))
        mujoco.mj_step(m, d)
    joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    return {
        "t": np.array(t),
        "qpos": np.array(qpos),
        "xpos": np.array(xpos),
        "xquat": np.array(xquat),
        "joints": np.array(joints),
        "bodies": np.array(bodies),
        "jnt_range": m.jnt_range.copy(),
        "meta": json.dumps(
            {
                "seed": seed,
                "seconds": seconds,
                "timestep": m.opt.timestep,
                "record_every_steps": every,
                "mujoco": mujoco.__version__,
                "mjcf_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
                "excitation": "0.5*a*(1+sin(2*pi*f*t+phi)), a~U(.1,.6), f~U(.2,.8) Hz; "
                "elbow flexors a~U(.8,1), triceps in antiphase",
            }
        ),
    }


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("xml", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rec = record(a.xml, a.seconds, a.seed)
    np.savez(a.out, **rec)
    span = rec["qpos"].max(0) - rec["qpos"].min(0)
    print(
        f"{len(rec['t'])} frames; joints moving more than 0.05 rad: "
        f"{int((span > 0.05).sum())} of {len(span)}"
    )


if __name__ == "__main__":
    main()
