"""Replay the recorded MyoArm motion on the imported USD in Isaac Sim 5.1 (PhysX).

Two passes over the motion recorded by ``record_motion.py``:

``kinematic``
    Gravity off. For every recorded frame the 38 joint angles are written to
    the articulation, the link poses are recomputed by PhysX
    (``update_articulations_kinematic``) and every link's position and
    orientation are saved. Comparing them with MuJoCo's body poses for the
    same angles tests the conversion: geometry, joint frames and axes.

``driven``
    Gravity on, physics at MuJoCo's 2 ms step. Every joint gets a PD drive
    with the gains in ``gains.json`` (written by ``mujoco_pd.py`` so both
    simulators use the same numbers); the target is the recorded angle,
    interpolated linearly to each step. Joint angles are saved every 10 ms.
    The importer writes every drive with ``maxForce`` 0, which allows no
    torque, so the drive limit is raised to 1e4 N m first (the imported
    values are recorded).

``probes``
    Gravity off. Each of the 38 joints alone at half its larger limit, all
    others at zero, link poses saved. A joint that matches here but not in
    the kinematic pass is wrong only in combination with others.

Writes ``<out>.npz`` with the DOF names, link names, link poses (kinematic)
and tracked joint angles (driven), plus timings.

Usage::

    ~/isaacsim/python.sh isaac_playback.py <myoarm_r.usd> <motion.npz> <gains.json> \
        <out.npz> [pd|passive]

``passive`` replaces the PD gains with the joints' own damping and no
stiffness: a check of whether the converted model is stable on its own.
"""

import json
import sys
import time

import numpy as np
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

PROBE_FRACTION = 0.5  # single-axis probe: half of the larger joint limit
MAX_EFFORT = 1.0e4  # N m; the importer writes drive maxForce 0, which allows no drive torque

usd, motion_path, gains_path, out_path = sys.argv[1:5]
DRIVE_MODE = sys.argv[5] if len(sys.argv) > 5 else "pd"  # "passive": kp 0, kd = joint damping only
motion = np.load(motion_path)
gains = json.loads(open(gains_path).read())
t_load = time.perf_counter()
omni.usd.get_context().open_stage(usd)
for _ in range(5):
    app.update()
stage_load_s = time.perf_counter() - t_load
stage = omni.usd.get_context().get_stage()
root = next(
    str(p.GetPath())
    for p in stage.Traverse()
    if p.HasAPI(UsdPhysics.ArticulationRootAPI) and "Full_Body" in str(p.GetPath())
)

world = World(physics_dt=0.002, rendering_dt=0.01, stage_units_in_meters=1.0)
art = SingleArticulation(root)
world.reset()
art.initialize()
view = art._articulation_view._physics_view
sim_view = world.physics_sim_view
dofs = list(art.dof_names)
links = list(art._articulation_view.body_names)
mj_joints = [str(j) for j in motion["joints"]]
order = [mj_joints.index(d) for d in dofs]  # MuJoCo column for each PhysX DOF
qpos = motion["qpos"][:, order]
t_rec = motion["t"]

# kinematic pass
physics = world.get_physics_context()
physics.set_gravity(0.0)
poses = np.zeros((len(t_rec), len(links), 7))
t0 = time.perf_counter()
for k in range(len(t_rec)):
    art.set_joint_positions(qpos[k])
    art.set_joint_velocities(np.zeros(len(dofs)))
    sim_view.update_articulations_kinematic()
    poses[k] = np.asarray(view.get_link_transforms()).reshape(len(links), 7)
kinematic_s = time.perf_counter() - t0

# single-axis probes: each DOF alone at PROBE_FRACTION of its limit, others at zero
lower, upper = (np.asarray(x).reshape(-1) for x in art._articulation_view.get_dof_limits()[0].T)
probe_q = np.zeros((len(dofs), len(dofs)))
for j in range(len(dofs)):
    probe_q[j, j] = PROBE_FRACTION * (upper[j] if abs(upper[j]) >= abs(lower[j]) else lower[j])
probe_poses = np.zeros((len(dofs), len(links), 7))
for j in range(len(dofs)):
    art.set_joint_positions(probe_q[j])
    sim_view.update_articulations_kinematic()
    probe_poses[j] = np.asarray(view.get_link_transforms()).reshape(len(links), 7)

# driven pass
physics.set_gravity(-9.81)
gravity_driven = physics.get_gravity()
kp = np.array([gains["kp"][d] for d in dofs])
kd = np.array([gains["kd_total"][d] for d in dofs])
if DRIVE_MODE == "passive":
    kp = np.zeros(len(dofs))
    kd = np.array([gains["passive_damping"][d] for d in dofs])
art._articulation_view.set_gains(kps=kp[None], kds=kd[None])
max_effort_imported = np.asarray(art._articulation_view.get_max_efforts()).reshape(-1).tolist()
art._articulation_view.set_max_efforts(np.full((1, len(dofs)), MAX_EFFORT))
art.set_joint_positions(qpos[0])
art.set_joint_velocities(np.zeros(len(dofs)))
dt, every = 0.002, 5
steps = (len(t_rec) - 1) * every
tracked = [art.get_joint_positions().copy()]
t0 = time.perf_counter()
for s in range(1, steps + 1):
    target = np.array([np.interp(s * dt, t_rec, qpos[:, j]) for j in range(len(dofs))])
    art._articulation_view.set_joint_position_targets(target[None])
    world.step(render=False)
    if s % every == 0:
        tracked.append(art.get_joint_positions().copy())
driven_s = time.perf_counter() - t0

np.savez(
    out_path,
    dofs=np.array(dofs),
    links=np.array(links),
    poses=poses,
    tracked=np.array(tracked),
    probe_q=probe_q,
    probe_poses=probe_poses,
    t=t_rec,
    meta=json.dumps(
        {
            "drive_mode": DRIVE_MODE,
            "max_effort_imported": max_effort_imported,
            "max_effort_used": MAX_EFFORT,
            "stage_load_s": stage_load_s,
            "kinematic_s": kinematic_s,
            "driven_s": driven_s,
            "physics_dt": dt,
            "frames": len(t_rec),
            "articulation_root": root,
            "gravity_driven": str(gravity_driven),
            "gains_read_back_kp": art._articulation_view.get_gains()[0].tolist(),
        }
    ),
)
app.close()
