#!/usr/bin/env bash
# MyoArm into Omniverse, end to end: export, record, import, replay, compare.
#
#   run_all.sh <work-dir>
#
# Needs: a Python with mujoco, myo_sim and usd-core ($B2_PY, default
# /mnt/backup/biomech/venv/bin/python) and Isaac Sim 5.1 ($ISAAC_PY, default
# ~/isaacsim/python.sh). Large outputs (USD, npz) stay in <work-dir>; copy the
# small JSON records into reports/biomech_twin/ by hand.
set -euo pipefail
WORK="${1:?usage: run_all.sh <work-dir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${B2_PY:-/mnt/backup/biomech/venv/bin/python}"
ISAAC_PY="${ISAAC_PY:-$HOME/isaacsim/python.sh}"
mkdir -p "$WORK"
cd "$WORK"
"$PY" -I -W ignore "$HERE/export_myoarm.py" .
"$PY" -I "$HERE/record_motion.py" myoarm_r.xml motion_seed0.npz --seed 0
for v in "" _skeletal; do
  rm -rf "usd$v"
  "$ISAAC_PY" "$HERE/import_mjcf.py" "$PWD/myoarm_r$v.xml" "$PWD/usd$v" > "import$v.log" 2>&1
  [ -f "usd$v/myoarm_r.usd" ] && echo "imported myoarm_r$v.xml" || echo "import of myoarm_r$v.xml FAILED (see import$v.log)"
done
"$PY" -I "$HERE/audit_usd.py" myoarm_r_skeletal.xml usd_skeletal/myoarm_r.usd audit.json
"$PY" -I "$HERE/mujoco_pd.py" myoarm_r_skeletal.xml motion_seed0.npz gains.json mujoco_pd.npz
"$ISAAC_PY" "$HERE/isaac_playback.py" "$PWD/usd_skeletal/myoarm_r.usd" motion_seed0.npz gains.json isaac_playback.npz > playback.log 2>&1
"$PY" -I "$HERE/compare.py" myoarm_r_skeletal.xml motion_seed0.npz mujoco_pd.npz isaac_playback.npz gains.json results.json > compare.md
# stability check without drives, then the replay with angles mapped to PhysX coordinates
"$ISAAC_PY" "$HERE/isaac_playback.py" "$PWD/usd_skeletal/myoarm_r.usd" motion_seed0.npz gains.json isaac_passive.npz passive > playback_passive.log 2>&1
"$PY" -I "$HERE/map_motion.py" myoarm_r_skeletal.xml motion_seed0.npz motion_mapped.npz mapping_residual.json
"$ISAAC_PY" "$HERE/isaac_playback.py" "$PWD/usd_skeletal/myoarm_r.usd" motion_mapped.npz gains.json isaac_mapped.npz passive > playback_mapped.log 2>&1
"$PY" -I "$HERE/compare.py" myoarm_r_skeletal.xml motion_mapped.npz mujoco_pd.npz isaac_mapped.npz gains.json results_mapped.json > compare_mapped.md
head -9 compare.md
head -9 compare_mapped.md
# the fix: one revolute joint per hinge, then kinematic replay inside the limits and driven replay
"$PY" -I "$HERE/split_hinges.py" myoarm_r_skeletal.xml motion_seed0.npz myoarm_r_chain.xml
rm -rf usd_chain
"$ISAAC_PY" "$HERE/import_mjcf.py" "$PWD/myoarm_r_chain.xml" "$PWD/usd_chain" > import_chain.log 2>&1
"$PY" -I "$HERE/clip_motion.py" myoarm_r_skeletal.xml motion_seed0.npz motion_clipped.npz
"$ISAAC_PY" "$HERE/isaac_playback.py" "$PWD/usd_chain/myoarm_r.usd" motion_clipped.npz gains.json isaac_chain_clipped.npz passive > playback_chain_clipped.log 2>&1
"$PY" -I "$HERE/compare.py" myoarm_r_skeletal.xml motion_clipped.npz mujoco_pd.npz isaac_chain_clipped.npz gains.json results_chain_kinematic.json > compare_chain_kinematic.md
"$ISAAC_PY" "$HERE/isaac_playback.py" "$PWD/usd_chain/myoarm_r.usd" motion_seed0.npz gains.json isaac_chain_pd.npz pd > playback_chain_pd.log 2>&1
"$PY" -I "$HERE/compare.py" myoarm_r_skeletal.xml motion_seed0.npz mujoco_pd.npz isaac_chain_pd.npz gains.json results_chain_driven.json > compare_chain_driven.md
head -9 compare_chain_kinematic.md
head -9 compare_chain_driven.md
