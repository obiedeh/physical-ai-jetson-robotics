# Contributing

This repository drives real robot hardware and publishes measured results, so
changes are judged on evidence and safety first. Before changing anything,
read:

- [README](README.md): current status, measured results and corrections.
- [AGENTS.md](AGENTS.md): the engineering rules for every change, human or
  automated (status labels, evidence commit rule, safety rules, change report).
- [Architecture](docs/architecture.md): the RTX host, Orin and Thor paths and
  the hardware boundary.
- [NOT_CLAIMED](reports/NOT_CLAIMED.md): what the repository does not
  establish. A change must not imply otherwise.
- [Evidence standard](docs/evidence_standard.md): what counts as proof.

## Setup

Python 3.10, 3.11 and 3.12 are tested in CI on Ubuntu and Windows. Install the
package the way CI does:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,vision]'
```

Other extras are optional. `robot-learning` (LeRobot 0.6) needs Python 3.12 and
is a separate recording environment; see the README Setup section. Isaac
Sim and Isaac Lab, vendor ROS packages, robot geometry, GR00T checkouts,
checkpoints and TensorRT engines are external and are never installed or
vendored by this package: see [RTX setup](docs/SETUP_RTX.md),
[Jetson deployment](docs/JETSON_DEPLOYMENT.md) and the
[vendor setup path](docs/VENDOR_INTEGRATION_MAP.md#setup).

The ROS 2 packages under `ros2_ws/src/` build with ROS 2 Jazzy
([workspace README](ros2_ws/README.md)); the Orin board runtime uses ROS 2
Humble.

## Running the checks

Run the full test suite with third-party pytest plugin autoloading off, so a
sourced ROS 2 environment cannot inject its plugins (see `conftest.py`):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

Tests that need vendor assets or a newer OpenCV skip with a reason when those
are absent. Tests need no GPU, network or robot.

CI also runs these; run them before opening a pull request:

```bash
ruff check physical_ai_lab arm_control edge_ai slam agents synria_lerobot isaac/isaaclab_tasks tests scripts/check_repo_hygiene.py
mypy physical_ai_lab arm_control edge_ai slam synria_lerobot isaac/isaaclab_tasks --ignore-missing-imports
python scripts/check_repo_hygiene.py
python scripts/check_repo_hygiene.py --commits origin/main..HEAD
```

The full list of CI jobs, including the CPU acceptance job and the ROS 2
package build, is in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Simulation lane and physical lane

Results and code paths belong to one of two lanes, and the lanes never mix.

- **Simulation lane.** Isaac Sim takes, training runs and closed-loop trials.
  Every manifest, checkpoint record and trial report carries
  `"lane": "simulation"` and `"physical_eligible": false` (trial reports carry
  `physical_evidence: false`). Simulation results are never presented as
  physical evidence. The rules are in the
  [ACT training runbook](docs/ludo_flagship/ACT_TRAINING_RUNBOOK.md#simulation-lane).
- **Physical lane.** Anything that commands a real arm, rover or board. A
  configuration or probe set without a `lane` field is physical, and the
  physical paths refuse simulation data and checkpoints. Changes here follow
  the Safety Rules in [AGENTS.md](AGENTS.md): validate MoveIt and controller
  changes in simulation first, verify Jetson deployment scripts on the target
  device before citing results, and start every motion test with the robot
  secured, an e-stop within reach and verified joint and command limits.

A pull request that touches the physical lane says in its description whether
a hardware safety review is needed before it runs on a robot.

## Evidence and status labels

Every capability carries one status label (**measured**, **implemented,
unmeasured**, **scaffold**, **planned**) and the label must match the evidence.
A cited number resolves to a file tracked in the same change
(`git ls-files --error-unmatch <path>`). Wrong results are corrected in place
with the reason, never silently overwritten. Details: [AGENTS.md](AGENTS.md).

## What is not accepted

- Recorded datasets, raw corpora and LeRobot conversions.
- Trained weights, checkpoints and TensorRT engines.
- Per-run frame dumps, per-frame metadata and per-run videos. Commit the small
  provenance, summary and aggregate files that citations point to instead.
  See the README Data availability section and `.gitignore`.
- Vendor robot assets (meshes, URDFs, vendor configs) in any public path; they
  are fetched locally ([removal manifest](docs/VENDOR_ASSET_REMOVAL.md)).
- Private data: host names, LAN addresses, home-directory paths, credentials
  or personal information. Evidence files use board labels, `<lan-address>`
  and `<home>`; recorders use `physical_ai_lab.portable`. Scripts read
  addresses from the environment (`THOR_ADDRESS`, `THOR_SSH`, `ORIN_ADDRESS`).
- Handoff, recap or session summary files. Session notes belong only in
  [`docs/ludo_flagship/ACTIVITY_LOG.md`](docs/ludo_flagship/ACTIVITY_LOG.md).
- Claims of production readiness, or results without committed evidence.

## Commits and pull requests

- Commits are authored and committed under the contributor's own git
  identity. No co-author, session or generated-by trailers and no automated
  tool attribution in commits, pull requests or files; CI checks the commit
  range.
- Name machines by board label only: `jetson-agx-thor`, `jetson-orin-nx`,
  `rtx-5090-workstation`. This applies to prose, logs, commit messages and
  branch names.
- No em dashes in prose; use commas, colons or full stops.
- Each change adds one dated line at the top of [CHANGELOG.md](CHANGELOG.md)
  in the same commit, in the existing form `- YYYY-MM-DD: what changed`.
  Decisions go in [`docs/ludo_flagship/DECISIONS.md`](docs/ludo_flagship/DECISIONS.md).
- One concern per branch and per pull request. Use an imperative commit
  subject under 72 characters.
- Never rewrite pushed history, force push or move tags, and never bypass
  hooks or CI checks.
- End the pull request description with the change report from
  [AGENTS.md](AGENTS.md): files changed and why, tests run, tests not run and
  why, risks or follow-up work, and whether a hardware safety review is needed.

## Issues

Use the issue templates: a bug report or a feature or task request. Give the
board label and lane, the exact command, and the observed output, without
host names, addresses or home-directory paths.
