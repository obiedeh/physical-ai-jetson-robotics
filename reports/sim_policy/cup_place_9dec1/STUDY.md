# Simulation data-scaling study `cup_place_9dec1`

Simulation lane; never physical evidence. Every run trains the same frozen
dataset with the same held-out episodes, seed, step count and architecture;
subsets are nested by recording order, so each row contains every row above it.
Held-out error is the trainer's own measure on the final checkpoint; the success
rate is the closed-loop cup-lift score in the Isaac scene, when a campaign ran.

- dataset: `/mnt/backup/synria-sim-datasets/cup_place_9dec1_frozen_2026-12-09/dataset`
- held-out episodes: [6, 12, 19]
- episodes available for training: 22
- seed 17, 20000 steps per run, status completed

| episodes trained | policy id | held-out joint MAE, mean (rad) | max (rad) | gripper MAE (m) | sim success | trials | campaign report |
|---|---|---|---|---|---|---|---|
| 22 | cupplace9dec1_n022 | 0.0797 | 0.1891 | 0.0033 | not measured |  |  |

Caveats: recording order is not random, since the operator's picks improved
across the session, so later episodes are not interchangeable with earlier ones;
one seed per size gives no variance estimate; a simulation success says nothing
about the physical arm.

## Outcome (2026-12-10)

Not used for training and not entered in the policy register (operator
decision, 2026-12-10). The session's takes stay on disk, separate from every
earlier dataset and policy.

Four policies trained on the 22 training episodes, each scored on the same 50
placements in the Isaac scene (placement seed 2026, Randomize 1x, 90 s per
trial because the takes last 24 to 120 s, median 54 s). r2 and r3 repeat the
first run with the same seed and config, so they differ only through GPU
nondeterminism; `te` adds temporal ensembling (coefficient 0.01), served with
`--temporal-ensemble manifest`, against the jump at each new action chunk.

| policy | placed | lifted 3 cm | steps held | report |
|---|---|---|---|---|
| cupplace9dec1_n022 | 0 of 50 | 26 | 10.2% | `trials_cupplace9dec1_n022_20261210T035111Z.json` |
| cupplace9dec1r2_n022 | 1 of 50 | 11 | 17.4% | `trials_cupplace9dec1r2_n022_20261210T081937Z.json` |
| cupplace9dec1r3_n022 | 1 of 50 | 19 | 10.4% | `trials_cupplace9dec1r3_n022_20261210T164034Z.json` |
| cupplace9dec1te_n022 | 0 of 50 | 8 | 10.3% | `trials_cupplace9dec1te_n022_20261210T184852Z.json` |

The kept place policy `simplace02_n122` placed 16 of 50 on the same
placements with a 30 s cap. Failure modes are in `FAILURE_MODES.md`: the
policies lifted and carried the cup but seldom settled it on the mark (2 of
26, 2 of 11, 1 of 19 and 0 of 8 lifted trials ended within 3 cm). Temporal
ensembling smoothed the motion but never reached the cup in 36 of 50 trials.

Cause, as read from the takes: 15 of 25 takes made a deliberate miss from a
normal start, then corrected it, so the policies learned to miss from a
normal start. The recording rules now keep clean takes and recoveries in
separate sessions, with recovery clips that start already in the error state
(`docs/ludo_flagship/D1_DATASET_PROTOCOL.md`, 2026-12-10). The ten clean takes
(0, 2, 3, 6, 8, 14 to 18) could be split out later.

Found while scoring: `scripts/serve_synria_policy.py` does not stop on SIGINT,
so a scoring script that sends SIGINT and waits stalls after its first
campaign; the scoring here used SIGTERM. Cause: a script's `cmd &` starts the
server with SIGINT ignored, and Python kept that. Fixed 2026-12-13: the server
now stops on SIGINT and SIGTERM.
