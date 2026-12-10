# Failure modes of the simulation trial campaigns

Simulation lane; never physical evidence. Every trial of every report is sorted
into one mode. A lift counts from the report's own lift height; a nudge is a
rise above 2 mm; a reach is the gripper centre within 3 cm of the cup's
centre, known only for campaigns that recorded the gripper pose; a hold is a
trial the safety client refused for more than half its steps; the last column
is the share of all steps the client held, whatever the mode; the success rate
carries its Wilson 95% interval, which is about forty points wide at twenty
trials and twenty-five at fifty. A campaign a
study reran under a changed rule is marked superseded and left out of the totals.

| policy | step | trials | success rate [95% interval] | success | lifted, then dropped | reached the mark, not held there | moved the cup, no lift | reached the cup, no grasp | never reached the cup | held by the safety client most of the trial | steps held |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cupplace9dec1_n022 | 20000 | 50 | 0% [0, 7] | 0 | 10 | 15 | 5 | 13 | 6 | 1 | 10.2% |
| cupplace9dec1r2_n022 | 20000 | 50 | 2% [0, 10] | 1 | 5 | 4 | 12 | 17 | 9 | 2 | 17.4% |
| cupplace9dec1r3_n022 | 20000 | 50 | 2% [0, 10] | 1 | 6 | 11 | 8 | 7 | 16 | 1 | 10.4% |
| cupplace9dec1te_n022 | 20000 | 50 | 0% [0, 7] | 0 | 3 | 5 | 3 | 3 | 36 | 0 | 10.3% |
| all current | | 200 | | 2 | 24 | 35 | 28 | 40 | 67 | 4 | |

Placement, for the trials that lifted the cup: final distance of the cup
from the mark's centre against the task's radius.

| policy | step | lifted | within radius | median (cm) | p90 (cm) |
|---|---|---|---|---|---|
| cupplace9dec1_n022 | 20000 | 26 | 2 of 26 at 3 cm | 9.9 | 27.5 |
| cupplace9dec1r2_n022 | 20000 | 11 | 2 of 11 at 3 cm | 10.6 | 17.3 |
| cupplace9dec1r3_n022 | 20000 | 19 | 1 of 19 at 3 cm | 6.8 | 15.5 |
| cupplace9dec1te_n022 | 20000 | 8 | 0 of 8 at 3 cm | 9.8 | 26.5 |
