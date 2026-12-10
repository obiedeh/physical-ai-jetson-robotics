# Dataset limits audit

Dataset `/mnt/backup/synria-sim-datasets/cup_place_9dec1_frozen_2026-12-09/dataset`, gripper 50mm, against the
operator limits verified by Obinna Edeh on 2026-10-17.
A frame presses a bound when a commanded or observed joint is within 0.5 deg of it;
it is outside when past the exact bound; it is beyond tolerance when past the
bound by more than the 1 deg recording tolerance (Joint2 3 deg). The policy client clamps every
command to the exact bound and holds on an observed state outside it.

Episodes: 25; frames: 20632; episodes pressing a bound: 25; frames pressing: 5016; frames outside: 1929; frames beyond tolerance: 0.

| joint | bounds | episodes pressing | frames pressing | lower / upper | frames outside | beyond tolerance | commanded range | observed range |
|---|---|---|---|---|---|---|---|---|
| Joint1 | -155.0 to 144.0 deg | 0 | 0 | 0 / 0 | 0 | 0 | -91.9 to 34.5 deg | -91.9 to 34.4 deg |
| Joint2 | -87.0 to 100.0 deg | 20 | 1912 | 0 / 1912 | 1885 | 0 | -54.3 to 102.7 deg | -48.7 to 101.9 deg |
| Joint3 | -35.0 to 135.0 deg | 19 | 381 | 381 / 0 | 27 | 0 | -34.9 to 66.4 deg | -35.6 to 66.3 deg |
| Joint4 | -112.0 to 88.0 deg | 0 | 0 | 0 / 0 | 0 | 0 | -7.1 to 18.4 deg | -7.3 to 19.4 deg |
| Joint5 | -72.0 to 68.0 deg | 4 | 268 | 14 / 254 | 17 | 0 | -71.6 to 68.1 deg | -71.6 to 68.2 deg |
| Joint6 | -171.0 to 176.0 deg | 0 | 0 | 0 / 0 | 0 | 0 | -23.6 to 24.1 deg | -23.6 to 24.0 deg |
| Gripper | 0.000 to 0.025 m | 23 | 2990 | 2889 / 101 | 0 | 0 | 0.0000 to 0.0250 m | 0.0000 to 0.0152 m |

| episode | frames | pressing | outside | beyond tolerance | joints pressed |
|---|---|---|---|---|---|
| 0 | 631 | 91 | 20 | 0 | Joint3 lower, Gripper lower |
| 1 | 789 | 29 | 0 | 0 | Joint2 upper, Joint5 lower, Gripper lower |
| 2 | 658 | 61 | 50 | 0 | Joint2 upper, Joint3 lower |
| 3 | 590 | 53 | 29 | 0 | Joint2 upper, Joint3 lower, Gripper lower |
| 4 | 589 | 85 | 0 | 0 | Joint3 lower, Gripper lower |
| 5 | 1021 | 285 | 7 | 0 | Joint3 lower, Gripper lower |
| 6 | 661 | 84 | 0 | 0 | Joint3 lower, Gripper lower |
| 7 | 927 | 4 | 0 | 0 | Joint3 lower, Gripper lower |
| 8 | 599 | 241 | 67 | 0 | Joint2 upper, Joint3 lower, Joint5 upper, Gripper lower |
| 9 | 1611 | 262 | 12 | 0 | Joint2 upper, Joint3 lower, Gripper lower |
| 10 | 1001 | 164 | 50 | 0 | Joint2 upper, Joint3 lower, Gripper lower |
| 11 | 804 | 395 | 65 | 0 | Joint2 upper, Joint3 lower, Gripper lower |
| 12 | 937 | 540 | 108 | 0 | Joint2 upper, Gripper lower |
| 13 | 889 | 340 | 304 | 0 | Joint2 upper, Joint3 lower, Gripper lower |
| 14 | 612 | 135 | 134 | 0 | Joint2 upper, Joint3 lower |
| 15 | 500 | 149 | 101 | 0 | Joint2 upper, Joint3 lower, Gripper lower |
| 16 | 499 | 302 | 79 | 0 | Joint2 upper, Gripper lower |
| 17 | 440 | 276 | 75 | 0 | Joint2 upper, Gripper lower |
| 18 | 361 | 106 | 91 | 0 | Joint2 upper, Joint3 lower, Joint5 upper, Gripper lower |
| 19 | 870 | 328 | 199 | 0 | Joint2 upper, Gripper lower |
| 20 | 891 | 315 | 194 | 0 | Joint2 upper, Joint3 lower, Joint5 upper, Gripper lower |
| 21 | 828 | 91 | 82 | 0 | Joint2 upper, Gripper lower |
| 22 | 1061 | 225 | 96 | 0 | Joint2 upper, Joint3 lower, Gripper lower, Gripper upper |
| 23 | 1068 | 378 | 137 | 0 | Joint2 upper, Joint3 lower, Gripper lower |
| 24 | 1795 | 77 | 29 | 0 | Joint2 upper, Joint3 lower, Gripper lower |
