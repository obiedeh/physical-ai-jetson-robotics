# Videos

Simulation replays of a UR10e arm repeating a cup task that an operator showed by hand, using a small leader arm to drive a simulated Synria arm. The UR10e does it at twice the size. No physical UR10e was used. The arm follows the recorded path; it does not see the part, and no trained policy runs.

The files are attached to the release [videos-2026-12-29](https://github.com/obiedeh/physical-ai-jetson-robotics/releases/tag/videos-2026-12-29), so they stay out of the git history.

| Video | What it shows | Length and size |
|---|---|---|
| [ur10e_take18_before_after.mp4](https://github.com/obiedeh/physical-ai-jetson-robotics/releases/download/videos-2026-12-29/ur10e_take18_before_after.mp4) | Take 18 side by side: at the height shown by hand, a finger presses the table and the arm reaches a joint torque limit; carried 10 mm higher, neither happens. The part is placed both times. | 24 s, 1440 x 720 |
| [ur10e_grips_cup_take16.mp4](https://github.com/obiedeh/physical-ai-jetson-robotics/releases/download/videos-2026-12-29/ur10e_grips_cup_take16.mp4) | Take 16 at the height shown: the gripper closes, lifts the part and places it with no table contact. Carried 10 mm higher, this same take fails: the part turns over in the fingers. | 33 s, 1280 x 720 |
| [ur10e_grips_cup_take18.mp4](https://github.com/obiedeh/physical-ai-jetson-robotics/releases/download/videos-2026-12-29/ur10e_grips_cup_take18.mp4) | Take 18 at the height shown, the left half of the side-by-side video. | 24 s, 1280 x 720 |
| [ur10e_grips_cup_take18_lift10.mp4](https://github.com/obiedeh/physical-ai-jetson-robotics/releases/download/videos-2026-12-29/ur10e_grips_cup_take18_lift10.mp4) | Take 18 carried 10 mm higher, the right half. | 24 s, 1280 x 720 |
| [ur10e_follows_synria_take12.mp4](https://github.com/obiedeh/physical-ai-jetson-robotics/releases/download/videos-2026-12-29/ur10e_follows_synria_take12.mp4) | Take 12, following the path 1.86 times faster than it was shown. The gripper and part are drawn: nothing is gripped in this run. | 34 s, 1280 x 720 |

These are chosen takes, not the overall result. All 25 takes, failures included, are in the [arm transfer report](reports/arm_transfer/README.md). The runs carried 10 mm higher are added to it by [pull request 44](https://github.com/obiedeh/physical-ai-jetson-robotics/pull/44).

## What is recorded and what is drawn

- **Recorded:** the position and orientation of every arm link at each step, and in takes 16 and 18 also the gripper and the part, which is held by friction alone.
- **Drawn:** the hall, the table, the yellow mark, colors, light and camera. In take 12 also the gripper and the part.
- **Models:** the UR10e and the hall come from the Isaac Sim asset pack and are not in this repository. The gripper is built from boxes and is not any maker's.

## Checksums

| File | SHA-256 |
|---|---|
| ur10e_take18_before_after.mp4 | `107caa5c4775065af16f768c120c3034541ccefa739f165d49a182753143b61c` |
| ur10e_grips_cup_take16.mp4 | `743242957a2291b70e5753bf0612f2bf74826a96dc140e31b6ee4b075e85f33e` |
| ur10e_grips_cup_take18.mp4 | `dc3d8c8ee503ba1dcccf0a64d17cce0a683e60842c0976b45ecbc64450f26948` |
| ur10e_grips_cup_take18_lift10.mp4 | `e69ea81f9162bcd19c5ce79a886422b31f1c5176d63cf93c5ccdcfa6fd715aac` |
| ur10e_follows_synria_take12.mp4 | `36860eda338fb35243d70738be201a1c8087540a1bccf15c55a3b32811abaf33` |
