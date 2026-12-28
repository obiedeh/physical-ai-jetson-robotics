# Isaac ROS 5.0 migration inventory

Inventoried 2026-12-12 at commit `344c721` on `main`. Read-only search of the
tracked files of this repository; nothing was built or run on a board.

## Finding

No code in this repository uses Isaac ROS or NITROS directly. No
`package.xml`, `CMakeLists.txt`, launch file, Python import or `Dockerfile`
names an `isaac_ros_*` package, a NITROS type or the visual SLAM package, and
no Isaac ROS version is pinned or installed by anything here. Every hit is
prose in `docs/`. This agrees with the 2026-09-25 review recorded in
[STACK_WATCHLIST.md](STACK_WATCHLIST.md#isaac-ros-50-adoption-constraints-reviewed-2026-09-25):
"This repository has no direct NITROS dependency today."

## Mentions of Isaac ROS, NITROS and visual SLAM

| File | Package or node | Direct NITROS use | ROS 2 distro |
|---|---|---|---|
| `docs/STACK_WATCHLIST.md` | Isaac ROS 5.0 with FoundationPose, cuMotion (watchlist rows); adoption constraints | no (prose) | Lyrical named as the Isaac ROS 5.0 baseline; Humble for the Orin |
| `docs/ludo_flagship/DECISIONS.md` | Isaac ROS 5.0 deferred to an isolated Thor evaluation after D1/D2 | no (prose) | Humble and Jazzy for the current robot-control path |
| `docs/ludo_flagship/ACTIVITY_LOG.md` | 2026-09-25 review of the Isaac ROS 5.0 release | no (prose) | Lyrical named for Isaac ROS 5.0 |
| `docs/notes/yahboom_strategy_2026-08-20.md` | Isaac ROS nvblox and VSLAM, ruled out on the 8 GB Orin board | no (prose) | Humble on the board; notes Isaac ROS 3.x targets Jazzy |
| `docs/work-order-ludo-flagship-2026-09-17.md` | Isaac ROS listed as out of scope until D5 | no (prose) | none stated |
| `docs/notes/video_to_data_layer_plan_2026-08-21.md` | cuVSLAM inside an external video reconstruction stage, not an Isaac ROS node | no (prose) | none stated |
| `docs/PRODUCT_ROADMAP.md` | FoundationPose as one option for reading the die | no (prose) | none stated |

## ROS 2 code in this repository and its distro

None of these depends on an Isaac ROS package or NITROS. The distro is the one
the repository records for that path.

| Path | Package or node | Direct NITROS use | ROS 2 distro |
|---|---|---|---|
| `ros2_ws/src/rosmaster_m3pro_{description,bringup,control,hardware,moveit_config,perception,simulation}` | M3 Pro description, bringup and configuration packages (`ament_cmake`) | no | Jazzy (`ros2_ws/README.md`; CI builds description, control and bringup on Jazzy) |
| `ros2_ws/src/synria_arm_{description,bringup,gazebo,moveit_config}` | Synria arm description, leader state launch, Gazebo control, MoveIt planning | no | Jazzy (`ros2_ws/README.md`, CI, MoveIt campaign record) |
| `ros2_ws/src/physical_ai_ops_copilot` | `ops_copilot_node` (`rclpy`, `std_msgs`) | no | Jazzy workspace (`ros2_ws/README.md`); not in the CI build |
| `robots/lerobot_robot_rosmaster_m3pro/` | M3 Pro ROS hardware host and recorder (`rclpy`) | no | Humble on the jetson-orin-nx |
| `scripts/jetson/` (`js0_joy.py`, `js0_to_arm.py`, `joy_arm_teleop.py`, `m3pro_pub.py`, `m3pro_watchdog_test.py`, `slam_pose_log.py`, `slam_bag_replay.py`) | Rover teleop, board topic tools and SLAM recording (`rclpy`) | no | Humble on the jetson-orin-nx (`scripts/jetson/orin_ros_env.sh`) |
| `isaac/scan_to_twin/capture/capture_static_rgbd.py` | Static RGB-D and LiDAR capture node (`rclpy`) | no | Humble on the jetson-orin-nx |
| `scripts/linux_rtx/moveit_planning_campaign.py` | MoveIt planning campaign client (`rclpy`) | no | Jazzy on the rtx-5090-workstation |
| `synria_lerobot/` (`console/isaac.py`, `recorder.py`, `ros_adapter.py`, `sim_policy_runner.py`) | Teleop console, Synria session bindings and simulation trial runner (`rclpy`) | no | Jazzy on the rtx-5090-workstation (`console/isaac.py` default setup file) |
| `agents/command_agent/harness.py`, `scripts/prove_safety_gates.py` | Command skill harness and safety gate probes (`rclpy`) | no | not recorded in the file; run with the Synria Jazzy environment |
| `Dockerfile` | Jetson Python image (`l4t-pytorch` r36.2.0 base) | no | none: the image installs no ROS |
| Thor | GR00T inference only; no ROS node in this repository | no | not recorded |

## Search commands

Run from the repository root on commit `344c721`:

```bash
git grep -l -i -E "isaac_ros|isaac-ros|isaac ros"
git grep -l -i "nitros"
git grep -l -i -E "cuvslam|visual_slam|vslam"
git grep -l -i -E "nvblox|foundationpose|cumotion|isaac_manipulator"
git grep -n -i -E "isaac|nitros|gxf" -- '*package.xml' '*CMakeLists.txt' '*.launch.py' Dockerfile
git grep -n -E "^\s*(import|from) (isaac_ros|nitros)"
git grep -l -E "^\s*(import rclpy|from rclpy)"
git grep -n -i -E "/opt/ros/(humble|jazzy|lyrical)|ros-(humble|jazzy|lyrical)-|required-ros-distributions"
git ls-files '*package.xml' '*CMakeLists.txt' '*.launch.py' Dockerfile
```

The searches cover every tracked file, `reports/` included. The package,
build, launch, Docker and import searches return nothing; the text searches
return only the `docs/` files listed above.

## What would change under Isaac ROS 5.0.0

From the Isaac ROS release notes
(<https://nvidia-isaac-ros.github.io/releases/index.html>, read 2026-12-12),
paraphrased:

- Isaac ROS 5.0.0 (18 September 2026) moves to ROS 2 Lyrical Luth as its
  supported distribution. The code here targets Humble (Orin) and Jazzy
  (workstation, CI); adopting 5.0.0 means a Lyrical environment, which
  [STACK_WATCHLIST.md](STACK_WATCHLIST.md) places on JetPack 7.2 and keeps off
  the current Orin.
- The NITROS packages are removed and NITROS is rebuilt on the Lyrical
  `rosidl::Buffer` CUDA backend. Code that calls NITROS APIs directly needs a
  source-level migration. Nothing here does, so no node in this repository
  needs that migration.
- `isaac_ros_visual_slam` is renamed `isaac_ros_cuvslam`
  (`isaac_ros_visual_slam_interfaces` keeps its name). Nothing here depends on
  either package.
- The release notes also list 5.1.0 (16 November 2026) and 4.6.0
  (18 August 2026).

This repository pins no Isaac ROS version. 4.6.0 remains the reference
release until a migration is decided.

## Not inventoried

Only this repository was searched. The rover's vendor workspace on the
jetson-orin-nx (`~/yahboomcar_ws`, including `yahboom_M3Pro_description`), the
vendor `alicia_d_driver` package, and the separate teleop repository that holds
the Isaac scene were not inventoried. Their code does not live here.
