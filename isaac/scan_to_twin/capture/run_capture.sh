#!/bin/bash
# Static scan-to-twin capture on the jetson-orin-nx (user space only).
# Starts the micro-ROS agent (LiDAR + IMU, read-only) and the Orbbec driver with
# depth aligned to colour, runs capture_static_rgbd.py, then stops both.
# Usage: run_capture.sh <out_dir>. Nothing here publishes a motion command.
OUT=${1:?out dir}
HERE=$(cd "$(dirname "$0")" && pwd)
source /opt/ros/humble/setup.bash
source ~/uros_ws/install/setup.bash
source ~/yahboomcar_ws/install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-30}
set -u
mkdir -p "$OUT"
ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/myserial -b 2000000 > "$OUT/agent.log" 2>&1 &
AGENT=$!
ros2 launch orbbec_camera dabai_dcw2.launch.py depth_registration:=true > "$OUT/camera.log" 2>&1 &
CAM=$!
sleep 15
python3 "$HERE/capture_static_rgbd.py" --out "$OUT" "${@:2}"
RC=$?
kill -INT $CAM $AGENT 2>/dev/null; sleep 3; pkill -INT -f "component_container|orbbec_camera|micro_ros_agent serial" 2>/dev/null; sleep 2; pkill -f "micro_ros_agent serial" 2>/dev/null
exit $RC
