"""Static RGB-D and LiDAR capture from the ROSMASTER M3 Pro for the scan-to-twin study.

Runs on the jetson-orin-nx as a ROS 2 Humble node while the vendor Orbbec
driver (``dabai_dcw2.launch.py`` with ``depth_registration:=true``) and the
micro-ROS agent are up. The rover is not moved: this records one viewpoint.

What it records, into one compressed ``.npz`` plus a ``capture.json``:

* ``depth_mm``: N depth frames (uint16, millimetres), aligned to the colour camera.
* ``color``: M colour frames (uint8 RGB).
* colour camera intrinsics (K, D, size) from ``/camera/color/camera_info``.
* ``scan0`` / ``scan1``: K LiDAR sweeps each (float32 ranges, NaN for invalid),
  with their angle grids and frame ids.
* ``imu_acc``: accelerometer samples, used later to recover gravity (camera tilt).
* ``/tf_static`` transforms as published at capture time.

Why median-of-N later: the structured-light depth is noisy frame to frame; a
per-pixel median over a static scene gives a cleaner single view and a
per-pixel spread that the report can quote as sensor noise.

The node only subscribes. It publishes nothing and sends no motion command.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from tf2_msgs.msg import TFMessage

BOARD_LABEL = "jetson-orin-nx"  # records carry the board label, never the host name


def _image_to_array(msg: Image) -> np.ndarray:
    """Convert a sensor_msgs/Image (16UC1, rgb8 or bgr8) to a numpy array without cv_bridge."""
    if msg.encoding in ("16UC1", "mono16"):
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)
        return arr[:, : msg.width].copy()
    if msg.encoding in ("rgb8", "bgr8"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        arr = arr[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        return arr[:, :, ::-1].copy() if msg.encoding == "bgr8" else arr.copy()
    raise ValueError(f"unsupported encoding {msg.encoding}")


class StaticCapture(Node):
    """Collects a fixed number of samples from each stream, then signals completion."""

    def __init__(self, n_depth: int, n_color: int, n_scan: int, n_imu: int) -> None:
        super().__init__("scan_to_twin_capture")
        self.want = {
            "depth": n_depth,
            "color": n_color,
            "scan0": n_scan,
            "scan1": n_scan,
            "imu": n_imu,
        }
        self.depth: list[np.ndarray] = []
        self.color: list[np.ndarray] = []
        self.scans: dict[str, list[np.ndarray]] = {"scan0": [], "scan1": []}
        self.scan_meta: dict[str, dict] = {}
        self.imu: list[list[float]] = []
        self.color_info: dict | None = None
        self.depth_info: dict | None = None
        self.depth_encoding = ""
        self.tf_static: list[dict] = []
        self.t0 = time.time()

        self.create_subscription(
            Image, "/camera/depth/image_raw", self._on_depth, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, "/camera/color/image_raw", self._on_color, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, "/camera/color/camera_info", self._on_cinfo, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, "/camera/depth/camera_info", self._on_dinfo, qos_profile_sensor_data
        )
        for name in ("scan0", "scan1"):
            self.create_subscription(
                LaserScan,
                f"/{name}",
                lambda m, n=name: self._on_scan(n, m),
                qos_profile_sensor_data,
            )
        self.create_subscription(Imu, "/imu/data_raw", self._on_imu, qos_profile_sensor_data)
        latched = QoSProfile(
            depth=100,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(TFMessage, "/tf_static", self._on_tf_static, latched)

    @staticmethod
    def _info(msg: CameraInfo) -> dict:
        return {
            "width": msg.width,
            "height": msg.height,
            "K": list(msg.k),
            "D": list(msg.d),
            "distortion_model": msg.distortion_model,
            "frame_id": msg.header.frame_id,
        }

    def _on_depth(self, msg: Image) -> None:
        if len(self.depth) < self.want["depth"]:
            self.depth_encoding = msg.encoding
            self.depth.append(_image_to_array(msg))

    def _on_color(self, msg: Image) -> None:
        if len(self.color) < self.want["color"]:
            self.color.append(_image_to_array(msg))

    def _on_cinfo(self, msg: CameraInfo) -> None:
        self.color_info = self.color_info or self._info(msg)

    def _on_dinfo(self, msg: CameraInfo) -> None:
        self.depth_info = self.depth_info or self._info(msg)

    def _on_scan(self, name: str, msg: LaserScan) -> None:
        if len(self.scans[name]) >= self.want[name]:
            return
        r = np.asarray(msg.ranges, dtype=np.float32)
        r[(r < msg.range_min) | (r > msg.range_max) | ~np.isfinite(r)] = np.nan
        self.scans[name].append(r)
        self.scan_meta[name] = {
            "frame_id": msg.header.frame_id,
            "angle_min": msg.angle_min,
            "angle_max": msg.angle_max,
            "angle_increment": msg.angle_increment,
            "range_min": msg.range_min,
            "range_max": msg.range_max,
        }

    def _on_imu(self, msg: Imu) -> None:
        if len(self.imu) < self.want["imu"]:
            a = msg.linear_acceleration
            self.imu.append([a.x, a.y, a.z])

    def _on_tf_static(self, msg: TFMessage) -> None:
        for t in msg.transforms:
            tr, q = t.transform.translation, t.transform.rotation
            self.tf_static.append(
                {
                    "parent": t.header.frame_id,
                    "child": t.child_frame_id,
                    "xyz": [tr.x, tr.y, tr.z],
                    "xyzw": [q.x, q.y, q.z, q.w],
                }
            )

    def done(self) -> bool:
        """True once every stream has its quota and both camera infos have arrived."""
        return (
            len(self.depth) >= self.want["depth"]
            and len(self.color) >= self.want["color"]
            and all(len(self.scans[n]) >= self.want[n] for n in ("scan0", "scan1"))
            and len(self.imu) >= self.want["imu"]
            and self.color_info is not None
            and self.depth_info is not None
        )

    def counts(self) -> dict:
        return {
            "depth": len(self.depth),
            "color": len(self.color),
            "scan0": len(self.scans["scan0"]),
            "scan1": len(self.scans["scan1"]),
            "imu": len(self.imu),
        }


def main() -> None:
    """Parse arguments, spin until every quota is met or the timeout passes, write the record."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="output directory (created)")
    ap.add_argument("--n-depth", type=int, default=60)
    ap.add_argument("--n-color", type=int, default=30)
    ap.add_argument("--n-scan", type=int, default=40)
    ap.add_argument("--n-imu", type=int, default=200)
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    rclpy.init()
    node = StaticCapture(args.n_depth, args.n_color, args.n_scan, args.n_imu)
    deadline = time.time() + args.timeout
    while rclpy.ok() and not node.done() and time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    elapsed = time.time() - node.t0
    complete = node.done()

    args.out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    if node.depth:
        arrays["depth_mm"] = np.stack(node.depth)
    if node.color:
        arrays["color"] = np.stack(node.color)
    for n in ("scan0", "scan1"):
        if node.scans[n]:
            arrays[n] = np.stack(node.scans[n])
    if node.imu:
        arrays["imu_acc"] = np.asarray(node.imu, dtype=np.float64)
    np.savez_compressed(args.out / "capture.npz", **arrays)

    meta = {
        "schema": "scan-to-twin-capture-v1",
        "board": BOARD_LABEL,
        "sensor": (
            "Orbbec DaBai DCW2 (depth_registration:=true, depth aligned to colour); "
            "dual ToF LiDAR /scan0 /scan1"
        ),
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "complete": complete,
        "elapsed_s": round(elapsed, 3),
        "counts": node.counts(),
        "depth_encoding": node.depth_encoding,
        "color_info": node.color_info,
        "depth_info": node.depth_info,
        "scan_meta": node.scan_meta,
        "tf_static": node.tf_static,
        "rover_moved": False,
    }
    (args.out / "capture.json").write_text(json.dumps(meta, indent=2))
    print(
        json.dumps({"complete": complete, "elapsed_s": meta["elapsed_s"], "counts": meta["counts"]})
    )
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
