#!/usr/bin/env python3
"""Automated end-to-end ROS 2 contract verifier for Isaac Sim 6.2 + Fritingo/robot-infra.

Verifies over live CycloneDDS:
  1. `/clock` simulation time is received (`sec >= 100`)
  2. `/pose_estimation/detections_3d` arrives stamped with sim time in `output_frame` (`world`)
  3. TF2 chain `world -> base_link -> sim_camera_optical_frame -> object_demo_box_0` resolves cleanly
  4. World-frame 3D position matches ground truth `world -> gt_demo_box` within tolerance (< 0.06 m)
  5. `/pose_estimation/reset_tracking` ROS 2 Service succeeds
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray


class IsaacSimInteropVerifier(Node):
    def __init__(self, expected_frame: str, max_pos_err_m: float, expect_sim_sec: int) -> None:
        super().__init__("isaac_sim_interop_verifier")
        self.expected_frame = expected_frame
        self.max_pos_err_m = max_pos_err_m
        self.expect_sim_sec = expect_sim_sec

        self.clock_sec: int | None = None
        self.det3d_msg: Detection3DArray | None = None

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(Clock, "/clock", self._on_clock, qos)
        self.create_subscription(
            Detection3DArray, "/pose_estimation/detections_3d", self._on_det3d, qos
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.reset_cli = self.create_client(Trigger, "/pose_estimation/reset_tracking")

    def _on_clock(self, msg: Clock) -> None:
        self.clock_sec = int(msg.clock.sec)

    def _on_det3d(self, msg: Detection3DArray) -> None:
        if msg.detections:
            self.det3d_msg = msg

    def run_checks(self, timeout_sec: float) -> bool:
        deadline = time.monotonic() + timeout_sec
        tf_world_obj = None
        tf_world_gt = None

        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.clock_sec is not None and self.det3d_msg is not None:
                try:
                    tf_world_obj = self.tf_buffer.lookup_transform(
                        self.expected_frame,
                        "object_demo_box_0",
                        Time(),
                        timeout=Duration(seconds=0.05),
                    )
                    tf_world_gt = self.tf_buffer.lookup_transform(
                        self.expected_frame,
                        "gt_demo_box",
                        Time(),
                        timeout=Duration(seconds=0.05),
                    )
                    break
                except Exception:
                    pass

        ok = True
        print("\n=== Isaac Sim 6.2 + Fritingo/robot-infra Contract Verification ===")

        # 1. /clock
        if self.clock_sec is None or self.clock_sec < self.expect_sim_sec:
            print(f"[FAIL] /clock check: got sec={self.clock_sec}, expected >= {self.expect_sim_sec}")
            ok = False
        else:
            print(f"[PASS] /clock simulation time active (sec={self.clock_sec})")

        # 2. Detection3DArray frame & sim timestamp
        if self.det3d_msg is None:
            print("[FAIL] No /pose_estimation/detections_3d message received.")
            ok = False
        else:
            det = self.det3d_msg.detections[0]
            frame_id = self.det3d_msg.header.frame_id
            stamp_sec = int(self.det3d_msg.header.stamp.sec)
            p = det.results[0].pose.pose.position
            print(
                f"       Detection3D: id={det.id} frame={frame_id} stamp_sec={stamp_sec} "
                f"pos=({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) score={det.results[0].hypothesis.score:.2f}"
            )
            if frame_id != self.expected_frame:
                print(f"[FAIL] Expected frame_id='{self.expected_frame}', got '{frame_id}'")
                ok = False
            elif stamp_sec < self.expect_sim_sec:
                print(f"[FAIL] Expected sim timestamp sec>={self.expect_sim_sec}, got {stamp_sec}")
                ok = False
            else:
                print(f"[PASS] Detection3DArray transformed to '{frame_id}' with Isaac Sim timestamp")

        # 3. TF2 world -> object_demo_box_0 vs ground truth
        if tf_world_obj is None or tf_world_gt is None:
            print("[FAIL] Could not resolve TF2 chain world -> object_demo_box_0 & gt_demo_box")
            ok = False
        else:
            to = tf_world_obj.transform.translation
            tg = tf_world_gt.transform.translation
            err_m = math.sqrt((to.x - tg.x) ** 2 + (to.y - tg.y) ** 2 + (to.z - tg.z) ** 2)
            print(
                f"       TF2 est=({to.x:.3f}, {to.y:.3f}, {to.z:.3f}) vs "
                f"GT=({tg.x:.3f}, {tg.y:.3f}, {tg.z:.3f}) | err={err_m * 1000.0:.1f} mm"
            )
            if err_m > self.max_pos_err_m:
                print(f"[FAIL] World-frame TF error {err_m:.3f}m > {self.max_pos_err_m:.3f}m")
                ok = False
            else:
                print(f"[PASS] Full TF2 chain resolved & world position error {err_m * 1000.0:.1f} mm <= {self.max_pos_err_m * 1000.0:.0f} mm")

        # 4. ROS 2 Service call
        if not self.reset_cli.wait_for_service(timeout_sec=3.0):
            print("[FAIL] /pose_estimation/reset_tracking service unavailable")
            ok = False
        else:
            fut = self.reset_cli.call_async(Trigger.Request())
            t_end = time.monotonic() + 3.0
            while not fut.done() and time.monotonic() < t_end:
                rclpy.spin_once(self, timeout_sec=0.05)
            if fut.done() and fut.result() and fut.result().success:
                print(f"[PASS] Service /pose_estimation/reset_tracking -> {fut.result().message}")
            else:
                print("[FAIL] Service /pose_estimation/reset_tracking call failed")
                ok = False

        print(f"=== FINAL RESULT: {'ALL PASSED' if ok else 'FAILED'} ===")
        return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Isaac Sim + robot-infra ROS 2 contract")
    parser.add_argument("--expected-frame", default="world")
    parser.add_argument("--max-pos-err-m", type=float, default=0.06)
    parser.add_argument("--expect-sim-sec", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args()

    rclpy.init()
    node = IsaacSimInteropVerifier(
        expected_frame=args.expected_frame,
        max_pos_err_m=args.max_pos_err_m,
        expect_sim_sec=args.expect_sim_sec,
    )
    try:
        passed = node.run_checks(timeout_sec=args.timeout)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
