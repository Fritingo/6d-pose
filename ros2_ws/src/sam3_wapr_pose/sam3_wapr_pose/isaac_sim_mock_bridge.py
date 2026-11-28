"""Isaac Sim 6.2 `isaacsim.ros2.bridge` wire-protocol emulator for contract testing.

Emulates exact Isaac Sim ROS 2 Bridge behaviors:
- Publishes simulated time on `/clock` (`rosgraph_msgs/Clock`) starting at t=100.0s
- Publishes `/rgb` as `rgba8` (4-channel uint8, Isaac Sim viewport format)
- Publishes `/depth` as `32FC1` float32 meters with `+inf` sky/background and `NaN` holes
- Publishes `/camera_info` with pinhole intrinsics K
- Broadcasts TF2 tree: `world -> base_link -> sim_camera_optical_frame` and `world -> gt_demo_box`
"""

from __future__ import annotations

import math

from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from sam3_wapr_pose.geometry_utils import (
    bbox_3d_corners,
    project_points,
    rotation_matrix_to_quaternion,
)
from sam3_wapr_pose.ros_image_utils import numpy_to_ros_image

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None


_CUBE_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (2, 3, 7, 6),
    (0, 3, 7, 4),
    (1, 2, 6, 5),
)

_FACE_RGBA = (
    (38, 128, 235, 255),
    (66, 165, 245, 255),
    (30, 136, 229, 255),
    (25, 118, 210, 255),
    (21, 101, 192, 255),
    (100, 181, 246, 255),
)


class IsaacSimMockBridge(Node):
    """Simulates an Isaac Sim 6.2 ROS 2 Bridge scene with `/clock`, `32FC1` +inf depth, and TF2."""

    def __init__(self) -> None:
        super().__init__("isaac_sim_mock_bridge")
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("fps", 15.0)
        self.declare_parameter("camera_frame", "sim_camera_optical_frame")
        self.declare_parameter("rgb_topic", "/rgb")
        self.declare_parameter("depth_topic", "/depth")
        self.declare_parameter("camera_info_topic", "/camera_info")

        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.fps = float(self.get_parameter("fps").value)
        self.camera_frame = str(self.get_parameter("camera_frame").value)

        self.fx = 600.0
        self.fy = 600.0
        self.cx = self.width * 0.5
        self.cy = self.height * 0.5
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        # Camera extrinsics: world -> base_link -> sim_camera_optical_frame
        # Camera sits at world (0.50, 0.00, 1.10) looking straight down (-Z_world = +Z_optical)
        # Optical +X = +Y_world, Optical +Y = +X_world, Optical +Z = -Z_world (det = +1, right-handed)
        self.T_world_from_base = np.eye(4, dtype=np.float64)
        self.T_world_from_base[:3, 3] = [0.20, 0.00, 0.00]

        self.T_base_from_cam = np.eye(4, dtype=np.float64)
        self.T_base_from_cam[:3, :3] = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        self.T_base_from_cam[:3, 3] = [0.30, 0.00, 1.10]
        self.T_world_from_cam = self.T_world_from_base @ self.T_base_from_cam
        self.T_cam_from_world = np.linalg.inv(self.T_world_from_cam)

        self.extents = np.array([0.12, 0.08, 0.06], dtype=np.float64)
        self.corners_local = bbox_3d_corners(-0.5 * self.extents, 0.5 * self.extents)

        # Simulated Isaac Sim clock starts at 100.0s to prove use_sim_time consumes /clock
        self.sim_time_sec = 100.0
        self.step = 0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.pub_clock = self.create_publisher(Clock, "/clock", qos)
        self.pub_rgb = self.create_publisher(Image, self.get_parameter("rgb_topic").value, qos)
        self.pub_depth = self.create_publisher(Image, self.get_parameter("depth_topic").value, qos)
        self.pub_info = self.create_publisher(
            CameraInfo, self.get_parameter("camera_info_topic").value, qos
        )
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)

        self._publish_static_rig_tf(self._sim_time_msg())
        self.timer = self.create_timer(1.0 / max(1.0, self.fps), self._on_timer)
        self.get_logger().info(
            f"Isaac Sim 6.2 mock bridge active | {self.width}x{self.height} @ {self.fps:.1f} Hz "
            f"| /clock + rgba8 /rgb + 32FC1(+inf) /depth + TF(world -> base_link -> {self.camera_frame})"
        )

    def _sim_time_msg(self) -> TimeMsg:
        sec = int(self.sim_time_sec)
        nanosec = int(round((self.sim_time_sec - sec) * 1e9))
        return TimeMsg(sec=sec, nanosec=nanosec)

    def _publish_static_rig_tf(self, stamp: TimeMsg) -> None:
        tfs = [
            self._make_tf("world", "base_link", self.T_world_from_base, stamp),
            self._make_tf("base_link", self.camera_frame, self.T_base_from_cam, stamp),
        ]
        self.static_tf_broadcaster.sendTransform(tfs)

    def _on_timer(self) -> None:
        dt = 1.0 / max(1.0, self.fps)
        self.sim_time_sec += dt
        t_rel = self.step * dt
        self.step += 1

        stamp = self._sim_time_msg()
        self.pub_clock.publish(Clock(clock=stamp))

        # Re-broadcast rig TF periodically so late-joining listeners get exact sim stamps
        self.tf_broadcaster.sendTransform(
            [
                self._make_tf("world", "base_link", self.T_world_from_base, stamp),
                self._make_tf("base_link", self.camera_frame, self.T_base_from_cam, stamp),
            ]
        )

        # Target object sitting on a workbench at z_world = 0.35 m (0.75 m below camera)
        wx = 0.50 + 0.06 * math.sin(t_rel * 0.5)
        wy = 0.04 * math.cos(t_rel * 0.4)
        wz = 0.35

        yaw = 0.4 * math.sin(t_rel * 0.6)
        T_world_from_obj = np.eye(4, dtype=np.float64)
        c, s = math.cos(yaw), math.sin(yaw)
        T_world_from_obj[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        T_world_from_obj[:3, 3] = [wx, wy, wz]

        # Broadcast ground-truth object pose in world frame for quantitative comparison
        self.tf_broadcaster.sendTransform(
            self._make_tf("world", "gt_demo_box", T_world_from_obj, stamp)
        )

        T_cam_from_obj = self.T_cam_from_world @ T_world_from_obj
        rgba, depth_f32 = self._render_isaac_frame(T_cam_from_obj)

        header = Header(stamp=stamp, frame_id=self.camera_frame)
        self.pub_info.publish(self._make_camera_info(header))
        self.pub_rgb.publish(numpy_to_ros_image(rgba, "rgba8", header, image_cls=Image))
        self.pub_depth.publish(numpy_to_ros_image(depth_f32, "32FC1", header, image_cls=Image))

    def _render_isaac_frame(self, T_cam_from_obj: np.ndarray):
        rgba = np.full((self.height, self.width, 4), (32, 36, 44, 255), dtype=np.uint8)
        # Isaac Sim uses +inf for sky/out-of-range pixels and float32 meters for surfaces
        depth_f32 = np.full((self.height, self.width), np.inf, dtype=np.float32)
        # Table plane in central region at 1.10 m, surrounded by +inf sky/void + NaN border
        depth_f32[60 : self.height - 60, 60 : self.width - 60] = 1.10
        depth_f32[:5, :5] = np.nan

        pts_cam = (T_cam_from_obj[:3, :3] @ self.corners_local.T).T + T_cam_from_obj[:3, 3]
        pts_2d = project_points(self.corners_local, T_cam_from_obj, self.K)

        face_order = sorted(
            range(len(_CUBE_FACES)),
            key=lambda idx: float(np.mean([pts_cam[v, 2] for v in _CUBE_FACES[idx]])),
            reverse=True,
        )

        if cv2 is not None:
            for f_idx in face_order:
                verts = _CUBE_FACES[f_idx]
                poly = np.round(pts_2d[list(verts)]).astype(np.int32)
                mean_z = float(np.mean(pts_cam[list(verts), 2]))
                cv2.fillConvexPoly(rgba, poly, _FACE_RGBA[f_idx])
                cv2.fillConvexPoly(depth_f32, poly, mean_z)
        else:
            x1 = max(0, int(pts_2d[:, 0].min()))
            x2 = min(self.width, int(pts_2d[:, 0].max()))
            y1 = max(0, int(pts_2d[:, 1].min()))
            y2 = min(self.height, int(pts_2d[:, 1].max()))
            rgba[y1:y2, x1:x2] = (50, 145, 240, 255)
            depth_f32[y1:y2, x1:x2] = float(T_cam_from_obj[2, 3])

        return rgba, depth_f32

    @staticmethod
    def _make_tf(parent: str, child: str, T: np.ndarray, stamp: TimeMsg) -> TransformStamped:
        tf = TransformStamped()
        tf.header = Header(stamp=stamp, frame_id=parent)
        tf.child_frame_id = child
        q = rotation_matrix_to_quaternion(T[:3, :3])
        tf.transform.translation.x = float(T[0, 3])
        tf.transform.translation.y = float(T[1, 3])
        tf.transform.translation.z = float(T[2, 3])
        tf.transform.rotation.x = float(q[0])
        tf.transform.rotation.y = float(q[1])
        tf.transform.rotation.z = float(q[2])
        tf.transform.rotation.w = float(q[3])
        return tf

    def _make_camera_info(self, header: Header) -> CameraInfo:
        info = CameraInfo()
        info.header = header
        info.width = self.width
        info.height = self.height
        info.distortion_model = "plumb_bob"
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.k = [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [self.fx, 0.0, self.cx, 0.0, 0.0, self.fy, self.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = IsaacSimMockBridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
