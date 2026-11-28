"""Synthetic RGB-D + CameraInfo publisher for zero-hardware Docker & ROS 2 verification.

Renders a smoothly moving/rotating metric 3D box (0.12m x 0.08m x 0.06m) into aligned
`rgb8` and `16UC1` (mm) ROS 2 Image topics, plus ground-truth TF2 (`gt_demo_box`).
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster

from sam3_wapr_pose.geometry_utils import bbox_3d_corners, project_points, rotation_matrix_to_quaternion
from sam3_wapr_pose.ros_image_utils import numpy_to_ros_image

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None


_CUBE_FACES = (
    (0, 1, 2, 3),  # -Z
    (4, 5, 6, 7),  # +Z
    (0, 1, 5, 4),  # -Y
    (2, 3, 7, 6),  # +Y
    (0, 3, 7, 4),  # -X
    (1, 2, 6, 5),  # +X
)

_FACE_COLORS = (
    (38, 128, 235),
    (66, 165, 245),
    (30, 136, 229),
    (25, 118, 210),
    (21, 101, 192),
    (100, 181, 246),
)


class DemoRGBDPublisher(Node):
    """Publishes aligned synthetic RGB, 16UC1 depth, CameraInfo, and GT TF2 at 15 Hz."""

    def __init__(self) -> None:
        super().__init__("demo_rgbd_publisher")
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("fps", 15.0)
        self.declare_parameter("frame_id", "camera_color_optical_frame")
        self.declare_parameter("rgb_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")

        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.fps = float(self.get_parameter("fps").value)
        self.frame_id = str(self.get_parameter("frame_id").value)

        self.fx = 600.0
        self.fy = 600.0
        self.cx = self.width * 0.5
        self.cy = self.height * 0.5
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        self.extents = np.array([0.12, 0.08, 0.06], dtype=np.float64)
        self.corners_local = bbox_3d_corners(-0.5 * self.extents, 0.5 * self.extents)
        self.step = 0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.pub_rgb = self.create_publisher(Image, self.get_parameter("rgb_topic").value, qos)
        self.pub_depth = self.create_publisher(Image, self.get_parameter("depth_topic").value, qos)
        self.pub_info = self.create_publisher(
            CameraInfo, self.get_parameter("camera_info_topic").value, qos
        )
        self.tf_broadcaster = TransformBroadcaster(self)

        self.timer = self.create_timer(1.0 / max(1.0, self.fps), self._on_timer)
        self.get_logger().info(
            f"Demo synthetic RGB-D camera publishing {self.width}x{self.height} @ {self.fps:.1f} Hz"
        )

    def _on_timer(self) -> None:
        t_sec = self.step / max(1.0, self.fps)
        self.step += 1

        # Smooth 6D motion of the demo box in front of the camera (z ~ 0.65m .. 0.80m)
        tx = 0.10 * math.sin(t_sec * 0.6)
        ty = 0.05 * math.cos(t_sec * 0.45)
        tz = 0.72 + 0.06 * math.sin(t_sec * 0.3)

        yaw = 0.55 * math.sin(t_sec * 0.5)
        pitch = 0.35 * math.cos(t_sec * 0.4)
        roll = 0.25 * math.sin(t_sec * 0.7)

        R = _euler_xyz(roll, pitch, yaw)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = [tx, ty, tz]

        rgb, depth_mm = self._render_synthetic_frame(T)

        now = self.get_clock().now().to_msg()
        header = Header()
        header.stamp = now
        header.frame_id = self.frame_id

        self.pub_info.publish(self._make_camera_info(header))
        self.pub_rgb.publish(numpy_to_ros_image(rgb, "rgb8", header, image_cls=Image))
        self.pub_depth.publish(numpy_to_ros_image(depth_mm, "16UC1", header, image_cls=Image))

        # Publish ground-truth TF for side-by-side RViz2 comparison
        tf_msg = TransformStamped()
        tf_msg.header = header
        tf_msg.child_frame_id = "gt_demo_box"
        q = rotation_matrix_to_quaternion(R)
        tf_msg.transform.translation.x = tx
        tf_msg.transform.translation.y = ty
        tf_msg.transform.translation.z = tz
        tf_msg.transform.rotation.x = float(q[0])
        tf_msg.transform.rotation.y = float(q[1])
        tf_msg.transform.rotation.z = float(q[2])
        tf_msg.transform.rotation.w = float(q[3])
        self.tf_broadcaster.sendTransform(tf_msg)

    def _render_synthetic_frame(self, T_obj_to_cam: np.ndarray):
        # Neutral table background at 1.60 m (1600 mm)
        rgb = np.full((self.height, self.width, 3), (36, 40, 48), dtype=np.uint8)
        depth_mm = np.full((self.height, self.width), 1600, dtype=np.uint16)

        pts_cam = (T_obj_to_cam[:3, :3] @ self.corners_local.T).T + T_obj_to_cam[:3, 3]
        pts_2d = project_points(self.corners_local, T_obj_to_cam, self.K)

        # Painter's algorithm: sort faces back-to-front by average Z
        face_order = sorted(
            range(len(_CUBE_FACES)),
            key=lambda idx: float(np.mean([pts_cam[v, 2] for v in _CUBE_FACES[idx]])),
            reverse=True,
        )

        if cv2 is not None:
            for f_idx in face_order:
                verts = _CUBE_FACES[f_idx]
                poly = np.round(pts_2d[list(verts)]).astype(np.int32)
                mean_z_mm = int(np.clip(np.mean(pts_cam[list(verts), 2]) * 1000.0, 100, 65000))
                cv2.fillConvexPoly(rgb, poly, _FACE_COLORS[f_idx])
                cv2.fillConvexPoly(depth_mm, poly, mean_z_mm)
        else:
            x1 = max(0, int(pts_2d[:, 0].min()))
            x2 = min(self.width, int(pts_2d[:, 0].max()))
            y1 = max(0, int(pts_2d[:, 1].min()))
            y2 = min(self.height, int(pts_2d[:, 1].max()))
            rgb[y1:y2, x1:x2] = (50, 145, 240)
            depth_mm[y1:y2, x1:x2] = int(T_obj_to_cam[2, 3] * 1000.0)

        return rgb, depth_mm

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


def _euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = DemoRGBDPublisher()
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
