"""ROS 2 Jazzy node for SAM 3 + FRTPose-WAPR.v2 6D Object Pose Estimation & Tracking."""

from __future__ import annotations

from collections import deque
import time
from typing import Dict, List, Optional, Tuple

import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformListener
from vision_msgs.msg import (
    Detection2DArray,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)
from visualization_msgs.msg import Marker, MarkerArray

from sam3_wapr_pose.config_models import (
    PipelineConfig,
    TrackingConfig,
    WAPRRecipeConfig,
    load_objects_catalog,
    parse_camera_info_k,
)
from sam3_wapr_pose.geometry_utils import (
    pose_matrix_to_xyz_quat,
    render_debug_overlay,
    xyz_quat_to_pose_matrix,
)
from sam3_wapr_pose.pipeline import ObjectPoseResult, SAM3WAPR6DPipeline
from sam3_wapr_pose.ros_image_utils import (
    numpy_to_ros_image,
    ros_depth_image_to_meters,
    ros_rgb_image_to_rgb8,
)


class SAM3WAPRPoseNode(Node):
    """Synchronized RGB-D ROS 2 node exposing 6D poses, TF2 frames, markers, and services."""

    def __init__(self) -> None:
        super().__init__("sam3_wapr_pose_node")
        self._declare_parameters()

        # Load object catalog & pipeline configuration
        objects_path = self.get_parameter("objects_config_path").value
        specs = load_objects_catalog(objects_path)
        if not specs:
            raise RuntimeError(f"No enabled objects found in {objects_path}")

        self.pipeline_config = self._build_pipeline_config()
        self.get_logger().info(
            f"Initializing SAM3+WAPR pipeline | objects={[s.name for s in specs]} "
            f"| sam3_backend={self.pipeline_config.sam3_backend} "
            f"| wapr_backend={self.pipeline_config.recipe.backend}"
        )
        self.pipeline = SAM3WAPR6DPipeline(config=self.pipeline_config, specs=specs)

        # Runtime parameters
        self.depth_scale = float(self.get_parameter("depth_scale").value)
        self.min_depth_m = float(self.get_parameter("min_depth_m").value)
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)
        self.publish_tf = bool(self.get_parameter("publish_tf").value)
        self.publish_debug_image = bool(self.get_parameter("publish_debug_image").value)
        self.publish_markers = bool(self.get_parameter("publish_markers").value)
        self.tf_prefix = str(self.get_parameter("tf_prefix").value)
        self.camera_frame_override = str(self.get_parameter("camera_frame_override").value).strip()
        self.output_frame = str(self.get_parameter("output_frame").value).strip()
        self.use_external_det2d = bool(self.get_parameter("use_external_det2d").value)

        # Optional TF2 listener when transforming published 6D poses into `world` / `base_link`
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Cached camera intrinsics & optional external 2D detections
        self._K: Optional[np.ndarray] = None
        self._external_boxes: Dict[str, List[Tuple[Tuple[int, int, int, int], float]]] = {}
        self._external_boxes_stamp: float = 0.0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._last_log_time = time.monotonic()

        # QoS profiles
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Publishers
        self.pub_det3d = self.create_publisher(
            Detection3DArray,
            self.get_parameter("detections_3d_topic").value,
            reliable_qos,
        )
        self.pub_poses = self.create_publisher(
            PoseArray,
            self.get_parameter("poses_topic").value,
            reliable_qos,
        )
        self.pub_markers = self.create_publisher(
            MarkerArray,
            self.get_parameter("markers_topic").value,
            reliable_qos,
        )
        self.pub_debug = self.create_publisher(
            Image,
            self.get_parameter("debug_image_topic").value,
            sensor_qos,
        )
        self.tf_broadcaster = TransformBroadcaster(self)

        # Services for runtime control
        self.srv_reset = self.create_service(
            Trigger, "/pose_estimation/reset_tracking", self._on_reset_tracking
        )
        self.srv_toggle = self.create_service(
            SetBool, "/pose_estimation/toggle_tracking", self._on_toggle_tracking
        )

        # CameraInfo subscription (BEST_EFFORT matches both Reliable and Best-Effort camera drivers)
        cam_info_topic = self.get_parameter("camera_info_topic").value
        self.create_subscription(CameraInfo, cam_info_topic, self._on_camera_info, sensor_qos)

        # Optional external 2D detector subscription (e.g., RT-DETR)
        if self.use_external_det2d or self.pipeline_config.sam3_backend == "external_only":
            det2d_topic = self.get_parameter("external_det2d_topic").value
            self.create_subscription(
                Detection2DArray, det2d_topic, self._on_external_det2d, reliable_qos
            )
            self.get_logger().info(f"Subscribed to external 2D detections: {det2d_topic}")

        # Synchronized RGB + Aligned Depth subscribers
        rgb_topic = self.get_parameter("rgb_topic").value
        depth_topic = self.get_parameter("depth_topic").value
        queue_size = int(self.get_parameter("sync_queue_size").value)
        slop = float(self.get_parameter("sync_slop_sec").value)
        img_qos_mode = str(self.get_parameter("image_qos_reliability").value).strip().lower()
        image_qos = sensor_qos if img_qos_mode == "best_effort" else reliable_qos

        self.sub_rgb = message_filters.Subscriber(self, Image, rgb_topic, qos_profile=image_qos)
        self.sub_depth = message_filters.Subscriber(
            self, Image, depth_topic, qos_profile=image_qos
        )
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.sub_rgb, self.sub_depth], queue_size=queue_size, slop=slop
        )
        self.sync.registerCallback(self._on_rgbd)

        self.get_logger().info(
            f"SAM3+WAPR ROS 2 node ready! Listening to RGB={rgb_topic}, "
            f"Depth={depth_topic}, CameraInfo={cam_info_topic}"
        )

    def _declare_parameters(self) -> None:
        defaults = {
            "objects_config_path": "/workspace/config/objects.yaml",
            "rgb_topic": "/camera/color/image_raw",
            "depth_topic": "/camera/aligned_depth_to_color/image_raw",
            "camera_info_topic": "/camera/color/camera_info",
            "external_det2d_topic": "/detections_2d",
            "use_external_det2d": False,
            "detections_3d_topic": "/pose_estimation/detections_3d",
            "poses_topic": "/pose_estimation/poses",
            "markers_topic": "/pose_estimation/markers",
            "debug_image_topic": "/pose_estimation/debug_image",
            "publish_tf": True,
            "publish_debug_image": True,
            "publish_markers": True,
            "tf_prefix": "object_",
            "camera_frame_override": "",
            "output_frame": "",
            "depth_scale": 0.001,
            "min_depth_m": 0.05,
            "max_depth_m": 4.0,
            "sync_queue_size": 10,
            "sync_slop_sec": 0.08,
            "image_qos_reliability": "reliable",
            "sam3_backend": "sam3",
            "wapr_backend": "trt",
            "device": "cuda:0",
            "sam3_confidence_threshold": 0.45,
            "max_instances_per_object": 1,
            "num_hypotheses": 12,
            "wapr_steps": 3,
            "sapr_steps": 2,
            "tracking_sapr_steps": 2,
            "enable_unmasked_fallback": True,
            "min_mask_area_px": 200,
            "min_mask_fill_ratio": 0.18,
            "min_valid_depth_ratio": 0.25,
            "max_mask_components": 6,
            "tracking_enabled": True,
            "min_tracking_score": 0.45,
            "max_translation_jump_m": 0.35,
            "reinit_interval_frames": 0,
            "lost_frames_before_reinit": 3,
            "max_expected_extent_m": 2.0,
            "auto_scale_mm_to_m": False,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)

    def _build_pipeline_config(self) -> PipelineConfig:
        recipe = WAPRRecipeConfig(
            backend=str(self.get_parameter("wapr_backend").value),
            num_hypotheses=int(self.get_parameter("num_hypotheses").value),
            wapr_steps=int(self.get_parameter("wapr_steps").value),
            sapr_steps=int(self.get_parameter("sapr_steps").value),
            tracking_sapr_steps=int(self.get_parameter("tracking_sapr_steps").value),
            enable_unmasked_fallback=bool(self.get_parameter("enable_unmasked_fallback").value),
            min_mask_area_px=int(self.get_parameter("min_mask_area_px").value),
            min_mask_fill_ratio=float(self.get_parameter("min_mask_fill_ratio").value),
            min_valid_depth_ratio=float(self.get_parameter("min_valid_depth_ratio").value),
            max_mask_components=int(self.get_parameter("max_mask_components").value),
        )
        tracking = TrackingConfig(
            enabled=bool(self.get_parameter("tracking_enabled").value),
            min_tracking_score=float(self.get_parameter("min_tracking_score").value),
            max_translation_jump_m=float(self.get_parameter("max_translation_jump_m").value),
            reinit_interval_frames=int(self.get_parameter("reinit_interval_frames").value),
            lost_frames_before_reinit=int(self.get_parameter("lost_frames_before_reinit").value),
        )
        return PipelineConfig(
            sam3_backend=str(self.get_parameter("sam3_backend").value),
            device=str(self.get_parameter("device").value),
            sam3_confidence_threshold=float(self.get_parameter("sam3_confidence_threshold").value),
            max_instances_per_object=int(self.get_parameter("max_instances_per_object").value),
            min_depth_m=float(self.get_parameter("min_depth_m").value),
            max_depth_m=float(self.get_parameter("max_depth_m").value),
            max_expected_extent_m=float(self.get_parameter("max_expected_extent_m").value),
            auto_scale_mm_to_m=bool(self.get_parameter("auto_scale_mm_to_m").value),
            recipe=recipe,
            tracking=tracking,
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        parsed = parse_camera_info_k(list(msg.k))
        if parsed is None:
            return
        new_k = np.asarray(parsed, dtype=np.float64)
        if self._K is None:
            self.get_logger().info(
                f"Received camera intrinsics K: fx={new_k[0, 0]:.1f}, fy={new_k[1, 1]:.1f}, "
                f"cx={new_k[0, 2]:.1f}, cy={new_k[1, 2]:.1f}"
            )
        self._K = new_k

    def _on_external_det2d(self, msg: Detection2DArray) -> None:
        parsed: Dict[str, List[Tuple[Tuple[int, int, int, int], float]]] = {}
        for det in msg.detections:
            if not det.results:
                continue
            best = max(det.results, key=lambda r: r.hypothesis.score)
            class_id = str(best.hypothesis.class_id)
            score = float(best.hypothesis.score)
            cx = float(det.bbox.center.position.x)
            cy = float(det.bbox.center.position.y)
            sx = float(det.bbox.size_x)
            sy = float(det.bbox.size_y)
            box = (
                int(round(cx - sx * 0.5)),
                int(round(cy - sy * 0.5)),
                int(round(cx + sx * 0.5)),
                int(round(cy + sy * 0.5)),
            )
            parsed.setdefault(class_id, []).append((box, score))
        self._external_boxes = parsed
        self._external_boxes_stamp = time.monotonic()

    def _on_reset_tracking(self, request: Trigger.Request, response: Trigger.Response):
        del request
        cleared = self.pipeline.reset_tracking()
        response.success = True
        response.message = f"Tracking reset ({cleared} active track(s) cleared); next frame will re-localize."
        return response

    def _on_toggle_tracking(self, request: SetBool.Request, response: SetBool.Response):
        self.pipeline.set_tracking_enabled(bool(request.data))
        response.success = True
        response.message = f"Cross-frame tracking set to {request.data}."
        return response

    def _on_rgbd(self, rgb_msg: Image, depth_msg: Image) -> None:
        if self._K is None:
            self.get_logger().warn("Waiting for CameraInfo intrinsics...", throttle_duration_sec=3.0)
            return

        try:
            rgb = ros_rgb_image_to_rgb8(rgb_msg)
            depth_m = ros_depth_image_to_meters(
                depth_msg,
                depth_scale=self.depth_scale,
                min_depth_m=self.min_depth_m,
                max_depth_m=self.max_depth_m,
            )
        except Exception as exc:
            self.get_logger().error(f"Failed to decode RGB-D messages: {exc}")
            return

        if rgb.shape[:2] != depth_m.shape[:2]:
            self.get_logger().error(
                f"RGB shape {rgb.shape[:2]} != aligned depth shape {depth_m.shape[:2]}. "
                f"Ensure depth is aligned to color frame."
            )
            return

        # Use external 2D boxes only if fresh (< 0.5 s)
        ext_boxes = None
        if (time.monotonic() - self._external_boxes_stamp) < 0.5:
            ext_boxes = self._external_boxes

        try:
            results, latency_ms = self.pipeline.process_frame(
                rgb=rgb,
                depth_m=depth_m,
                K=self._K,
                external_boxes=ext_boxes,
            )
        except Exception as exc:
            self.get_logger().error(f"6D pose pipeline error: {exc}")
            return

        now_mono = time.monotonic()
        self._frame_times.append(now_mono)
        fps = 0.0
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 1e-6:
                fps = (len(self._frame_times) - 1) / span

        cam_frame = (
            self.camera_frame_override
            or rgb_msg.header.frame_id
            or "camera_color_optical_frame"
        )
        cam_header = Header(stamp=rgb_msg.header.stamp, frame_id=cam_frame)

        self._publish_results(results, cam_header)

        if self.publish_debug_image:
            overlay = render_debug_overlay(rgb, results, self._K, fps=fps, latency_ms=latency_ms)
            self.pub_debug.publish(numpy_to_ros_image(overlay, "rgb8", cam_header, image_cls=Image))

        if (now_mono - self._last_log_time) >= 2.0:
            self._last_log_time = now_mono
            summary = ", ".join(
                f"{r.object_name}[{r.mode} s={r.score:.2f} z={r.translation_m[2]:.3f}m]"
                for r in results
            ) or "none"
            self.get_logger().info(
                f"6D Pose | {fps:.1f} FPS | {latency_ms:.1f} ms | frame={self.output_frame or cam_frame} | detections: {summary}"
            )

    def _lookup_output_transform(self, cam_header: Header) -> Tuple[Header, Optional[np.ndarray]]:
        """Resolve optional TF2 transform `T_output_from_camera` for MoveIt 2 / Isaac Sim."""
        if not self.output_frame or self.output_frame == cam_header.frame_id:
            return cam_header, None

        tf_stamped = None
        try:
            tf_stamped = self.tf_buffer.lookup_transform(
                self.output_frame,
                cam_header.frame_id,
                Time.from_msg(cam_header.stamp),
                timeout=Duration(seconds=0.0),
            )
        except Exception:
            # Fallback immediately to latest available TF (zero blocking stall at 30+ FPS)
            try:
                tf_stamped = self.tf_buffer.lookup_transform(
                    self.output_frame,
                    cam_header.frame_id,
                    Time(),
                    timeout=Duration(seconds=0.0),
                )
            except Exception as exc:
                self.get_logger().warn(
                    f"TF lookup '{self.output_frame}' <- '{cam_header.frame_id}' unavailable ({exc}); "
                    f"publishing in '{cam_header.frame_id}'.",
                    throttle_duration_sec=3.0,
                )
                return cam_header, None

        tr = tf_stamped.transform.translation
        rot = tf_stamped.transform.rotation
        T_out_from_cam = xyz_quat_to_pose_matrix(
            [tr.x, tr.y, tr.z], [rot.x, rot.y, rot.z, rot.w]
        )
        out_header = Header(stamp=cam_header.stamp, frame_id=self.output_frame)
        return out_header, T_out_from_cam

    def _publish_results(self, results: List[ObjectPoseResult], cam_header: Header) -> None:
        out_header, T_out_from_cam = self._lookup_output_transform(cam_header)

        det3d_array = Detection3DArray()
        det3d_array.header = out_header

        pose_array = PoseArray()
        pose_array.header = out_header

        markers = MarkerArray()
        if self.publish_markers:
            clear_marker = Marker()
            clear_marker.header = out_header
            clear_marker.action = Marker.DELETEALL
            markers.markers.append(clear_marker)

        transforms: List[TransformStamped] = []

        for idx, res in enumerate(results):
            # Camera-frame pose (always used for TF2 child_frame to keep a single-parent TF tree)
            cam_t = res.translation_m
            cam_q = res.quaternion_xyzw

            # Output-frame pose (either camera_frame or transformed into world/base_link)
            if T_out_from_cam is not None:
                T_out_obj = T_out_from_cam @ res.pose_4x4
                out_t, out_q = pose_matrix_to_xyz_quat(T_out_obj)
            else:
                out_t, out_q = cam_t, cam_q

            pose_msg = Pose()
            pose_msg.position.x = float(out_t[0])
            pose_msg.position.y = float(out_t[1])
            pose_msg.position.z = float(out_t[2])
            pose_msg.orientation.x = float(out_q[0])
            pose_msg.orientation.y = float(out_q[1])
            pose_msg.orientation.z = float(out_q[2])
            pose_msg.orientation.w = float(out_q[3])
            pose_array.poses.append(pose_msg)

            # vision_msgs/Detection3D
            det = Detection3D()
            det.header = out_header
            det.id = f"{res.object_name}_{res.instance_id}"
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = res.class_id
            hyp.hypothesis.score = float(res.score)
            hyp.pose.pose = pose_msg
            det.results.append(hyp)
            det.bbox.center = pose_msg
            det.bbox.size.x = float(res.extents_m[0])
            det.bbox.size.y = float(res.extents_m[1])
            det.bbox.size.z = float(res.extents_m[2])
            det3d_array.detections.append(det)

            # TF2 transform (parent = camera_frame so world -> base_link -> camera -> object_* stays valid)
            if self.publish_tf:
                tf_msg = TransformStamped()
                tf_msg.header = cam_header
                tf_msg.child_frame_id = f"{self.tf_prefix}{res.object_name}_{res.instance_id}"
                tf_msg.transform.translation.x = float(cam_t[0])
                tf_msg.transform.translation.y = float(cam_t[1])
                tf_msg.transform.translation.z = float(cam_t[2])
                tf_msg.transform.rotation.x = float(cam_q[0])
                tf_msg.transform.rotation.y = float(cam_q[1])
                tf_msg.transform.rotation.z = float(cam_q[2])
                tf_msg.transform.rotation.w = float(cam_q[3])
                transforms.append(tf_msg)

            # RViz2 Markers (3D oriented bounding box + label)
            if self.publish_markers:
                box_m = Marker()
                box_m.header = out_header
                box_m.ns = "pose_bboxes"
                box_m.id = idx * 2
                box_m.type = Marker.CUBE
                box_m.action = Marker.ADD
                box_m.pose = pose_msg
                box_m.scale.x = float(res.extents_m[0])
                box_m.scale.y = float(res.extents_m[1])
                box_m.scale.z = float(res.extents_m[2])
                if res.used_unmasked_fallback:
                    box_m.color.r, box_m.color.g, box_m.color.b = 1.0, 0.67, 0.25
                elif res.mode == "TRACK":
                    box_m.color.r, box_m.color.g, box_m.color.b = 0.0, 0.9, 0.46
                else:
                    box_m.color.r, box_m.color.g, box_m.color.b = 0.25, 0.77, 1.0
                box_m.color.a = 0.35
                markers.markers.append(box_m)

                txt_m = Marker()
                txt_m.header = out_header
                txt_m.ns = "pose_labels"
                txt_m.id = idx * 2 + 1
                txt_m.type = Marker.TEXT_VIEW_FACING
                txt_m.action = Marker.ADD
                txt_m.pose.position.x = pose_msg.position.x
                txt_m.pose.position.y = pose_msg.position.y
                txt_m.pose.position.z = pose_msg.position.z + float(res.extents_m[2]) * 0.85
                txt_m.pose.orientation.w = 1.0
                txt_m.scale.z = 0.035
                txt_m.color.r, txt_m.color.g, txt_m.color.b, txt_m.color.a = 1.0, 1.0, 1.0, 1.0
                txt_m.text = f"{res.object_name} ({res.mode}, {res.score:.2f})"
                markers.markers.append(txt_m)

        self.pub_det3d.publish(det3d_array)
        self.pub_poses.publish(pose_array)
        if self.publish_markers:
            self.pub_markers.publish(markers)
        if transforms:
            self.tf_broadcaster.sendTransform(transforms)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = SAM3WAPRPoseNode()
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
