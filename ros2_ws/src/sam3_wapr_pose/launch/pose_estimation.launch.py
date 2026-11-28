"""Production ROS 2 launch file for SAM 3 + FRTPose-WAPR.v2 6D Pose Estimation."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    params_file = LaunchConfiguration("params_file")
    objects_config = LaunchConfiguration("objects_config")
    sam3_backend = LaunchConfiguration("sam3_backend")
    wapr_backend = LaunchConfiguration("wapr_backend")
    rgb_topic = LaunchConfiguration("rgb_topic")
    depth_topic = LaunchConfiguration("depth_topic")
    camera_info_topic = LaunchConfiguration("camera_info_topic")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value="/workspace/config/pipeline.yaml",
                description="Path to ROS 2 parameter YAML file.",
            ),
            DeclareLaunchArgument(
                "objects_config",
                default_value="/workspace/config/objects.yaml",
                description="Path to target CAD object catalog YAML file.",
            ),
            DeclareLaunchArgument(
                "sam3_backend",
                default_value="sam3",
                description="Stage 0 backend: sam3 | external_only | mock",
            ),
            DeclareLaunchArgument(
                "wapr_backend",
                default_value="trt",
                description="WAPR backend: trt | torch | mock",
            ),
            DeclareLaunchArgument(
                "rgb_topic",
                default_value="/camera/color/image_raw",
                description="Aligned RGB image topic.",
            ),
            DeclareLaunchArgument(
                "depth_topic",
                default_value="/camera/aligned_depth_to_color/image_raw",
                description="Aligned depth image topic (16UC1 mm or 32FC1 m).",
            ),
            DeclareLaunchArgument(
                "camera_info_topic",
                default_value="/camera/color/camera_info",
                description="Camera intrinsics topic.",
            ),
            Node(
                package="sam3_wapr_pose",
                executable="pose_node",
                name="sam3_wapr_pose_node",
                output="screen",
                emulate_tty=True,
                parameters=[
                    params_file,
                    {
                        "objects_config_path": objects_config,
                        "sam3_backend": sam3_backend,
                        "wapr_backend": wapr_backend,
                        "rgb_topic": rgb_topic,
                        "depth_topic": depth_topic,
                        "camera_info_topic": camera_info_topic,
                    },
                ],
            ),
        ]
    )
