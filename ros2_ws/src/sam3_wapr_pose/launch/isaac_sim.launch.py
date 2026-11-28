"""ROS 2 Launch file for NVIDIA Isaac Sim 6.2 + Fritingo/robot-infra integration."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    params_file = LaunchConfiguration("params_file")
    isaac_params_file = LaunchConfiguration("isaac_params_file")
    objects_config = LaunchConfiguration("objects_config")
    use_sim_time = LaunchConfiguration("use_sim_time")
    sam3_backend = LaunchConfiguration("sam3_backend")
    wapr_backend = LaunchConfiguration("wapr_backend")
    rgb_topic = LaunchConfiguration("rgb_topic")
    depth_topic = LaunchConfiguration("depth_topic")
    camera_info_topic = LaunchConfiguration("camera_info_topic")
    output_frame = LaunchConfiguration("output_frame")
    publish_debug_image = LaunchConfiguration("publish_debug_image")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value="/workspace/config/pipeline.yaml",
                description="Base ROS 2 pipeline parameter YAML.",
            ),
            DeclareLaunchArgument(
                "isaac_params_file",
                default_value="/workspace/config/isaac_sim.yaml",
                description="Isaac Sim 6.2 parameter overlay YAML.",
            ),
            DeclareLaunchArgument(
                "objects_config",
                default_value="/workspace/config/objects.yaml",
                description="Metric CAD object catalog YAML.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Synchronize node and TF2 with Isaac Sim /clock.",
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
                default_value="/rgb",
                description="Isaac Sim ROS2CameraHelper RGB topic.",
            ),
            DeclareLaunchArgument(
                "depth_topic",
                default_value="/depth",
                description="Isaac Sim ROS2CameraHelper 32FC1 depth topic (meters).",
            ),
            DeclareLaunchArgument(
                "camera_info_topic",
                default_value="/camera_info",
                description="Isaac Sim ROS2CameraHelper CameraInfo topic.",
            ),
            DeclareLaunchArgument(
                "output_frame",
                default_value="world",
                description="Target frame for Detection3DArray/PoseArray/Markers (e.g. world or base_link).",
            ),
            DeclareLaunchArgument(
                "publish_debug_image",
                default_value="true",
                description="Set false to save bandwidth when bridging over robot-infra /zenoh WSS.",
            ),
            Node(
                package="sam3_wapr_pose",
                executable="pose_node",
                name="sam3_wapr_pose_node",
                output="screen",
                emulate_tty=True,
                parameters=[
                    params_file,
                    isaac_params_file,
                    {
                        "use_sim_time": use_sim_time,
                        "objects_config_path": objects_config,
                        "sam3_backend": sam3_backend,
                        "wapr_backend": wapr_backend,
                        "rgb_topic": rgb_topic,
                        "depth_topic": depth_topic,
                        "camera_info_topic": camera_info_topic,
                        "output_frame": output_frame,
                        "publish_debug_image": publish_debug_image,
                    },
                ],
            ),
        ]
    )
