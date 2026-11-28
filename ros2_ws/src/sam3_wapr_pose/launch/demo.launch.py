"""Zero-hardware demo launch file: synthetic RGB-D camera + mock 6D pose node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    params_file = LaunchConfiguration("params_file")
    objects_config = LaunchConfiguration("objects_config")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value="/workspace/config/pipeline.yaml",
            ),
            DeclareLaunchArgument(
                "objects_config",
                default_value="/workspace/config/objects.yaml",
            ),
            Node(
                package="sam3_wapr_pose",
                executable="demo_rgbd_publisher",
                name="demo_rgbd_publisher",
                output="screen",
                emulate_tty=True,
                parameters=[{"fps": 15.0}],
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
                        "sam3_backend": "mock",
                        "wapr_backend": "mock",
                    },
                ],
            ),
        ]
    )
