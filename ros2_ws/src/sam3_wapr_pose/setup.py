from glob import glob
import os
from setuptools import find_packages, setup

package_name = "sam3_wapr_pose"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="6D Pose Engineering",
    maintainer_email="robotics@example.com",
    description="ROS 2 Jazzy 6D Object Pose Estimation & Tracking with SAM 3 + FRTPose-WAPR.v2",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "pose_node = sam3_wapr_pose.pose_node:main",
            "demo_rgbd_publisher = sam3_wapr_pose.demo_rgbd_publisher:main",
            "isaac_sim_mock_bridge = sam3_wapr_pose.isaac_sim_mock_bridge:main",
        ],
    },
)
