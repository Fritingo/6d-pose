"""Unit tests verifying Isaac Sim 6.2 ROS 2 Bridge wire formats and TF2 frame transforms."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from sam3_wapr_pose.geometry_utils import (
    pose_matrix_to_xyz_quat,
    xyz_quat_to_pose_matrix,
)
from sam3_wapr_pose.ros_image_utils import (
    numpy_to_ros_image,
    ros_depth_image_to_meters,
    ros_rgb_image_to_rgb8,
)


@dataclass
class _FakeImageMsg:
    header: object = None
    height: int = 0
    width: int = 0
    encoding: str = ""
    is_bigendian: int = 0
    step: int = 0
    data: bytes = b""


def test_isaac_sim_rgba8_and_32fc1_inf_nan_depth_decoding():
    # Isaac Sim viewport camera often publishes rgba8 + 32FC1 meters with +inf sky & NaN holes
    rgba = np.zeros((4, 5, 4), dtype=np.uint8)
    rgba[:, :, 0] = 42
    rgba[:, :, 1] = 140
    rgba[:, :, 2] = 240
    rgba[:, :, 3] = 255
    rgb_msg = numpy_to_ros_image(rgba, "rgba8", header=None, image_cls=_FakeImageMsg)
    rgb = ros_rgb_image_to_rgb8(rgb_msg)
    assert rgb.shape == (4, 5, 3)
    assert tuple(int(v) for v in rgb[0, 0]) == (42, 140, 240)

    depth_f32 = np.array(
        [[np.inf, -np.inf, np.nan, 0.01, 0.75, 12.5]], dtype=np.float32
    )
    depth_msg = numpy_to_ros_image(depth_f32, "32FC1", header=None, image_cls=_FakeImageMsg)
    depth_m = ros_depth_image_to_meters(
        depth_msg, depth_scale=0.001, min_depth_m=0.05, max_depth_m=10.0
    )
    assert np.all(np.isfinite(depth_m))
    np.testing.assert_allclose(depth_m, [[0.0, 0.0, 0.0, 0.0, 0.75, 0.0]], atol=1e-6)


def test_world_output_frame_se3_composition():
    # Camera mounted at world (0.5, 0.0, 1.1) looking straight down (-Z_world = +Z_optical)
    R_w_c = np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
    )
    T_world_from_cam = np.eye(4, dtype=np.float64)
    T_world_from_cam[:3, :3] = R_w_c
    T_world_from_cam[:3, 3] = [0.50, 0.00, 1.10]

    # Object detected at 0.75m directly in front of optical camera -> should map to world (0.50, 0.00, 0.35)
    T_cam_from_obj = xyz_quat_to_pose_matrix([0.0, 0.0, 0.75], [0.0, 0.0, 0.0, 1.0])
    T_world_from_obj = T_world_from_cam @ T_cam_from_obj
    t_w, q_w = pose_matrix_to_xyz_quat(T_world_from_obj)
    np.testing.assert_allclose(t_w, [0.50, 0.00, 0.35], atol=1e-9)
    assert abs(np.linalg.norm(q_w) - 1.0) < 1e-9


def test_isaac_sim_yaml_overlay_valid():
    cfg_path = Path("/workspace/config/isaac_sim.yaml")
    if not cfg_path.exists():
        cfg_path = Path(__file__).resolve().parents[4] / "config" / "isaac_sim.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    params = data["sam3_wapr_pose_node"]["ros__parameters"]
    assert params["use_sim_time"] is True
    assert params["rgb_topic"] == "/rgb"
    assert params["depth_topic"] == "/depth"
    assert params["camera_info_topic"] == "/camera_info"
    assert params["output_frame"] == "world"
