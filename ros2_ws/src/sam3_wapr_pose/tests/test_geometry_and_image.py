"""Unit tests for pure-NumPy ROS image utilities, SE(3) geometry, and mask quality guard."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from sam3_wapr_pose.geometry_utils import (
    analyze_mask_quality,
    estimate_initial_translation_from_depth,
    pose_matrix_to_xyz_quat,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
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


def test_rotation_quaternion_roundtrip():
    angles = [0.0, 0.35, -1.2, math.pi / 2.0, math.pi - 1e-3]
    for rx in angles:
        for ry in (0.0, 0.7, -0.9):
            cx, sx = math.cos(rx), math.sin(rx)
            cy, sy = math.cos(ry), math.sin(ry)
            R_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
            R_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
            R = R_y @ R_x

            q = rotation_matrix_to_quaternion(R)
            assert abs(np.linalg.norm(q) - 1.0) < 1e-9
            R_rec = quaternion_to_rotation_matrix(q)
            np.testing.assert_allclose(R_rec, R, atol=1e-7)

    T = xyz_quat_to_pose_matrix([0.12, -0.04, 0.78], rotation_matrix_to_quaternion(np.eye(3)))
    t_out, q_out = pose_matrix_to_xyz_quat(T)
    np.testing.assert_allclose(t_out, [0.12, -0.04, 0.78], atol=1e-9)
    np.testing.assert_allclose(q_out, [0.0, 0.0, 0.0, 1.0], atol=1e-9)


def test_ros_image_bgr8_with_padding_and_depth_decoding():
    # Create 4x6 BGR image with 2 extra padding bytes per row
    bgr = np.zeros((4, 6, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10   # B
    bgr[:, :, 1] = 20   # G
    bgr[:, :, 2] = 200  # R
    padded = np.hstack([bgr.reshape(4, 18), np.full((4, 2), 99, dtype=np.uint8)])

    msg = _FakeImageMsg(
        height=4,
        width=6,
        encoding="bgr8",
        is_bigendian=0,
        step=20,
        data=padded.tobytes(),
    )
    rgb = ros_rgb_image_to_rgb8(msg)
    assert rgb.shape == (4, 6, 3)
    assert int(rgb[0, 0, 0]) == 200  # R channel swapped properly
    assert int(rgb[0, 0, 2]) == 10   # B channel swapped properly

    # Test 16UC1 depth conversion (mm -> meters) with range filtering
    depth_mm = np.array([[0, 30, 800, 6000]], dtype=np.uint16)
    depth_msg = numpy_to_ros_image(depth_mm, "16UC1", header=None, image_cls=_FakeImageMsg)
    depth_m = ros_depth_image_to_meters(depth_msg, depth_scale=0.001, min_depth_m=0.05, max_depth_m=4.0)
    np.testing.assert_allclose(depth_m, [[0.0, 0.0, 0.8, 0.0]], atol=1e-6)


def test_stage0_depth_backprojection_and_mask_quality():
    h, w = 240, 320
    K = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth_m = np.full((h, w), 1.5, dtype=np.float32)

    # Place a solid foreground patch centered at (u=220, v=90), depth=0.80m
    mask = np.zeros((h, w), dtype=bool)
    mask[70:111, 200:241] = True
    depth_m[mask] = 0.80

    t0 = estimate_initial_translation_from_depth(depth_m, K, mask=mask)
    assert t0 is not None
    expected_x = (220.0 - 160.0) * 0.80 / 600.0
    expected_y = (90.0 - 120.0) * 0.80 / 600.0
    np.testing.assert_allclose(t0, [expected_x, expected_y, 0.80], atol=1e-3)

    good = analyze_mask_quality(mask, (200, 70, 241, 111), depth_m)
    assert good.usable is True

    # Sparse / reflection-corrupted mask -> should fail quality check & trigger Unmasked WAPR
    sparse_mask = np.zeros((h, w), dtype=bool)
    sparse_mask[70:111:4, 200:241:4] = True  # Very sparse fill ratio
    bad = analyze_mask_quality(sparse_mask, (200, 70, 241, 111), depth_m, min_area_px=50)
    assert bad.usable is False
