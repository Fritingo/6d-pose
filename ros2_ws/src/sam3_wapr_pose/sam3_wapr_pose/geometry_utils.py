"""3D geometry, rotation conversions, mask quality analysis, and debug rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional fallback for minimal test envs
    cv2 = None


@dataclass(frozen=True)
class MaskQualityReport:
    """Result of evaluating a 2D segmentation mask before Stage 1 (WAPR)."""

    usable: bool
    area_px: int
    fill_ratio: float
    valid_depth_ratio: float
    num_components: int
    reason: str


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [x, y, z, w] (ROS convention)."""
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got {R.shape}")

    # Re-orthonormalize via SVD for numerical safety
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt

    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([x, y, z, w], dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q /= norm
    if q[3] < 0.0:
        q = -q
    return q


def quaternion_to_rotation_matrix(q: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion [x, y, z, w] to a 3x3 rotation matrix."""
    x, y, z, w = [float(v) for v in q]
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_matrix_to_xyz_quat(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract translation (3,) and unit quaternion [x, y, z, w] from 4x4 SE(3)."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) SE(3) matrix, got {T.shape}")
    t = T[:3, 3].copy()
    q = rotation_matrix_to_quaternion(T[:3, :3])
    return t, q


def xyz_quat_to_pose_matrix(t: Sequence[float], q: Sequence[float]) -> np.ndarray:
    """Construct a 4x4 SE(3) pose matrix from translation (3,) and quaternion [x,y,z,w]."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quaternion_to_rotation_matrix(q)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def mask_to_bbox_xyxy(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Compute tight [x1, y1, x2, y2] bounding box from a 2D boolean mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def clamp_bbox_xyxy(
    bbox_xyxy: Sequence[float], width: int, height: int
) -> Tuple[int, int, int, int]:
    """Clamp [x1, y1, x2, y2] within image bounds."""
    x1 = max(0, min(width - 1, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(height - 1, int(round(bbox_xyxy[1]))))
    x2 = max(x1 + 1, min(width, int(round(bbox_xyxy[2]))))
    y2 = max(y1 + 1, min(height, int(round(bbox_xyxy[3]))))
    return x1, y1, x2, y2


def analyze_mask_quality(
    mask: Optional[np.ndarray],
    bbox_xyxy: Tuple[int, int, int, int],
    depth_m: np.ndarray,
    min_area_px: int = 200,
    min_fill_ratio: float = 0.18,
    min_valid_depth_ratio: float = 0.25,
    max_components: int = 6,
) -> MaskQualityReport:
    """Inspect a SAM 3 mask for fragmentation or reflection holes.

    If the mask is missing, sparse, heavily fragmented, or lacks valid depth,
    the pipeline automatically falls back to Unmasked WAPR (`wapr_wo_mask`)
    using the 2D bounding box instead.
    """
    if mask is None:
        return MaskQualityReport(False, 0, 0.0, 0.0, 0, "no_mask_provided")

    mask_bool = np.asarray(mask, dtype=bool)
    area_px = int(mask_bool.sum())
    if area_px < min_area_px:
        return MaskQualityReport(
            False, area_px, 0.0, 0.0, 0, f"area_too_small({area_px}<{min_area_px})"
        )

    x1, y1, x2, y2 = bbox_xyxy
    bbox_area = max(1, (x2 - x1) * (y2 - y1))
    fill_ratio = float(area_px) / float(bbox_area)

    valid_depth_in_mask = int((depth_m[mask_bool] > 0.0).sum())
    valid_depth_ratio = float(valid_depth_in_mask) / float(area_px)

    num_components = 1
    if cv2 is not None:
        num_labels, _ = cv2.connectedComponents(mask_bool.astype(np.uint8), connectivity=8)
        num_components = max(0, int(num_labels) - 1)

    if fill_ratio < min_fill_ratio:
        return MaskQualityReport(
            False,
            area_px,
            fill_ratio,
            valid_depth_ratio,
            num_components,
            f"sparse_mask(fill={fill_ratio:.2f}<{min_fill_ratio:.2f})",
        )
    if valid_depth_ratio < min_valid_depth_ratio:
        return MaskQualityReport(
            False,
            area_px,
            fill_ratio,
            valid_depth_ratio,
            num_components,
            f"low_valid_depth({valid_depth_ratio:.2f}<{min_valid_depth_ratio:.2f})",
        )
    if num_components > max_components:
        return MaskQualityReport(
            False,
            area_px,
            fill_ratio,
            valid_depth_ratio,
            num_components,
            f"fragmented_mask(components={num_components}>{max_components})",
        )

    return MaskQualityReport(
        True, area_px, fill_ratio, valid_depth_ratio, num_components, "ok"
    )


def estimate_initial_translation_from_depth(
    depth_m: np.ndarray,
    K: np.ndarray,
    mask: Optional[np.ndarray] = None,
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[np.ndarray]:
    """Stage 0 translation seeding via median depth backprojection: t0 = z * K^-1 [u, v, 1]^T."""
    h, w = depth_m.shape[:2]
    if mask is not None and np.any(mask):
        region = np.asarray(mask, dtype=bool)
    elif bbox_xyxy is not None:
        x1, y1, x2, y2 = clamp_bbox_xyxy(bbox_xyxy, w, h)
        region = np.zeros((h, w), dtype=bool)
        # Use central 70% of box when unmasked to avoid background leakage
        dx = int((x2 - x1) * 0.15)
        dy = int((y2 - y1) * 0.15)
        region[y1 + dy : max(y1 + dy + 1, y2 - dy), x1 + dx : max(x1 + dx + 1, x2 - dx)] = True
    else:
        return None

    valid = region & np.isfinite(depth_m) & (depth_m > 0.0)
    ys, xs = np.nonzero(valid)
    if xs.size == 0:
        return None

    zs = depth_m[ys, xs]
    z_med = float(np.median(zs))
    u_med = float(np.median(xs))
    v_med = float(np.median(ys))

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        return None

    x_m = (u_med - cx) * z_med / fx
    y_m = (v_med - cy) * z_med / fy
    return np.array([x_m, y_m, z_med], dtype=np.float64)


def bbox_3d_corners(bbox_min: np.ndarray, bbox_max: np.ndarray) -> np.ndarray:
    """Return the 8 corners of an axis-aligned 3D bounding box (shape 8x3)."""
    x0, y0, z0 = [float(v) for v in bbox_min]
    x1, y1, z1 = [float(v) for v in bbox_max]
    return np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )


def project_points(points_obj: np.ndarray, T_obj_to_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project Nx3 points in object frame into Nx2 image pixel coordinates."""
    pts = np.asarray(points_obj, dtype=np.float64)
    pts_cam = (T_obj_to_cam[:3, :3] @ pts.T).T + T_obj_to_cam[:3, 3]
    z = np.clip(pts_cam[:, 2:3], 1e-4, None)
    uvw = (K @ pts_cam.T).T
    return uvw[:, :2] / z


_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def render_debug_overlay(
    rgb: np.ndarray,
    results: Iterable,
    K: np.ndarray,
    fps: float,
    latency_ms: float,
) -> np.ndarray:
    """Draw masks, 2D boxes, projected 3D CAD bounding boxes, axes, and HUD onto RGB."""
    canvas = rgb.copy()
    if cv2 is None:
        return canvas

    h, w = canvas.shape[:2]

    for res in results:
        color = (0, 230, 118) if res.mode == "TRACK" else (64, 196, 255)
        if res.used_unmasked_fallback:
            color = (255, 171, 64)

        # 1. Translucent SAM 3 mask overlay
        if res.mask is not None and res.mask.shape == (h, w):
            overlay = canvas.copy()
            overlay[res.mask] = (
                (0.55 * overlay[res.mask] + 0.45 * np.array(color, dtype=np.float32)).astype(np.uint8)
            )
            canvas = overlay

        # 2. 2D detection bounding box
        if res.bbox_xyxy is not None:
            x1, y1, x2, y2 = [int(v) for v in res.bbox_xyxy]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

        # 3. Projected 3D bounding box
        if res.bbox_3d_min is not None and res.bbox_3d_max is not None:
            corners_3d = bbox_3d_corners(res.bbox_3d_min, res.bbox_3d_max)
            pts_2d = project_points(corners_3d, res.pose_4x4, K).astype(np.int32)
            for i, j in _BOX_EDGES:
                cv2.line(canvas, tuple(pts_2d[i]), tuple(pts_2d[j]), color, 2, cv2.LINE_AA)

        # 4. 3D RGB=XYZ coordinate axes (length scaled to object size)
        axis_len = float(max(0.04, min(0.15, (res.diameter_m or 0.12) * 0.6)))
        axes_3d = np.array(
            [[0.0, 0.0, 0.0], [axis_len, 0.0, 0.0], [0.0, axis_len, 0.0], [0.0, 0.0, axis_len]],
            dtype=np.float64,
        )
        axes_2d = project_points(axes_3d, res.pose_4x4, K).astype(np.int32)
        origin = tuple(axes_2d[0])
        cv2.line(canvas, origin, tuple(axes_2d[1]), (255, 50, 50), 3, cv2.LINE_AA)   # X = Red
        cv2.line(canvas, origin, tuple(axes_2d[2]), (50, 255, 50), 3, cv2.LINE_AA)   # Y = Green
        cv2.line(canvas, origin, tuple(axes_2d[3]), (50, 120, 255), 3, cv2.LINE_AA)  # Z = Blue

        # 5. Object label
        label = f"{res.object_name} [{res.mode}] s={res.score:.2f} z={res.pose_4x4[2, 3]:.2f}m"
        if res.used_unmasked_fallback:
            label += " (UNMASKED)"
        tx = max(6, min(w - 260, int(origin[0]) - 20))
        ty = max(24, min(h - 10, int(origin[1]) - 12))
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # Top-left HUD banner
    hud = f"SAM3+WAPR.v2 | {fps:4.1f} FPS | {latency_ms:5.1f} ms"
    cv2.rectangle(canvas, (0, 0), (380, 28), (20, 24, 30), -1)
    cv2.putText(canvas, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 255), 1, cv2.LINE_AA)
    return canvas
