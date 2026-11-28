"""Stages 1-3: FRTPose-WAPR.v2 wide-angle refinement, SAPR tracking, and WBPS scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import inspect
import logging
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np

from sam3_wapr_pose.config_models import WAPRRecipeConfig
from sam3_wapr_pose.geometry_utils import (
    clamp_bbox_xyxy,
    estimate_initial_translation_from_depth,
)
from sam3_wapr_pose.mesh_manager import PreparedObjectMesh

logger = logging.getLogger(__name__)


@dataclass
class PoseEstimate:
    """Result returned by WAPR localization or SAPR tracking."""

    pose_4x4: np.ndarray  # (4, 4) SE(3) object-to-camera transform in meters
    score: float
    mode: str  # "LOCALIZE" | "TRACK"
    used_unmasked_fallback: bool = False
    mask_quality_reason: str = "ok"
    latency_ms: float = 0.0


class BasePoseEstimator(ABC):
    """Abstract interface for WAPR 6D pose estimation and cross-frame tracking."""

    @abstractmethod
    def prepare_meshes(self, meshes: Dict[str, PreparedObjectMesh]) -> None:
        """Register / upload metric CAD meshes to the renderer."""

    @abstractmethod
    def localize(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        prepared_mesh: PreparedObjectMesh,
        mask: Optional[np.ndarray],
        bbox_xyxy: Tuple[int, int, int, int],
        used_unmasked_fallback: bool = False,
        mask_quality_reason: str = "ok",
    ) -> Optional[PoseEstimate]:
        """Full 12-hypothesis WAPR (3 steps) -> SAPR (2 steps) -> WBPS scoring."""

    @abstractmethod
    def track(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        prepared_mesh: PreparedObjectMesh,
        prev_pose_4x4: np.ndarray,
    ) -> Optional[PoseEstimate]:
        """Single-hypothesis warm-start SAPR tracking from `prev_pose_4x4`."""


class WAPRBackendEstimator(BasePoseEstimator):
    """Production adapter for official `WangYuLin-SEU/WAPR` (`pip install wapr`).

    Supports:
    - TensorRT FP16 engines (`backend="trt"`, using `$WAPR_CACHE_DIR/weights/*.engine`)
    - PyTorch CUDA backend (`backend="torch"`, Blackwell sm_120 / CUDA 12.8)
    - Masked WAPR (7-ch) & automatic Unmasked WAPR (6-ch + 2D bbox) fallback
    - Full localization (12 hypotheses -> WAPR -> SAPR -> WBPS) & fast SAPR tracking
    """

    def __init__(self, recipe: WAPRRecipeConfig, device: str = "cuda:0") -> None:
        self.recipe = recipe
        self.device = device
        self._estimator = None
        self._wapr_prepared: Dict[str, object] = {}
        self._init_wapr()

    def _init_wapr(self) -> None:
        # Configure WAPR_BACKEND before importing wapr so recipe.resolve_backend() picks it up
        os.environ["WAPR_BACKEND"] = self.recipe.backend
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

        try:
            import torch
            from wapr import WAPREstimator
            from wapr import recipe as wapr_recipe
        except ImportError as exc:
            raise RuntimeError(
                "Official `wapr` package (`WangYuLin-SEU/WAPR`) is not installed. "
                "Build Docker with INSTALL_UPSTREAM_MODELS=1 and run `make bootstrap`, "
                "or launch with `wapr_backend:=mock` for dry-run testing."
            ) from exc

        # Apply recipe overrides where exposed by the installed wapr version
        for attr, val in (
            ("backend", self.recipe.backend),
            ("num_hypotheses", self.recipe.num_hypotheses),
            ("wapr_steps", self.recipe.wapr_steps),
            ("sapr_steps", self.recipe.sapr_steps),
            ("visualize", False),
        ):
            if hasattr(wapr_recipe, attr):
                setattr(wapr_recipe, attr, val)

        torch_device = torch.device(self.device if torch.cuda.is_available() else "cpu")
        logger.info(
            "Initializing WAPREstimator (backend=%s, device=%s, hyp=%d, wapr=%d, sapr=%d)...",
            self.recipe.backend,
            torch_device,
            self.recipe.num_hypotheses,
            self.recipe.wapr_steps,
            self.recipe.sapr_steps,
        )
        self._estimator = WAPREstimator(device=torch_device)
        self._torch = torch

    def prepare_meshes(self, meshes: Dict[str, PreparedObjectMesh]) -> None:
        self._wapr_prepared.clear()
        if not meshes:
            return

        names = list(meshes.keys())
        mesh_objs = [meshes[n].mesh for n in names]

        if hasattr(self._estimator, "prepare_meshes"):
            prepared = self._estimator.prepare_meshes(mesh_objs)
            if isinstance(prepared, dict):
                for name, obj in zip(names, prepared.values()):
                    self._wapr_prepared[name] = obj
            elif isinstance(prepared, (list, tuple)) and len(prepared) == len(names):
                for name, obj in zip(names, prepared):
                    self._wapr_prepared[name] = obj
            else:
                for name, m in meshes.items():
                    self._wapr_prepared[name] = m.mesh
        elif hasattr(self._estimator, "prepare_mesh"):
            for name, m in meshes.items():
                self._wapr_prepared[name] = self._estimator.prepare_mesh(m.mesh)
        else:
            for name, m in meshes.items():
                self._wapr_prepared[name] = m.mesh

        logger.info("Prepared %d metric CAD meshes for WAPR renderer.", len(self._wapr_prepared))

    def localize(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        prepared_mesh: PreparedObjectMesh,
        mask: Optional[np.ndarray],
        bbox_xyxy: Tuple[int, int, int, int],
        used_unmasked_fallback: bool = False,
        mask_quality_reason: str = "ok",
    ) -> Optional[PoseEstimate]:
        t0 = time.perf_counter()
        mesh_handle = self._wapr_prepared.get(prepared_mesh.spec.name, prepared_mesh.mesh)

        # Unmasked WAPR path passes mask=None and relies strictly on bbox_xyxy
        effective_mask = None if used_unmasked_fallback else mask
        result = self._dispatch_localize(
            rgb=rgb,
            depth_m=depth_m,
            K=K,
            mesh_handle=mesh_handle,
            mask=effective_mask,
            bbox_xyxy=bbox_xyxy,
        )
        if result is None:
            return None

        pose_4x4, score = result
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PoseEstimate(
            pose_4x4=pose_4x4,
            score=score,
            mode="LOCALIZE",
            used_unmasked_fallback=used_unmasked_fallback or (effective_mask is None),
            mask_quality_reason=mask_quality_reason,
            latency_ms=latency_ms,
        )

    def track(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        prepared_mesh: PreparedObjectMesh,
        prev_pose_4x4: np.ndarray,
    ) -> Optional[PoseEstimate]:
        t0 = time.perf_counter()
        mesh_handle = self._wapr_prepared.get(prepared_mesh.spec.name, prepared_mesh.mesh)

        result = self._dispatch_track(
            rgb=rgb,
            depth_m=depth_m,
            K=K,
            mesh_handle=mesh_handle,
            prev_pose_4x4=prev_pose_4x4,
        )
        if result is None:
            return None

        pose_4x4, score = result
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PoseEstimate(
            pose_4x4=pose_4x4,
            score=score,
            mode="TRACK",
            used_unmasked_fallback=False,
            mask_quality_reason="tracking",
            latency_ms=latency_ms,
        )

    def _dispatch_localize(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        mesh_handle: object,
        mask: Optional[np.ndarray],
        bbox_xyxy: Tuple[int, int, int, int],
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Invoke the installed `WAPREstimator` localization method via signature inspection."""
        candidates = ("estimate_pose_one", "estimate_one", "estimate", "estimate_pose", "register")
        method = self._find_method(candidates)
        if method is None:
            available = [m for m in dir(self._estimator) if not m.startswith("_")]
            raise RuntimeError(
                f"Could not find a localization method {candidates} on WAPREstimator. "
                f"Available public methods on installed `wapr` version: {available}"
            )

        x1, y1, x2, y2 = bbox_xyxy
        bbox_xywh = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)
        bbox_arr = np.array([x1, y1, x2, y2], dtype=np.float32)

        kw_pool = {
            "rgb": rgb,
            "image": rgb,
            "color": rgb,
            "depth": depth_m,
            "depth_m": depth_m,
            "K": K.astype(np.float32),
            "intrinsic": K.astype(np.float32),
            "intrinsics": K.astype(np.float32),
            "mesh": mesh_handle,
            "prepared_mesh": mesh_handle,
            "mask": mask,
            "ob_mask": mask,
            "bbox": bbox_arr,
            "box": bbox_arr,
            "bbox_xyxy": bbox_arr,
            "bbox_xywh": bbox_xywh,
            "num_hypotheses": self.recipe.num_hypotheses,
            "wapr_steps": self.recipe.wapr_steps,
            "sapr_steps": self.recipe.sapr_steps,
        }
        raw = self._call_with_filtered_kwargs(method, kw_pool)
        return self._unpack_pose_and_score(raw)

    def _dispatch_track(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        mesh_handle: object,
        prev_pose_4x4: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Invoke the installed `WAPREstimator` tracking/SAPR refinement method."""
        candidates = ("track_pose_one", "track_one", "track", "track_pose", "refine", "refine_sapr")
        method = self._find_method(candidates)
        if method is None:
            logger.debug("WAPREstimator has no dedicated track method; falling back to localize.")
            return None

        kw_pool = {
            "rgb": rgb,
            "image": rgb,
            "color": rgb,
            "depth": depth_m,
            "depth_m": depth_m,
            "K": K.astype(np.float32),
            "intrinsic": K.astype(np.float32),
            "intrinsics": K.astype(np.float32),
            "mesh": mesh_handle,
            "prepared_mesh": mesh_handle,
            "pose": prev_pose_4x4.astype(np.float32),
            "init_pose": prev_pose_4x4.astype(np.float32),
            "prev_pose": prev_pose_4x4.astype(np.float32),
            "T_init": prev_pose_4x4.astype(np.float32),
            "sapr_steps": self.recipe.tracking_sapr_steps,
            "num_iters": self.recipe.tracking_sapr_steps,
            "steps": self.recipe.tracking_sapr_steps,
        }
        raw = self._call_with_filtered_kwargs(method, kw_pool)
        return self._unpack_pose_and_score(raw)

    def _find_method(self, names: Tuple[str, ...]):
        for name in names:
            fn = getattr(self._estimator, name, None)
            if callable(fn):
                return fn
        return None

    @staticmethod
    def _call_with_filtered_kwargs(method, kw_pool: dict):
        sig = inspect.signature(method)
        accepted = {}
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        for param_name in sig.parameters:
            if param_name in kw_pool:
                accepted[param_name] = kw_pool[param_name]
        if not accepted and has_var_kw:
            accepted = {
                k: kw_pool[k]
                for k in ("rgb", "depth_m", "K", "mesh", "mask", "bbox")
                if k in kw_pool
            }
        return method(**accepted)

    @staticmethod
    def _unpack_pose_and_score(raw) -> Optional[Tuple[np.ndarray, float]]:
        if raw is None:
            return None

        pose = None
        score = 1.0

        if isinstance(raw, dict):
            for key in ("pose", "pose_4x4", "T_m2c", "T_o2c", "poses"):
                if key in raw and raw[key] is not None:
                    pose = raw[key]
                    break
            for key in ("score", "score_6d", "wbps_score", "confidence", "scores"):
                if key in raw and raw[key] is not None:
                    val = raw[key]
                    score = float(np.asarray(val).reshape(-1)[0])
                    break
        elif isinstance(raw, (tuple, list)):
            pose = raw[0]
            if len(raw) > 1 and raw[1] is not None:
                second = raw[1]
                if isinstance(second, (int, float, np.floating)):
                    score = float(second)
                elif isinstance(second, dict) and "score" in second:
                    score = float(second["score"])
        elif hasattr(raw, "pose"):
            pose = getattr(raw, "pose")
            score = float(getattr(raw, "score", 1.0))
        else:
            pose = raw

        if pose is None:
            return None
        if hasattr(pose, "detach"):
            pose = pose.detach().cpu().numpy()
        pose_arr = np.asarray(pose, dtype=np.float64)
        if pose_arr.ndim == 3 and pose_arr.shape[1:] == (4, 4):
            pose_arr = pose_arr[0]
        if pose_arr.shape != (4, 4):
            raise ValueError(f"Expected 4x4 pose matrix from WAPR, got shape {pose_arr.shape}")
        return pose_arr, score


class MockWAPREstimator(BasePoseEstimator):
    """Geometrically grounded mock WAPR estimator for zero-GPU Docker/ROS 2 verification.

    - Localization: computes true metric 3D translation via median depth backprojection
      and estimates a stable right-handed 3D rotation from the masked depth point cloud.
    - Tracking: warm-starts from `prev_pose_4x4`, samples depth around the projected
      previous center, and returns smoothly updated SE(3) poses at >100 FPS.
    """

    def __init__(self, recipe: WAPRRecipeConfig) -> None:
        self.recipe = recipe
        self._meshes: Dict[str, PreparedObjectMesh] = {}

    def prepare_meshes(self, meshes: Dict[str, PreparedObjectMesh]) -> None:
        self._meshes = dict(meshes)

    def localize(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        prepared_mesh: PreparedObjectMesh,
        mask: Optional[np.ndarray],
        bbox_xyxy: Tuple[int, int, int, int],
        used_unmasked_fallback: bool = False,
        mask_quality_reason: str = "ok",
    ) -> Optional[PoseEstimate]:
        t0 = time.perf_counter()
        effective_mask = None if used_unmasked_fallback else mask
        translation = estimate_initial_translation_from_depth(
            depth_m=depth_m,
            K=K,
            mask=effective_mask,
            bbox_xyxy=bbox_xyxy,
        )
        if translation is None:
            return None

        R = self._estimate_orientation_from_depth(depth_m, K, effective_mask, bbox_xyxy)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = R
        pose[:3, 3] = translation

        # Slight score penalty when falling back to unmasked mode to mirror real behavior
        score = 0.84 if used_unmasked_fallback else 0.94
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PoseEstimate(
            pose_4x4=pose,
            score=score,
            mode="LOCALIZE",
            used_unmasked_fallback=used_unmasked_fallback or (effective_mask is None),
            mask_quality_reason=mask_quality_reason,
            latency_ms=latency_ms,
        )

    def track(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        prepared_mesh: PreparedObjectMesh,
        prev_pose_4x4: np.ndarray,
    ) -> Optional[PoseEstimate]:
        t0 = time.perf_counter()
        h, w = depth_m.shape[:2]

        # Project previous 3D translation into image space to form a local tracking ROI
        prev_t = prev_pose_4x4[:3, 3]
        if prev_t[2] <= 0.05:
            return None

        u = int(round(K[0, 0] * prev_t[0] / prev_t[2] + K[0, 2]))
        v = int(round(K[1, 1] * prev_t[1] / prev_t[2] + K[1, 2]))
        if not (0 <= u < w and 0 <= v < h):
            return None

        # ROI radius scaled by projected CAD diameter
        radius_px = int(
            np.clip(
                (prepared_mesh.diameter_m * float(K[0, 0])) / max(0.15, float(prev_t[2])) * 0.65,
                24,
                min(h, w) // 2,
            )
        )
        roi_box = clamp_bbox_xyxy((u - radius_px, v - radius_px, u + radius_px, v + radius_px), w, h)
        x1, y1, x2, y2 = roi_box

        # Foreground points within +-0.20 m of previous depth
        roi_depth = depth_m[y1:y2, x1:x2]
        local_fg = (roi_depth > 0.05) & (np.abs(roi_depth - prev_t[2]) < 0.25)
        if int(local_fg.sum()) < 40:
            return None

        full_mask = np.zeros((h, w), dtype=bool)
        full_mask[y1:y2, x1:x2] = local_fg

        new_t = estimate_initial_translation_from_depth(depth_m=depth_m, K=K, mask=full_mask)
        if new_t is None:
            return None

        # Blend orientation gently with PCA estimate to simulate smooth SAPR tracking
        R_obs = self._estimate_orientation_from_depth(
            depth_m, K, full_mask, roi_box, reference_R=prev_pose_4x4[:3, :3]
        )
        R_blended = 0.65 * prev_pose_4x4[:3, :3] + 0.35 * R_obs
        u_svd, _, vt_svd = np.linalg.svd(R_blended)
        R_new = u_svd @ vt_svd
        if np.linalg.det(R_new) < 0:
            u_svd[:, -1] *= -1
            R_new = u_svd @ vt_svd

        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = R_new
        pose[:3, 3] = new_t

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PoseEstimate(
            pose_4x4=pose,
            score=0.92,
            mode="TRACK",
            used_unmasked_fallback=False,
            mask_quality_reason="tracking",
            latency_ms=latency_ms,
        )

    @staticmethod
    def _estimate_orientation_from_depth(
        depth_m: np.ndarray,
        K: np.ndarray,
        mask: Optional[np.ndarray],
        bbox_xyxy: Tuple[int, int, int, int],
        reference_R: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        h, w = depth_m.shape[:2]
        if mask is not None and np.any(mask):
            valid = mask & (depth_m > 0.05)
        else:
            x1, y1, x2, y2 = clamp_bbox_xyxy(bbox_xyxy, w, h)
            valid = np.zeros((h, w), dtype=bool)
            valid[y1:y2, x1:x2] = depth_m[y1:y2, x1:x2] > 0.05

        ys, xs = np.nonzero(valid)
        if xs.size < 20:
            return np.eye(3, dtype=np.float64) if reference_R is None else reference_R.copy()

        # Subsample up to 600 points for speed
        step = max(1, xs.size // 600)
        xs = xs[::step].astype(np.float64)
        ys = ys[::step].astype(np.float64)
        zs = depth_m[ys.astype(int), xs.astype(int)].astype(np.float64)

        pts = np.stack(
            [
                (xs - K[0, 2]) * zs / K[0, 0],
                (ys - K[1, 2]) * zs / K[1, 1],
                zs,
            ],
            axis=1,
        )
        centered = pts - pts.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(1, len(centered) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Order principal axes from largest to smallest variance
        R = eigvecs[:, ::-1].copy()

        # Resolve eigenvector sign ambiguity consistently
        if reference_R is not None:
            for col in range(3):
                if float(np.dot(R[:, col], reference_R[:, col])) < 0.0:
                    R[:, col] *= -1.0
        else:
            if R[0, 0] < 0.0:
                R[:, 0] *= -1.0
            if R[1, 1] < 0.0:
                R[:, 1] *= -1.0

        if np.linalg.det(R) < 0.0:
            R[:, 2] *= -1.0
        return R


def create_pose_estimator(recipe: WAPRRecipeConfig, device: str = "cuda:0") -> BasePoseEstimator:
    """Factory creating the configured WAPR pose estimator backend."""
    normalized = recipe.backend.strip().lower()
    if normalized in ("trt", "torch"):
        return WAPRBackendEstimator(recipe=recipe, device=device)
    if normalized == "mock":
        return MockWAPREstimator(recipe=recipe)
    raise ValueError(
        f"Unknown wapr_backend '{recipe.backend}'. Expected one of: 'trt', 'torch', 'mock'."
    )
