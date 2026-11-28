"""Unified 4-stage SAM 3 + FRTPose-WAPR.v2 6D Pose Estimation & Tracking Pipeline.

Stages:
  Stage 0: SAM 3 Open-Vocabulary Segmentation (or external 2D box) + Mask Quality Check
  Stage 1: WAPR Wide-Angle Refinement (12 SO(3) hypotheses, 3 steps; Masked 7-ch or Unmasked 6-ch fallback)
  Stage 2: SAPR Small-Angle Refinement (2 steps, millimeter-grade alignment)
  Stage 3: WBPS Candidate Scoring & Cross-Frame Tracking State Machine (SAPR-only >30 FPS)
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from sam3_wapr_pose.backends.sam3_segmenter import BaseSegmenter, create_segmenter
from sam3_wapr_pose.backends.wapr_estimator import BasePoseEstimator, create_pose_estimator
from sam3_wapr_pose.config_models import ObjectSpec, PipelineConfig
from sam3_wapr_pose.geometry_utils import (
    analyze_mask_quality,
    bbox_3d_corners,
    clamp_bbox_xyxy,
    pose_matrix_to_xyz_quat,
    project_points,
)
from sam3_wapr_pose.mesh_manager import MeshManager, PreparedObjectMesh

logger = logging.getLogger(__name__)


@dataclass
class ObjectPoseResult:
    """Complete 6D pose output for a single object instance in one frame."""

    object_name: str
    class_id: str
    instance_id: int
    pose_4x4: np.ndarray
    translation_m: np.ndarray
    quaternion_xyzw: np.ndarray
    score: float
    mode: str  # "LOCALIZE" | "TRACK"
    used_unmasked_fallback: bool
    mask_quality_reason: str
    bbox_xyxy: Optional[Tuple[int, int, int, int]]
    mask: Optional[np.ndarray]
    bbox_3d_min: np.ndarray
    bbox_3d_max: np.ndarray
    extents_m: np.ndarray
    diameter_m: float
    latency_ms: float


@dataclass
class _TrackState:
    last_pose_4x4: np.ndarray
    last_score: float
    frames_tracked: int = 0
    lost_frames: int = 0


class SAM3WAPR6DPipeline:
    """Thread-safe orchestrator combining SAM 3 segmentation with WAPR 6D pose/tracking."""

    def __init__(
        self,
        config: PipelineConfig,
        specs: List[ObjectSpec],
        segmenter: Optional[BaseSegmenter] = None,
        estimator: Optional[BasePoseEstimator] = None,
    ) -> None:
        self.config = config
        self.specs = list(specs)
        self._specs_by_name: Dict[str, ObjectSpec] = {s.name: s for s in self.specs}
        self._lock = threading.RLock()

        allow_primitive = (
            config.recipe.backend.lower() == "mock" or config.sam3_backend.lower() == "mock"
        )
        self.mesh_manager = MeshManager(
            max_expected_extent_m=config.max_expected_extent_m,
            auto_scale_mm_to_m=config.auto_scale_mm_to_m,
            allow_fallback_primitive=allow_primitive,
        )
        self.meshes: Dict[str, PreparedObjectMesh] = self.mesh_manager.load_catalog(self.specs)

        self.segmenter: BaseSegmenter = segmenter or create_segmenter(
            backend=config.sam3_backend,
            device=config.device,
            confidence_threshold=config.sam3_confidence_threshold,
            max_instances_per_object=config.max_instances_per_object,
        )
        self.estimator: BasePoseEstimator = estimator or create_pose_estimator(
            recipe=config.recipe,
            device=config.device,
        )
        self.estimator.prepare_meshes(self.meshes)

        self._tracks: Dict[str, _TrackState] = {}
        self._tracking_enabled = bool(config.tracking.enabled)

    def reset_tracking(self) -> int:
        """Clear all active object tracks so the next frame performs full localization."""
        with self._lock:
            count = len(self._tracks)
            self._tracks.clear()
            logger.info("Tracking state reset (%d active track(s) cleared).", count)
            return count

    def set_tracking_enabled(self, enabled: bool) -> None:
        """Toggle between continuous SAPR tracking mode and per-frame full localization."""
        with self._lock:
            self._tracking_enabled = bool(enabled)
            if not self._tracking_enabled:
                self._tracks.clear()
            logger.info("Cross-frame tracking set to %s.", self._tracking_enabled)

    @property
    def tracking_enabled(self) -> bool:
        with self._lock:
            return self._tracking_enabled

    def process_frame(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        external_boxes: Optional[Dict[str, List[Tuple[Tuple[int, int, int, int], float]]]] = None,
    ) -> Tuple[List[ObjectPoseResult], float]:
        """Run one RGB-D frame through Tracking and/or SAM 3 + WAPR Localization."""
        t_start = time.perf_counter()
        results: List[ObjectPoseResult] = []
        specs_to_localize: List[ObjectSpec] = []

        with self._lock:
            tracking_on = self._tracking_enabled
            for spec in self.specs:
                track = self._tracks.get(spec.name)
                should_track = (
                    tracking_on
                    and track is not None
                    and (
                        self.config.tracking.reinit_interval_frames <= 0
                        or track.frames_tracked < self.config.tracking.reinit_interval_frames
                    )
                )

                if should_track:
                    tracked = self._attempt_track(spec, track, rgb, depth_m, K)
                    if tracked is not None:
                        results.append(tracked)
                        continue
                    # Track failed on this frame
                    track.lost_frames += 1
                    if track.lost_frames < self.config.tracking.lost_frames_before_reinit:
                        continue
                    logger.info(
                        "Track lost for '%s' after %d frame(s); triggering re-localization.",
                        spec.name,
                        track.lost_frames,
                    )
                    self._tracks.pop(spec.name, None)

                specs_to_localize.append(spec)

            # Stage 0 + Stages 1-3 for any object not actively tracked
            if specs_to_localize:
                detections_2d = self.segmenter.segment(
                    rgb=rgb,
                    specs=specs_to_localize,
                    depth_m=depth_m,
                    external_boxes=external_boxes,
                )
                instance_counters: Dict[str, int] = {}
                for det in detections_2d:
                    prepared = self.meshes.get(det.object_name)
                    if prepared is None:
                        continue

                    quality = analyze_mask_quality(
                        mask=det.mask,
                        bbox_xyxy=det.bbox_xyxy,
                        depth_m=depth_m,
                        min_area_px=self.config.recipe.min_mask_area_px,
                        min_fill_ratio=self.config.recipe.min_mask_fill_ratio,
                        min_valid_depth_ratio=self.config.recipe.min_valid_depth_ratio,
                        max_components=self.config.recipe.max_mask_components,
                    )
                    use_unmasked = False
                    if not quality.usable:
                        if self.config.recipe.enable_unmasked_fallback:
                            use_unmasked = True
                            logger.debug(
                                "Mask quality degraded for '%s' (%s) -> falling back to Unmasked WAPR.",
                                det.object_name,
                                quality.reason,
                            )
                        else:
                            logger.debug(
                                "Skipping '%s': unusable mask (%s) and unmasked fallback disabled.",
                                det.object_name,
                                quality.reason,
                            )
                            continue

                    est = self.estimator.localize(
                        rgb=rgb,
                        depth_m=depth_m,
                        K=K,
                        prepared_mesh=prepared,
                        mask=None if use_unmasked else det.mask,
                        bbox_xyxy=det.bbox_xyxy,
                        used_unmasked_fallback=use_unmasked,
                        mask_quality_reason=quality.reason,
                    )
                    if est is None:
                        continue

                    inst_id = instance_counters.get(det.object_name, 0)
                    instance_counters[det.object_name] = inst_id + 1

                    # Seed tracking state from primary instance when tracking is enabled
                    if tracking_on and inst_id == 0 and est.score >= self.config.tracking.min_tracking_score:
                        self._tracks[det.object_name] = _TrackState(
                            last_pose_4x4=est.pose_4x4.copy(),
                            last_score=est.score,
                            frames_tracked=0,
                            lost_frames=0,
                        )

                    t_vec, q_xyzw = pose_matrix_to_xyz_quat(est.pose_4x4)
                    results.append(
                        ObjectPoseResult(
                            object_name=det.object_name,
                            class_id=det.class_id,
                            instance_id=inst_id,
                            pose_4x4=est.pose_4x4,
                            translation_m=t_vec,
                            quaternion_xyzw=q_xyzw,
                            score=est.score,
                            mode=est.mode,
                            used_unmasked_fallback=est.used_unmasked_fallback,
                            mask_quality_reason=est.mask_quality_reason,
                            bbox_xyxy=det.bbox_xyxy,
                            mask=det.mask,
                            bbox_3d_min=prepared.bbox_min,
                            bbox_3d_max=prepared.bbox_max,
                            extents_m=prepared.extents_m,
                            diameter_m=prepared.diameter_m,
                            latency_ms=est.latency_ms,
                        )
                    )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return results, total_ms

    def _attempt_track(
        self,
        spec: ObjectSpec,
        track: _TrackState,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
    ) -> Optional[ObjectPoseResult]:
        prepared = self.meshes[spec.name]
        est = self.estimator.track(
            rgb=rgb,
            depth_m=depth_m,
            K=K,
            prepared_mesh=prepared,
            prev_pose_4x4=track.last_pose_4x4,
        )
        if est is None:
            return None

        # Reject low-confidence or physically impossible translation jumps
        if est.score < self.config.tracking.min_tracking_score:
            return None
        jump_m = float(np.linalg.norm(est.pose_4x4[:3, 3] - track.last_pose_4x4[:3, 3]))
        if jump_m > self.config.tracking.max_translation_jump_m:
            logger.warning(
                "Tracking jump rejected for '%s': %.3f m > max %.3f m",
                spec.name,
                jump_m,
                self.config.tracking.max_translation_jump_m,
            )
            return None

        track.last_pose_4x4 = est.pose_4x4.copy()
        track.last_score = est.score
        track.frames_tracked += 1
        track.lost_frames = 0

        # Project 3D bounding box to produce an up-to-date 2D bbox during tracking
        h, w = rgb.shape[:2]
        corners_2d = project_points(
            bbox_3d_corners(prepared.bbox_min, prepared.bbox_max), est.pose_4x4, K
        )
        proj_box = clamp_bbox_xyxy(
            (
                float(corners_2d[:, 0].min()),
                float(corners_2d[:, 1].min()),
                float(corners_2d[:, 0].max()),
                float(corners_2d[:, 1].max()),
            ),
            w,
            h,
        )
        t_vec, q_xyzw = pose_matrix_to_xyz_quat(est.pose_4x4)
        return ObjectPoseResult(
            object_name=spec.name,
            class_id=spec.class_id,
            instance_id=0,
            pose_4x4=est.pose_4x4,
            translation_m=t_vec,
            quaternion_xyzw=q_xyzw,
            score=est.score,
            mode="TRACK",
            used_unmasked_fallback=False,
            mask_quality_reason="tracking",
            bbox_xyxy=proj_box,
            mask=None,
            bbox_3d_min=prepared.bbox_min,
            bbox_3d_max=prepared.bbox_max,
            extents_m=prepared.extents_m,
            diameter_m=prepared.diameter_m,
            latency_ms=est.latency_ms,
        )
