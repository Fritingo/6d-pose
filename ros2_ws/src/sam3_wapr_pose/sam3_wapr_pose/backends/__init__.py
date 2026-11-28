"""Pluggable segmentation (SAM 3) and 6D pose refinement (WAPR) backends."""

from sam3_wapr_pose.backends.sam3_segmenter import (
    BaseSegmenter,
    Detection2DResult,
    ExternalOnlySegmenter,
    MockSegmenter,
    SAM3Segmenter,
    create_segmenter,
)
from sam3_wapr_pose.backends.wapr_estimator import (
    BasePoseEstimator,
    MockWAPREstimator,
    PoseEstimate,
    WAPRBackendEstimator,
    create_pose_estimator,
)

__all__ = [
    "BaseSegmenter",
    "Detection2DResult",
    "ExternalOnlySegmenter",
    "MockSegmenter",
    "SAM3Segmenter",
    "create_segmenter",
    "BasePoseEstimator",
    "MockWAPREstimator",
    "PoseEstimate",
    "WAPRBackendEstimator",
    "create_pose_estimator",
]
