"""End-to-end tests for SAM 3 + WAPR 4-stage pipeline, tracking FSM, and fallbacks."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from sam3_wapr_pose.backends.sam3_segmenter import BaseSegmenter, Detection2DResult
from sam3_wapr_pose.config_models import (
    ObjectSpec,
    PipelineConfig,
    TrackingConfig,
    WAPRRecipeConfig,
)
from sam3_wapr_pose.pipeline import SAM3WAPR6DPipeline


def _make_synthetic_rgbd(cx_px: int = 160, cy_px: int = 120, depth_val: float = 0.75):
    h, w = 240, 320
    K = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.full((h, w, 3), 40, dtype=np.uint8)
    depth_m = np.full((h, w), 1.60, dtype=np.float32)

    x1, x2 = cx_px - 35, cx_px + 35
    y1, y2 = cy_px - 25, cy_px + 25
    rgb[y1:y2, x1:x2] = (40, 140, 240)
    depth_m[y1:y2, x1:x2] = depth_val
    return rgb, depth_m, K


def _default_spec() -> ObjectSpec:
    return ObjectSpec(
        name="demo_box",
        class_id="1",
        text_prompt="blue box",
        mesh_path="/nonexistent/mock_demo_box.ply",
        scale=1.0,
    )


def test_localize_then_track_and_reset():
    cfg = PipelineConfig(
        sam3_backend="mock",
        recipe=WAPRRecipeConfig(backend="mock"),
        tracking=TrackingConfig(enabled=True, min_tracking_score=0.45),
    )
    pipeline = SAM3WAPR6DPipeline(config=cfg, specs=[_default_spec()])

    # Frame 1: Must run full LOCALIZE
    rgb1, depth1, K = _make_synthetic_rgbd(cx_px=160, cy_px=120, depth_val=0.75)
    res1, _ = pipeline.process_frame(rgb1, depth1, K)
    assert len(res1) == 1
    assert res1[0].mode == "LOCALIZE"
    assert abs(res1[0].translation_m[2] - 0.75) < 0.02

    # Frame 2: Slight motion -> must stay in fast TRACK mode
    rgb2, depth2, K = _make_synthetic_rgbd(cx_px=168, cy_px=122, depth_val=0.76)
    res2, _ = pipeline.process_frame(rgb2, depth2, K)
    assert len(res2) == 1
    assert res2[0].mode == "TRACK"
    assert res2[0].translation_m[0] > res1[0].translation_m[0]

    # Reset tracking -> Frame 3 must re-run LOCALIZE
    cleared = pipeline.reset_tracking()
    assert cleared == 1
    res3, _ = pipeline.process_frame(rgb2, depth2, K)
    assert len(res3) == 1
    assert res3[0].mode == "LOCALIZE"

    # Disable tracking -> Frame 4 stays LOCALIZE
    pipeline.set_tracking_enabled(False)
    res4, _ = pipeline.process_frame(rgb2, depth2, K)
    assert len(res4) == 1
    assert res4[0].mode == "LOCALIZE"


class _BrokenMaskSegmenter(BaseSegmenter):
    """Simulates reflective/occluded target where SAM produces an unusable sparse mask."""

    def segment(
        self,
        rgb: np.ndarray,
        specs: List[ObjectSpec],
        depth_m: Optional[np.ndarray] = None,
        external_boxes: Optional[Dict[str, List[Tuple[Tuple[int, int, int, int], float]]]] = None,
    ) -> List[Detection2DResult]:
        h, w = rgb.shape[:2]
        tiny_mask = np.zeros((h, w), dtype=bool)
        tiny_mask[118:122, 158:162] = True  # Only 16 pixels -> fails min_mask_area_px=200
        return [
            Detection2DResult(
                object_name=specs[0].name,
                class_id=specs[0].class_id,
                score=0.9,
                bbox_xyxy=(125, 95, 195, 145),
                mask=tiny_mask,
                source="sam3",
            )
        ]


def test_fragmented_mask_falls_back_to_unmasked_wapr():
    cfg = PipelineConfig(
        sam3_backend="mock",
        recipe=WAPRRecipeConfig(
            backend="mock",
            enable_unmasked_fallback=True,
            min_mask_area_px=200,
        ),
        tracking=TrackingConfig(enabled=False),
    )
    pipeline = SAM3WAPR6DPipeline(
        config=cfg,
        specs=[_default_spec()],
        segmenter=_BrokenMaskSegmenter(),
    )

    rgb, depth_m, K = _make_synthetic_rgbd(cx_px=160, cy_px=120, depth_val=0.75)
    res, _ = pipeline.process_frame(rgb, depth_m, K)
    assert len(res) == 1
    assert res[0].mode == "LOCALIZE"
    assert res[0].used_unmasked_fallback is True
    assert "area_too_small" in res[0].mask_quality_reason
    assert abs(res[0].translation_m[2] - 0.75) < 0.03


def test_external_det2d_only_mode():
    cfg = PipelineConfig(
        sam3_backend="external_only",
        recipe=WAPRRecipeConfig(backend="mock", enable_unmasked_fallback=True),
        tracking=TrackingConfig(enabled=False),
    )
    pipeline = SAM3WAPR6DPipeline(config=cfg, specs=[_default_spec()])
    rgb, depth_m, K = _make_synthetic_rgbd(cx_px=160, cy_px=120, depth_val=0.82)

    external_boxes = {"demo_box": [((125, 95, 195, 145), 0.88)]}
    res, _ = pipeline.process_frame(rgb, depth_m, K, external_boxes=external_boxes)
    assert len(res) == 1
    assert res[0].used_unmasked_fallback is True
    assert abs(res[0].translation_m[2] - 0.82) < 0.03
