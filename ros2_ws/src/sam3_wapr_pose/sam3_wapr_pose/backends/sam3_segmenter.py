"""Stage 0: 2D detection & open-vocabulary segmentation backends (Meta SAM 3 + Mock)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from sam3_wapr_pose.config_models import ObjectSpec
from sam3_wapr_pose.geometry_utils import clamp_bbox_xyxy, mask_to_bbox_xyxy

logger = logging.getLogger(__name__)


@dataclass
class Detection2DResult:
    """Output of Stage 0 for a single detected target instance."""

    object_name: str
    class_id: str
    score: float
    bbox_xyxy: Tuple[int, int, int, int]
    mask: Optional[np.ndarray]  # HxW bool or None (triggers Unmasked WAPR)
    source: str = "sam3"


class BaseSegmenter(ABC):
    """Abstract interface for Stage 0 (2D mask/box extraction)."""

    @abstractmethod
    def segment(
        self,
        rgb: np.ndarray,
        specs: List[ObjectSpec],
        depth_m: Optional[np.ndarray] = None,
        external_boxes: Optional[Dict[str, List[Tuple[Tuple[int, int, int, int], float]]]] = None,
    ) -> List[Detection2DResult]:
        """Run 2D segmentation / detection for the requested target objects."""


class SAM3Segmenter(BaseSegmenter):
    """Official Meta SAM 3 (`facebookresearch/sam3`) image segmenter.

    Encodes each RGB frame ONCE via `Sam3Processor.set_image(image)` and then
    queries each configured object's `text_prompt` via `set_text_prompt`.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        confidence_threshold: float = 0.45,
        max_instances_per_object: int = 1,
    ) -> None:
        self.device = device
        self.confidence_threshold = float(confidence_threshold)
        self.max_instances_per_object = max(1, int(max_instances_per_object))
        self._model = None
        self._processor = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
        except ImportError as exc:
            raise RuntimeError(
                "SAM 3 package (`facebookresearch/sam3`) is not installed. "
                "Build Docker with INSTALL_UPSTREAM_MODELS=1 or use `sam3_backend:=mock`."
            ) from exc

        logger.info("Loading Meta SAM 3 image model on %s ...", self.device)
        # Try passing device when supported; fall back to default builder signature
        try:
            self._model = build_sam3_image_model(device=self.device)
        except TypeError:
            self._model = build_sam3_image_model()
            if hasattr(self._model, "to"):
                self._model = self._model.to(self.device)

        try:
            self._processor = Sam3Processor(
                self._model, confidence_threshold=self.confidence_threshold
            )
        except TypeError:
            self._processor = Sam3Processor(self._model)

        self._torch = torch
        logger.info("SAM 3 initialized successfully (threshold=%.2f).", self.confidence_threshold)

    def segment(
        self,
        rgb: np.ndarray,
        specs: List[ObjectSpec],
        depth_m: Optional[np.ndarray] = None,
        external_boxes: Optional[Dict[str, List[Tuple[Tuple[int, int, int, int], float]]]] = None,
    ) -> List[Detection2DResult]:
        h, w = rgb.shape[:2]
        pil_img = Image.fromarray(rgb, mode="RGB")
        detections: List[Detection2DResult] = []

        with self._torch.inference_mode():
            inference_state = self._processor.set_image(pil_img)

            for spec in specs:
                # Reset per-prompt buffers while keeping encoded image features cached
                if hasattr(self._processor, "reset_all_prompts"):
                    self._processor.reset_all_prompts(inference_state)

                # Optional: if external 2D box is supplied and processor supports geometric prompt
                ext_list = (external_boxes or {}).get(spec.name) or (external_boxes or {}).get(
                    spec.class_id
                )
                if ext_list and hasattr(self._processor, "add_geometric_prompt"):
                    for box_xyxy, ext_score in ext_list[: self.max_instances_per_object]:
                        if hasattr(self._processor, "reset_all_prompts"):
                            self._processor.reset_all_prompts(inference_state)
                        output = self._run_box_prompt(inference_state, box_xyxy, w, h)
                        parsed = self._extract_top_detections(
                            output, spec, w, h, fallback_box=box_xyxy, fallback_score=ext_score
                        )
                        detections.extend(parsed)
                    continue

                output = self._processor.set_text_prompt(
                    state=inference_state, prompt=spec.text_prompt
                )
                detections.extend(self._extract_top_detections(output, spec, w, h))

        return detections

    def _run_box_prompt(
        self,
        inference_state,
        box_xyxy: Tuple[int, int, int, int],
        width: int,
        height: int,
    ):
        x1, y1, x2, y2 = clamp_bbox_xyxy(box_xyxy, width, height)
        cx = ((x1 + x2) * 0.5) / float(width)
        cy = ((y1 + y2) * 0.5) / float(height)
        bw = (x2 - x1) / float(width)
        bh = (y2 - y1) / float(height)
        return self._processor.add_geometric_prompt(
            box=[cx, cy, bw, bh], label=True, state=inference_state
        )

    def _extract_top_detections(
        self,
        output: dict,
        spec: ObjectSpec,
        width: int,
        height: int,
        fallback_box: Optional[Tuple[int, int, int, int]] = None,
        fallback_score: float = 0.5,
    ) -> List[Detection2DResult]:
        raw_masks = output.get("masks")
        raw_boxes = output.get("boxes")
        raw_scores = output.get("scores")

        if raw_scores is None or len(raw_scores) == 0:
            if fallback_box is not None:
                return [
                    Detection2DResult(
                        object_name=spec.name,
                        class_id=spec.class_id,
                        score=float(fallback_score),
                        bbox_xyxy=clamp_bbox_xyxy(fallback_box, width, height),
                        mask=None,
                        source="external_det2d",
                    )
                ]
            return []

        scores_np = self._to_numpy(raw_scores).reshape(-1)
        masks_np = self._to_numpy(raw_masks) if raw_masks is not None else None
        boxes_np = self._to_numpy(raw_boxes) if raw_boxes is not None else None

        order = np.argsort(-scores_np)
        results: List[Detection2DResult] = []
        for idx in order:
            score = float(scores_np[idx])
            if score < self.confidence_threshold:
                continue

            mask_bool: Optional[np.ndarray] = None
            if masks_np is not None and idx < len(masks_np):
                m = np.squeeze(masks_np[idx])
                if m.ndim == 2:
                    if m.shape != (height, width):
                        m_img = Image.fromarray((m > 0.5).astype(np.uint8) * 255).resize(
                            (width, height), resample=Image.NEAREST
                        )
                        mask_bool = np.asarray(m_img) > 127
                    else:
                        mask_bool = m > 0.5

            bbox: Optional[Tuple[int, int, int, int]] = None
            if boxes_np is not None and idx < len(boxes_np):
                b = boxes_np[idx].reshape(-1)
                if b.size >= 4:
                    # Handle normalized [0, 1] boxes if returned
                    if float(np.max(b[:4])) <= 1.5:
                        b = np.array([b[0] * width, b[1] * height, b[2] * width, b[3] * height])
                    bbox = clamp_bbox_xyxy(b[:4], width, height)
            if bbox is None and mask_bool is not None:
                bbox = mask_to_bbox_xyxy(mask_bool)
            if bbox is None and fallback_box is not None:
                bbox = clamp_bbox_xyxy(fallback_box, width, height)
            if bbox is None:
                continue

            results.append(
                Detection2DResult(
                    object_name=spec.name,
                    class_id=spec.class_id,
                    score=score,
                    bbox_xyxy=bbox,
                    mask=mask_bool,
                    source="sam3",
                )
            )
            if len(results) >= self.max_instances_per_object:
                break

        return results

    @staticmethod
    def _to_numpy(value) -> np.ndarray:
        if hasattr(value, "detach"):
            return value.detach().float().cpu().numpy()
        return np.asarray(value)


class ExternalOnlySegmenter(BaseSegmenter):
    """Pass-through backend using external 2D detections (e.g., RT-DETR) without SAM 3.

    Returns `mask=None`, triggering WAPR's Unmasked 6-channel refinement branch.
    """

    def __init__(self, max_instances_per_object: int = 1) -> None:
        self.max_instances_per_object = max(1, int(max_instances_per_object))

    def segment(
        self,
        rgb: np.ndarray,
        specs: List[ObjectSpec],
        depth_m: Optional[np.ndarray] = None,
        external_boxes: Optional[Dict[str, List[Tuple[Tuple[int, int, int, int], float]]]] = None,
    ) -> List[Detection2DResult]:
        if not external_boxes:
            return []
        h, w = rgb.shape[:2]
        detections: List[Detection2DResult] = []
        for spec in specs:
            entries = external_boxes.get(spec.name) or external_boxes.get(spec.class_id) or []
            for box_xyxy, score in entries[: self.max_instances_per_object]:
                detections.append(
                    Detection2DResult(
                        object_name=spec.name,
                        class_id=spec.class_id,
                        score=float(score),
                        bbox_xyxy=clamp_bbox_xyxy(box_xyxy, w, h),
                        mask=None,
                        source="external_det2d",
                    )
                )
        return detections


class MockSegmenter(BaseSegmenter):
    """Zero-GPU foreground segmenter for validating Docker + ROS 2 communication end-to-end.

    Extracts the closest valid depth cluster (or bright colored foreground in RGB) so that
    `demo_rgbd_publisher` produces real moving masks and bounding boxes.
    """

    def __init__(self, confidence_threshold: float = 0.45) -> None:
        self.confidence_threshold = float(confidence_threshold)

    def segment(
        self,
        rgb: np.ndarray,
        specs: List[ObjectSpec],
        depth_m: Optional[np.ndarray] = None,
        external_boxes: Optional[Dict[str, List[Tuple[Tuple[int, int, int, int], float]]]] = None,
    ) -> List[Detection2DResult]:
        if not specs:
            return []

        h, w = rgb.shape[:2]
        mask: Optional[np.ndarray] = None

        # Prefer foreground object depth (closer than background plane)
        if depth_m is not None:
            valid = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 2.2)
            if np.any(valid):
                z_vals = depth_m[valid]
                # Use 0.2th percentile so small foreground objects (<5% of frame area) are still detected
                z_min = float(np.percentile(z_vals, 0.2))
                z_bg = float(np.percentile(z_vals, 85))
                if z_bg - z_min > 0.08:
                    mask = valid & (depth_m <= z_min + 0.25)
                else:
                    mask = valid

        if mask is None or int(mask.sum()) < 50:
            # Fallback to saturated/non-dark foreground pixels in synthetic demo image
            chroma = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
            mask = chroma > 25

        bbox = mask_to_bbox_xyxy(mask)
        if bbox is None:
            return []

        # Assign synthetic detection to the first enabled catalog object
        spec = specs[0]
        return [
            Detection2DResult(
                object_name=spec.name,
                class_id=spec.class_id,
                score=0.96,
                bbox_xyxy=bbox,
                mask=mask.astype(bool),
                source="mock",
            )
        ]


def create_segmenter(
    backend: str,
    device: str = "cuda:0",
    confidence_threshold: float = 0.45,
    max_instances_per_object: int = 1,
) -> BaseSegmenter:
    """Factory creating the configured Stage 0 segmenter backend."""
    normalized = backend.strip().lower()
    if normalized == "sam3":
        return SAM3Segmenter(
            device=device,
            confidence_threshold=confidence_threshold,
            max_instances_per_object=max_instances_per_object,
        )
    if normalized == "external_only":
        return ExternalOnlySegmenter(max_instances_per_object=max_instances_per_object)
    if normalized == "mock":
        return MockSegmenter(confidence_threshold=confidence_threshold)
    raise ValueError(
        f"Unknown sam3_backend '{backend}'. Expected one of: 'sam3', 'external_only', 'mock'."
    )
