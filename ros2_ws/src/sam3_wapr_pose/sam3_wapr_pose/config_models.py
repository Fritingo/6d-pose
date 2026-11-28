"""Configuration models and YAML loaders for SAM 3 + WAPR 6D pose pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass(frozen=True)
class ObjectSpec:
    """Definition of a target object to detect, segment, and track in 6D."""

    name: str
    class_id: str
    text_prompt: str
    mesh_path: str
    scale: float = 1.0
    enabled: bool = True


@dataclass
class WAPRRecipeConfig:
    """Hyperparameters mirroring WAPR's 3-stage refinement & scoring recipe."""

    backend: str = "trt"  # "trt" | "torch" | "mock"
    num_hypotheses: int = 12
    wapr_steps: int = 3
    sapr_steps: int = 2
    tracking_sapr_steps: int = 2
    enable_unmasked_fallback: bool = True
    min_mask_area_px: int = 200
    min_mask_fill_ratio: float = 0.18
    min_valid_depth_ratio: float = 0.25
    max_mask_components: int = 6


@dataclass
class TrackingConfig:
    """Cross-frame tracking state machine configuration."""

    enabled: bool = True
    min_tracking_score: float = 0.45
    max_translation_jump_m: float = 0.35
    reinit_interval_frames: int = 0
    lost_frames_before_reinit: int = 3


@dataclass
class PipelineConfig:
    """End-to-end SAM 3 + WAPR pipeline configuration."""

    sam3_backend: str = "sam3"  # "sam3" | "external_only" | "mock"
    device: str = "cuda:0"
    sam3_confidence_threshold: float = 0.45
    max_instances_per_object: int = 1
    min_depth_m: float = 0.05
    max_depth_m: float = 4.0
    max_expected_extent_m: float = 2.0
    auto_scale_mm_to_m: bool = False
    recipe: WAPRRecipeConfig = field(default_factory=WAPRRecipeConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)


def load_objects_catalog(yaml_path: str | Path) -> List[ObjectSpec]:
    """Load enabled target objects from `config/objects.yaml`."""
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Objects catalog not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    entries = raw.get("objects", [])
    if not isinstance(entries, list):
        raise ValueError(f"Expected 'objects' list in {path}")

    catalog: List[ObjectSpec] = []
    seen_names: Dict[str, int] = {}
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid object entry at index {idx} in {path}")
        if not item.get("enabled", True):
            continue
        name = str(item["name"]).strip()
        if not name:
            raise ValueError(f"Object at index {idx} has empty 'name'")
        if name in seen_names:
            raise ValueError(f"Duplicate object name '{name}' in {path}")
        seen_names[name] = idx

        scale = float(item.get("scale", 1.0))
        if scale <= 0.0:
            raise ValueError(f"Object '{name}' must have positive scale, got {scale}")

        catalog.append(
            ObjectSpec(
                name=name,
                class_id=str(item.get("class_id", idx + 1)),
                text_prompt=str(item.get("text_prompt", name)),
                mesh_path=str(item["mesh_path"]),
                scale=scale,
                enabled=True,
            )
        )
    return catalog


def parse_camera_info_k(k_flat: Optional[List[float]]) -> Optional[List[List[float]]]:
    """Convert a ROS CameraInfo 9-element K array into a 3x3 list if valid."""
    if k_flat is None or len(k_flat) != 9:
        return None
    if k_flat[0] <= 0.0 or k_flat[4] <= 0.0:
        return None
    return [
        [float(k_flat[0]), float(k_flat[1]), float(k_flat[2])],
        [float(k_flat[3]), float(k_flat[4]), float(k_flat[5])],
        [float(k_flat[6]), float(k_flat[7]), float(k_flat[8])],
    ]
