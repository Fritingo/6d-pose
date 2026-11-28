"""Metric CAD mesh loading, mm-to-m unit guard, and geometry caching."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from sam3_wapr_pose.config_models import ObjectSpec

try:
    import trimesh  # type: ignore
except ImportError:  # pragma: no cover - allows pure-numpy unit tests without trimesh
    trimesh = None


logger = logging.getLogger(__name__)


@dataclass
class PreparedObjectMesh:
    """Loaded metric CAD mesh and derived bounding metadata."""

    spec: ObjectSpec
    mesh: object  # trimesh.Trimesh when trimesh is available
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    extents_m: np.ndarray
    center_m: np.ndarray
    diameter_m: float
    mesh_path_resolved: str
    unit_warning: Optional[str] = None


class MeshManager:
    """Loads CAD meshes in metric units (meters) with mm-scale safety checks."""

    def __init__(
        self,
        max_expected_extent_m: float = 2.0,
        auto_scale_mm_to_m: bool = False,
        allow_fallback_primitive: bool = False,
    ) -> None:
        self.max_expected_extent_m = float(max_expected_extent_m)
        self.auto_scale_mm_to_m = bool(auto_scale_mm_to_m)
        self.allow_fallback_primitive = bool(allow_fallback_primitive)
        self._meshes: Dict[str, PreparedObjectMesh] = {}

    def load_catalog(self, specs: List[ObjectSpec]) -> Dict[str, PreparedObjectMesh]:
        """Load and validate every enabled object mesh in the catalog."""
        self._meshes.clear()
        for spec in specs:
            prepared = self._load_single(spec)
            self._meshes[spec.name] = prepared
        return self._meshes

    def get(self, object_name: str) -> PreparedObjectMesh:
        return self._meshes[object_name]

    def all_meshes(self) -> Dict[str, PreparedObjectMesh]:
        return dict(self._meshes)

    def _load_single(self, spec: ObjectSpec) -> PreparedObjectMesh:
        path = Path(spec.mesh_path)
        unit_warning: Optional[str] = None

        if not path.exists():
            if not self.allow_fallback_primitive:
                raise FileNotFoundError(
                    f"CAD mesh for '{spec.name}' not found at '{path}'. "
                    f"Place the file under ./assets/meshes/ or run generate_demo_mesh.py."
                )
            logger.warning(
                "CAD mesh '%s' not found; synthesizing fallback 0.12x0.08x0.06m box for mock mode.",
                path,
            )
            return self._make_primitive_box(spec)

        if trimesh is None:
            if not self.allow_fallback_primitive:
                raise ImportError("trimesh is required to load CAD meshes (.ply/.obj/.stl)")
            return self._make_primitive_box(spec)

        loaded = trimesh.load(str(path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.dump(concatenate=True)

        if spec.scale != 1.0:
            loaded.apply_scale(spec.scale)

        extents = np.asarray(loaded.extents, dtype=np.float64)
        max_extent = float(np.max(extents))
        if max_extent > self.max_expected_extent_m:
            unit_warning = (
                f"Mesh '{spec.name}' ({path.name}) has max extent {max_extent:.2f} m "
                f"(> {self.max_expected_extent_m:.2f} m). WAPR strictly requires METERS! "
                f"If this CAD model is in millimeters (mm), set `scale: 0.001` in config/objects.yaml."
            )
            if self.auto_scale_mm_to_m:
                logger.warning("%s Auto-scaling by 0.001 as configured.", unit_warning)
                loaded.apply_scale(0.001)
                extents = np.asarray(loaded.extents, dtype=np.float64)
            else:
                logger.warning("%s", unit_warning)

        bounds = np.asarray(loaded.bounds, dtype=np.float64)
        bbox_min, bbox_max = bounds[0], bounds[1]
        center = 0.5 * (bbox_min + bbox_max)
        diameter = float(np.linalg.norm(extents))

        logger.info(
            "Loaded mesh '%s' from %s | extents=(%.3f, %.3f, %.3f) m | diameter=%.3f m",
            spec.name,
            path,
            extents[0],
            extents[1],
            extents[2],
            diameter,
        )
        return PreparedObjectMesh(
            spec=spec,
            mesh=loaded,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            extents_m=extents,
            center_m=center,
            diameter_m=diameter,
            mesh_path_resolved=str(path),
            unit_warning=unit_warning,
        )

    def _make_primitive_box(self, spec: ObjectSpec) -> PreparedObjectMesh:
        extents = np.array([0.12, 0.08, 0.06], dtype=np.float64)
        bbox_min = -0.5 * extents
        bbox_max = 0.5 * extents
        mesh_obj = trimesh.creation.box(extents=extents) if trimesh is not None else None
        return PreparedObjectMesh(
            spec=spec,
            mesh=mesh_obj,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            extents_m=extents,
            center_m=np.zeros(3, dtype=np.float64),
            diameter_m=float(np.linalg.norm(extents)),
            mesh_path_resolved="<synthetic_demo_box>",
        )
