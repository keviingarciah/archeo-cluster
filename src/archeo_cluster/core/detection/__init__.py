"""Object detection module using OpenCV."""

from __future__ import annotations

from archeo_cluster.core.detection.calibration import (
    CalibratedThresholds,
    calibrate_from_sample,
)
from archeo_cluster.core.detection.contours import (
    draw_contours,
    filter_contours,
    find_contours,
)
from archeo_cluster.core.detection.detector import ObjectDetector
from archeo_cluster.core.detection.features import (
    calculate_centroid,
    extract_features,
    extract_features_batch,
)

__all__ = [
    "ObjectDetector",
    # Contour functions
    "draw_contours",
    "filter_contours",
    "find_contours",
    # Feature functions
    "calculate_centroid",
    "extract_features",
    "extract_features_batch",
    # Calibration functions
    "CalibratedThresholds",
    "calibrate_from_sample",
]
