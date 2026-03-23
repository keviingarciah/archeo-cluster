"""Auto-calibration module for shape-based contour filtering.

This module provides functions to automatically determine optimal shape
thresholds from a sample of detected contours using statistical analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from archeo_cluster.core.detection.features import extract_features
from archeo_cluster.models import ContourFeatures

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class CalibratedThresholds:
    """Computed shape thresholds from calibration.

    Attributes:
        min_circularity: Minimum circularity threshold for filtering.
        min_solidity: Minimum solidity threshold for filtering.
        min_extent: Minimum extent threshold for filtering.
        max_aspect_ratio: Maximum aspect ratio threshold for filtering.
        sample_size: Number of contours used for calibration.
        confidence: Confidence level of the calibration (0-1).
    """

    min_circularity: float
    min_solidity: float
    min_extent: float
    max_aspect_ratio: float
    sample_size: int
    confidence: float


def calibrate_from_sample(
    contours: list[NDArray[np.int32]],
    percentile: float = 10.0,
) -> CalibratedThresholds:
    """Compute optimal shape thresholds from a sample of contours.

    This function analyzes the distribution of shape features in the provided
    contours and computes thresholds that filter outliers while preserving
    representative contours.

    Args:
        contours: Representative contours detected with permissive thresholds.
            These should be contours that are believed to be valid artifacts.
        percentile: Lower percentile for threshold values (default 10th percentile).
            Lower values result in stricter filtering. Must be between 0 and 50.

    Returns:
        CalibratedThresholds with computed values for shape filtering.

    Raises:
        ValueError: If fewer than 3 contours are provided for calibration.

    Example:
        >>> contours = detector.detect(image).contours
        >>> thresholds = calibrate_from_sample(contours, percentile=10.0)
        >>> filtered = filter_contours(contours, min_circularity=thresholds.min_circularity)
    """
    if len(contours) < 3:
        raise ValueError(
            f"Need at least 3 contours for calibration, got {len(contours)}. "
            "Provide more contours or use default thresholds."
        )

    if not (0 <= percentile <= 50):
        raise ValueError(
            f"percentile must be between 0 and 50, got {percentile}. "
            "Lower percentile = stricter filtering."
        )

    # Extract features from all contours
    features_list: list[ContourFeatures] = [extract_features(c) for c in contours]

    # Collect shape feature values
    circularities = np.array([f.circularity for f in features_list])
    solidities = np.array([f.solidity for f in features_list])
    extents = np.array([f.extent for f in features_list])
    aspect_ratios = np.array([f.aspect_ratio for f in features_list])

    # Compute thresholds using percentile
    # For min thresholds: use lower percentile (filters outliers with low values)
    min_circularity = float(np.percentile(circularities, percentile))
    min_solidity = float(np.percentile(solidities, percentile))
    min_extent = float(np.percentile(extents, percentile))

    # For max_aspect_ratio: use upper percentile (filters outliers with high values)
    # 100 - percentile gives the upper end
    max_aspect_ratio = float(np.percentile(aspect_ratios, 100 - percentile))

    # Ensure max_aspect_ratio is at least 1.0
    max_aspect_ratio = max(1.0, max_aspect_ratio)

    # Compute confidence based on sample size and variance
    sample_size = len(contours)
    # Confidence scales with sample size: 0.5 for 3 samples, approaching 1.0 for many
    confidence = min(1.0, 0.5 + (sample_size - 3) * 0.05)

    return CalibratedThresholds(
        min_circularity=min_circularity,
        min_solidity=min_solidity,
        min_extent=min_extent,
        max_aspect_ratio=max_aspect_ratio,
        sample_size=sample_size,
        confidence=confidence,
    )
