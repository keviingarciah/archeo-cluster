"""Contour processing functions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2

from archeo_cluster.core.detection.features import extract_features
from archeo_cluster.models import ContourFeatures

if TYPE_CHECKING:
    from numpy.typing import NDArray


def filter_contours(
    contours: list[NDArray[Any]],
    min_area: int = 50,
    max_area: int = 500000,
    min_circularity: float = 0.0,
    min_solidity: float = 0.0,
    min_extent: float = 0.0,
    max_aspect_ratio: float = float("inf"),
    features: list[ContourFeatures] | None = None,
) -> tuple[list[NDArray[Any]], list[ContourFeatures]]:
    """Filter contours based on area and shape constraints.

    Args:
        contours: List of contours to filter.
        min_area: Minimum contour area in pixels. Defaults to 50.
        max_area: Maximum contour area in pixels. Defaults to 500000.
            Use a high value to allow large artifacts (~50% of image area).
        min_circularity: Minimum circularity ratio (0-1). Defaults to 0.0 (no filter).
            Higher values require more circular shapes. Use 0.15+ to filter
            irregular shapes like leaf stems.
        min_solidity: Minimum solidity ratio (0-1). Defaults to 0.0 (no filter).
            Higher values require more solid/convex shapes. Use 0.4+ to filter
            concave shapes like fragmented contours.
        min_extent: Minimum extent ratio (0-1). Defaults to 0.0 (no filter).
            Higher values require more compact shapes. Use 0.2+ to filter
            sparse/irregular shapes.
        max_aspect_ratio: Maximum aspect ratio (width/height). Defaults to inf.
            Lower values require more square-ish shapes. Use 5.0 to filter
            elongated shapes like stems.
        features: Pre-computed features for each contour. If None, features
            will be computed internally. Pass pre-computed features for
            performance when features are already available.

    Returns:
        Tuple of (filtered_contours, filtered_features). The features are
        returned to avoid recomputation in the caller.

    Example:
        >>> # Basic area filtering (backward compatible)
        >>> contours, _ = filter_contours(contours, min_area=100, max_area=10000)
        >>>
        >>> # Shape-based filtering
        >>> contours, features = filter_contours(
        ...     contours,
        ...     min_area=100,
        ...     min_circularity=0.2,
        ...     min_solidity=0.5,
        ... )
    """
    # Compute features if not provided
    if features is None:
        features = [extract_features(contour) for contour in contours]
    elif len(features) != len(contours):
        raise ValueError(
            f"features length ({len(features)}) must match contours length ({len(contours)})"
        )

    filtered_contours: list[NDArray[Any]] = []
    filtered_features: list[ContourFeatures] = []

    for contour, feat in zip(contours, features, strict=True):
        # Area filter
        if not (min_area <= feat.area <= max_area):
            continue

        # Shape filters
        if min_circularity > 0 and feat.circularity < min_circularity:
            continue
        if min_solidity > 0 and feat.solidity < min_solidity:
            continue
        if min_extent > 0 and feat.extent < min_extent:
            continue
        if max_aspect_ratio < float("inf") and feat.aspect_ratio > max_aspect_ratio:
            continue

        filtered_contours.append(contour)
        filtered_features.append(feat)

    return filtered_contours, filtered_features


def find_contours(
    mask: NDArray[Any],
    mode: int = cv2.RETR_EXTERNAL,
    method: int = cv2.CHAIN_APPROX_SIMPLE,
) -> list[NDArray[Any]]:
    """Find contours in a binary mask.

    Args:
        mask: Binary mask image.
        mode: Contour retrieval mode.
        method: Contour approximation method.

    Returns:
        List of detected contours.
    """
    contours, _ = cv2.findContours(mask.copy(), mode, method)
    return list(contours)


def draw_contours(
    image: NDArray[Any],
    contours: list[NDArray[Any]],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> NDArray[Any]:
    """Draw contours on an image.

    Args:
        image: Input image.
        contours: List of contours to draw.
        color: BGR color for drawing.
        thickness: Line thickness.

    Returns:
        Image with contours drawn.
    """
    result = image.copy()
    cv2.drawContours(result, contours, -1, color, thickness)
    return result
