"""Feature extraction from contours."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from archeo_cluster.models import ContourFeatures

if TYPE_CHECKING:
    from numpy.typing import NDArray


def extract_features(contour: NDArray[np.int32]) -> ContourFeatures:
    """Extract features from a single contour.

    Args:
        contour: OpenCV contour array.

    Returns:
        ContourFeatures with area, perimeter, centroid, and morphological metrics.
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=True)

    moments = cv2.moments(contour)
    if moments["m00"] != 0:
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
    else:
        cx, cy = 0, 0

    x, y, width, height = cv2.boundingRect(contour)
    bounding_rect_area = width * height

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    circularity = 0.0
    if perimeter > 0:
        circularity = (4 * np.pi * area) / (perimeter**2)

    aspect_ratio = 0.0
    if height > 0:
        aspect_ratio = width / height

    solidity = 0.0
    if hull_area > 0:
        solidity = area / hull_area

    extent = 0.0
    if bounding_rect_area > 0:
        extent = area / bounding_rect_area

    return ContourFeatures(
        area=area,
        perimeter=perimeter,
        centroid_x=cx,
        centroid_y=cy,
        circularity=circularity,
        aspect_ratio=aspect_ratio,
        solidity=solidity,
        extent=extent,
    )


def extract_features_batch(
    contours: list[NDArray[np.int32]],
) -> list[ContourFeatures]:
    """Extract features from multiple contours.

    Args:
        contours: List of OpenCV contours.

    Returns:
        List of ContourFeatures for each contour.
    """
    return [extract_features(contour) for contour in contours]


def calculate_centroid(contour: NDArray[np.int32]) -> tuple[int, int]:
    """Calculate the centroid of a contour.

    Args:
        contour: OpenCV contour array.

    Returns:
        Tuple of (x, y) centroid coordinates.
    """
    moments = cv2.moments(contour)
    if moments["m00"] != 0:
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
    else:
        cx, cy = 0, 0
    return cx, cy
