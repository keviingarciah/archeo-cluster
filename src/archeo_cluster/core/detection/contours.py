"""Contour processing functions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2

if TYPE_CHECKING:
    from numpy.typing import NDArray


def filter_contours(
    contours: list[NDArray[Any]],
    min_area: int = 50,
    max_area: int = 5000,
) -> list[NDArray[Any]]:
    """Filter contours based on area constraints.

    Args:
        contours: List of contours to filter.
        min_area: Minimum contour area in pixels.
        max_area: Maximum contour area in pixels.

    Returns:
        List of contours that pass the area filter.
    """
    filtered: list[NDArray[Any]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            filtered.append(contour)
    return filtered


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
