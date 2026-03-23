"""Color conversion utilities."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color to RGB tuple.

    Args:
        hex_color: Color in hex format (e.g., "#A98876" or "A98876").

    Returns:
        Tuple of (R, G, B) values.

    Raises:
        ValueError: If hex color format is invalid.
    """
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")

    try:
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return r, g, b
    except ValueError as e:
        raise ValueError(f"Invalid hex color: {hex_color}") from e


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color to BGR tuple (OpenCV format).

    Args:
        hex_color: Color in hex format.

    Returns:
        Tuple of (B, G, R) values.
    """
    r, g, b = hex_to_rgb(hex_color)
    return b, g, r


def hex_to_hsv(hex_color: str) -> NDArray[Any]:
    """Convert hex color to HSV values.

    Args:
        hex_color: Color in hex format.

    Returns:
        NumPy array with [H, S, V] values.
    """
    b, g, r = hex_to_bgr(hex_color)
    color_bgr = np.array([[[b, g, r]]], dtype=np.uint8)
    color_hsv: NDArray[Any] = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
    result: NDArray[Any] = color_hsv[0][0]
    return result


def generate_color_range(
    hex_color: str,
    hue_offset: int = 10,
    saturation_offset: int = 50,
    value_offset: int = 50,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Generate HSV color range for color-based segmentation.

    Args:
        hex_color: Base color in hex format.
        hue_offset: Tolerance for hue channel (0-90).
        saturation_offset: Tolerance for saturation channel (0-127).
        value_offset: Tolerance for value channel (0-127).

    Returns:
        Tuple of (lower_bound, upper_bound) as NumPy arrays.
    """
    base_hsv = hex_to_hsv(hex_color)

    lower_bound = np.array(
        [
            max(0, int(base_hsv[0]) - hue_offset),
            max(0, int(base_hsv[1]) - saturation_offset),
            max(0, int(base_hsv[2]) - value_offset),
        ],
        dtype=np.uint8,
    )

    upper_bound = np.array(
        [
            min(179, int(base_hsv[0]) + hue_offset),
            min(255, int(base_hsv[1]) + saturation_offset),
            min(255, int(base_hsv[2]) + value_offset),
        ],
        dtype=np.uint8,
    )

    return lower_bound, upper_bound
