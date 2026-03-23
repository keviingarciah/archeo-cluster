"""Image utility functions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
from numpy.typing import NDArray

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def load_image(path: Path | str) -> NDArray[Any]:
    """Load an image from file.

    Args:
        path: Path to the image file.

    Returns:
        Image as NumPy array in BGR format.

    Raises:
        FileNotFoundError: If image file doesn't exist.
        ValueError: If image cannot be loaded.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Could not load image: {path}")

    return image


def save_image(
    image: NDArray[Any],
    path: Path | str,
    create_parents: bool = True,
) -> None:
    """Save an image to file.

    Args:
        image: Image as NumPy array.
        path: Output file path.
        create_parents: If True, create parent directories if needed.
    """
    path = Path(path)

    if create_parents:
        path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(path), image)


def resize_image(
    image: NDArray[Any],
    width: int | None = None,
    height: int | None = None,
    max_dimension: int | None = None,
) -> NDArray[Any]:
    """Resize an image.

    Args:
        image: Input image.
        width: Target width (optional).
        height: Target height (optional).
        max_dimension: Maximum dimension, maintaining aspect ratio (optional).

    Returns:
        Resized image.
    """
    h, w = image.shape[:2]

    if max_dimension is not None:
        if w > h:
            width = max_dimension
            height = int(h * max_dimension / w)
        else:
            height = max_dimension
            width = int(w * max_dimension / h)
    elif width is None and height is None:
        return image
    elif width is None:
        assert height is not None
        width = int(w * height / h)
    elif height is None:
        height = int(h * width / w)

    # Both width and height are guaranteed to be int at this point
    assert width is not None and height is not None
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def list_images(directory: Path | str) -> list[Path]:
    """List all supported image files in a directory.

    Args:
        directory: Directory to search.

    Returns:
        List of image file paths, sorted by name.
    """
    directory = Path(directory)

    if not directory.exists():
        return []

    images = [
        f for f in directory.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    return sorted(images)
