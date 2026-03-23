"""Pytest configuration and fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from numpy.typing import NDArray


@pytest.fixture
def sample_contour() -> NDArray[np.int32]:
    """Create a sample rectangular contour for testing."""
    return np.array([[[0, 0]], [[100, 0]], [[100, 100]], [[0, 100]]], dtype=np.int32)


@pytest.fixture
def sample_contours() -> list[NDArray[np.int32]]:
    """Create multiple sample contours for testing."""
    # Small contour (area ~100)
    small = np.array([[[0, 0]], [[10, 0]], [[10, 10]], [[0, 10]]], dtype=np.int32)
    # Medium contour (area ~2500)
    medium = np.array([[[0, 0]], [[50, 0]], [[50, 50]], [[0, 50]]], dtype=np.int32)
    # Large contour (area ~10000)
    large = np.array([[[0, 0]], [[100, 0]], [[100, 100]], [[0, 100]]], dtype=np.int32)
    return [small, medium, large]


@pytest.fixture
def sample_image() -> NDArray[np.uint8]:
    """Create a sample test image."""
    # 100x100 black image with a colored square
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    # Add a brownish square (similar to target color #A98876)
    image[30:70, 30:70] = [118, 136, 169]  # BGR for #A98876
    return image


@pytest.fixture
def sample_mask() -> NDArray[np.uint8]:
    """Create a sample binary mask."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[30:70, 30:70] = 255
    return mask


@pytest.fixture
def sample_features_df():
    """Create sample features DataFrame for testing."""
    import pandas as pd

    return pd.DataFrame(
        {
            "image_filename": ["test1", "test1", "test1", "test2", "test2"],
            "contour_index": [0, 1, 2, 0, 1],
            "area": [100, 200, 300, 150, 250],
            "perimeter": [40, 60, 80, 50, 70],
            "centroid_x": [10, 30, 50, 20, 40],
            "centroid_y": [15, 35, 55, 25, 45],
            "circularity": [0.785, 0.700, 0.590, 0.754, 0.641],
            "aspect_ratio": [1.0, 1.2, 0.9, 1.1, 1.3],
            "solidity": [0.95, 0.88, 0.82, 0.92, 0.85],
            "extent": [1.0, 0.83, 0.67, 0.91, 0.77],
        }
    )


@pytest.fixture
def sample_clustered_df():
    """Create sample clustered DataFrame for testing."""
    import pandas as pd

    return pd.DataFrame(
        {
            "image_filename": ["test1"] * 6,
            "contour_index": [0, 1, 2, 3, 4, 5],
            "area": [100, 150, 200, 300, 350, 400],
            "perimeter": [40, 50, 60, 80, 90, 100],
            "centroid_x": [10, 15, 12, 80, 85, 82],
            "centroid_y": [10, 15, 12, 80, 85, 82],
            "circularity": [0.785, 0.754, 0.700, 0.590, 0.556, 0.503],
            "aspect_ratio": [1.0, 1.1, 1.2, 0.9, 0.95, 1.15],
            "solidity": [0.95, 0.92, 0.88, 0.82, 0.79, 0.75],
            "extent": [1.0, 0.91, 0.83, 0.67, 0.64, 0.58],
            "cluster": [0, 0, 0, 1, 1, 1],
        }
    )


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for test files."""
    return tmp_path


@pytest.fixture
def sample_csv_file(temp_dir: Path, sample_features_df) -> Path:
    """Create a temporary CSV file with sample features."""
    csv_path = temp_dir / "features.csv"
    sample_features_df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def sample_clustered_csv(temp_dir: Path, sample_clustered_df) -> Path:
    """Create a temporary clustered CSV file."""
    csv_path = temp_dir / "clustered.csv"
    sample_clustered_df.to_csv(csv_path, index=False)
    return csv_path
