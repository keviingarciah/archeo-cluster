"""Tests for detection module."""

from __future__ import annotations

import numpy as np
import pytest

from archeo_cluster.core.detection.contours import filter_contours, find_contours
from archeo_cluster.core.detection.features import extract_features
from archeo_cluster.models import DetectionConfig


class TestFilterContours:
    """Tests for filter_contours function."""

    def test_filter_contours_removes_small(self, sample_contours: list[np.ndarray]) -> None:
        """Test that small contours are filtered out."""
        # Filter out contours with area < 500
        result = filter_contours(sample_contours, min_area=500, max_area=100000)
        # Only medium and large should remain
        assert len(result) == 2

    def test_filter_contours_removes_large(self, sample_contours: list[np.ndarray]) -> None:
        """Test that large contours are filtered out."""
        # Filter out contours with area > 5000
        result = filter_contours(sample_contours, min_area=0, max_area=5000)
        # Only small and medium should remain
        assert len(result) == 2

    def test_filter_contours_keeps_all(self, sample_contours: list[np.ndarray]) -> None:
        """Test that all contours are kept with wide range."""
        result = filter_contours(sample_contours, min_area=0, max_area=1000000)
        assert len(result) == 3

    def test_filter_contours_empty_input(self) -> None:
        """Test with empty input."""
        result = filter_contours([], min_area=50, max_area=5000)
        assert result == []


class TestFindContours:
    """Tests for find_contours function."""

    def test_find_contours_from_mask(self, sample_mask: np.ndarray) -> None:
        """Test finding contours from a binary mask."""
        contours = find_contours(sample_mask)
        assert len(contours) == 1  # One square in the mask

    def test_find_contours_empty_mask(self) -> None:
        """Test with empty mask."""
        empty_mask = np.zeros((100, 100), dtype=np.uint8)
        contours = find_contours(empty_mask)
        assert len(contours) == 0


class TestExtractFeatures:
    """Tests for extract_features function."""

    def test_extract_features_rectangular(self, sample_contour: np.ndarray) -> None:
        """Test feature extraction from rectangular contour."""
        features = extract_features(sample_contour)

        # Area should be 100 * 100 = 10000
        assert features.area == pytest.approx(10000, rel=0.1)

        # Perimeter should be 4 * 100 = 400
        assert features.perimeter == pytest.approx(400, rel=0.1)

        # Centroid should be at (50, 50)
        assert features.centroid_x == pytest.approx(50, abs=1)
        assert features.centroid_y == pytest.approx(50, abs=1)

    def test_extract_features_values_positive(self, sample_contour: np.ndarray) -> None:
        """Test that extracted features are positive."""
        features = extract_features(sample_contour)

        assert features.area > 0
        assert features.perimeter > 0
        assert features.centroid_x >= 0
        assert features.centroid_y >= 0


class TestDetectionConfig:
    """Tests for DetectionConfig model."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = DetectionConfig()
        assert config.target_color == "#A98876"
        assert config.min_area == 50
        assert config.max_area == 5000
        assert config.kernel_size == (5, 5)

    def test_custom_config(self) -> None:
        """Test custom configuration values."""
        config = DetectionConfig(
            target_color="#FF0000",
            min_area=100,
            max_area=10000,
        )
        assert config.target_color == "#FF0000"
        assert config.min_area == 100
        assert config.max_area == 10000

    def test_config_validation(self) -> None:
        """Test configuration validation."""
        # min_area must be >= 1
        with pytest.raises(ValueError):
            DetectionConfig(min_area=0)
