"""Tests for detection module."""

from __future__ import annotations

import numpy as np
import pytest

from archeo_cluster.core.detection.contours import filter_contours
from archeo_cluster.core.detection.features import extract_features, extract_features_batch
from archeo_cluster.models import ContourFeatures


class TestFilterContours:
    """Tests for filter_contours function."""

    def test_filter_contours_removes_small(self, sample_contours: list[np.ndarray]) -> None:
        """Test that small contours are filtered out."""
        # Filter out contours with area < 500
        filtered_contours, features = filter_contours(
            sample_contours, min_area=500, max_area=100000
        )
        # Only medium and large should remain
        assert len(filtered_contours) == 2
        assert len(features) == 2

    def test_filter_contours_removes_large(self, sample_contours: list[np.ndarray]) -> None:
        """Test that large contours are filtered out."""
        # Filter out contours with area > 5000
        filtered_contours, features = filter_contours(sample_contours, min_area=0, max_area=5000)
        # Only small and medium should remain
        assert len(filtered_contours) == 2
        assert len(features) == 2

    def test_filter_contours_keeps_all(self, sample_contours: list[np.ndarray]) -> None:
        """Test that all contours are kept with wide range."""
        filtered_contours, features = filter_contours(sample_contours, min_area=0, max_area=1000000)
        assert len(filtered_contours) == 3
        assert len(features) == 3

    def test_filter_contours_empty_input(self) -> None:
        """Test with empty input."""
        filtered_contours, features = filter_contours([], min_area=50, max_area=5000)
        assert filtered_contours == []
        assert features == []

    def test_filter_contours_returns_features(self, sample_contours: list[np.ndarray]) -> None:
        """Test that filter_contours returns features alongside contours."""
        filtered_contours, features = filter_contours(sample_contours, min_area=0, max_area=100000)
        # Check that features are returned
        assert len(features) == len(filtered_contours)
        # Check that all features are ContourFeatures instances
        for feat in features:
            assert isinstance(feat, ContourFeatures)


class TestFilterContoursShape:
    """Tests for shape-based filtering in filter_contours."""

    def test_filter_by_circularity(self) -> None:
        """Test filtering by circularity threshold."""
        # Create contours with different shapes
        # Square: circularity ~0.78 (4π * area / perimeter²)
        square = np.array([[[0, 0]], [[100, 0]], [[100, 100]], [[0, 100]]], dtype=np.int32)

        # Very elongated L-shape: low circularity
        elongated = np.array(
            [[[0, 0]], [[10, 0]], [[10, 200]], [[0, 200]]],
            dtype=np.int32,
        )

        contours = [square, elongated]

        # Filter with min_circularity > 0.5 (should keep square, filter elongated)
        filtered, features = filter_contours(
            contours,
            min_area=0,
            max_area=100000,
            min_circularity=0.5,
        )

        # Only square should pass
        assert len(filtered) == 1
        assert features[0].circularity >= 0.5

    def test_filter_by_solidity(self) -> None:
        """Test filtering by solidity threshold."""
        # Solid square: solidity = 1.0
        solid_square = np.array(
            [[[0, 0]], [[50, 0]], [[50, 50]], [[0, 50]]],
            dtype=np.int32,
        )

        # Create a contour with lower solidity (concave shape)
        # This is a "C" shape - concave, lower solidity
        c_shape = np.array(
            [
                [[0, 0]],
                [[50, 0]],
                [[50, 20]],
                [[20, 20]],
                [[20, 40]],
                [[50, 40]],
                [[50, 50]],
                [[0, 50]],
            ],
            dtype=np.int32,
        )

        contours = [solid_square, c_shape]

        # Filter with min_solidity = 0.9 (should keep square only)
        filtered, features = filter_contours(
            contours,
            min_area=0,
            max_area=100000,
            min_solidity=0.9,
        )

        # Only solid square should pass
        assert len(filtered) == 1

    def test_filter_by_extent(self) -> None:
        """Test filtering by extent threshold."""
        # Square: extent = 1.0 (area equals bounding rect area)
        square = np.array(
            [[[0, 0]], [[50, 0]], [[50, 50]], [[0, 50]]],
            dtype=np.int32,
        )

        # Triangle: lower extent
        triangle = np.array(
            [[[0, 0]], [[100, 0]], [[50, 50]]],
            dtype=np.int32,
        )

        contours = [square, triangle]

        # Filter with min_extent = 0.8 (should keep square only)
        filtered, features = filter_contours(
            contours,
            min_area=0,
            max_area=100000,
            min_extent=0.8,
        )

        # Only square should pass (extent ~1.0)
        assert len(filtered) == 1

    def test_filter_by_aspect_ratio(self) -> None:
        """Test filtering by max_aspect_ratio threshold."""
        # Square: aspect_ratio = 1.0
        square = np.array(
            [[[0, 0]], [[50, 0]], [[50, 50]], [[0, 50]]],
            dtype=np.int32,
        )

        # Very elongated: aspect_ratio = 10
        elongated = np.array(
            [[[0, 0]], [[100, 0]], [[100, 10]], [[0, 10]]],
            dtype=np.int32,
        )

        contours = [square, elongated]

        # Filter with max_aspect_ratio = 5.0
        filtered, features = filter_contours(
            contours,
            min_area=0,
            max_area=100000,
            max_aspect_ratio=5.0,
        )

        # Only square should pass (aspect_ratio 1.0 < 5.0)
        assert len(filtered) == 1

    def test_features_parameter_avoids_recomputation(
        self, sample_contours: list[np.ndarray]
    ) -> None:
        """Test that passing pre-computed features avoids recomputation."""
        # Pre-compute features
        pre_computed = extract_features_batch(sample_contours)

        # Filter with pre-computed features
        filtered1, features1 = filter_contours(
            sample_contours,
            min_area=0,
            max_area=1000000,
            features=pre_computed,
        )

        # Should use the same feature objects (identity check)
        for f1, f2 in zip(features1, pre_computed, strict=False):
            if f1.area >= 0 and f1.area <= 1000000:  # Passed filter
                assert f1 is f2  # Same object, not recomputed

    def test_backward_compatible_no_shape_params(self, sample_contours: list[np.ndarray]) -> None:
        """Test backward compatibility - works without shape parameters."""
        # All shape params default to 0 or inf (no filtering)
        filtered, features = filter_contours(
            sample_contours,
            min_area=0,
            max_area=100000,
        )

        # All contours should pass (no shape filtering)
        assert len(filtered) == len(sample_contours)
        assert len(features) == len(sample_contours)

    def test_combined_filters(self) -> None:
        """Test combined area and shape filtering."""
        # Small irregular shape: should fail area filter
        small_irregular = np.array(
            [[[0, 0]], [[5, 0]], [[5, 5]], [[0, 5]]],
            dtype=np.int32,
        )

        # Large regular shape: should pass all filters
        large_regular = np.array(
            [[[0, 0]], [[100, 0]], [[100, 100]], [[0, 100]]],
            dtype=np.int32,
        )

        # Medium elongated: should fail aspect ratio filter
        medium_elongated = np.array(
            [[[0, 0]], [[100, 0]], [[100, 10]], [[0, 10]]],
            dtype=np.int32,
        )

        contours = [small_irregular, large_regular, medium_elongated]

        # Apply all filters
        filtered, features = filter_contours(
            contours,
            min_area=100,  # Filter small
            max_area=20000,  # Accept large
            min_circularity=0.5,  # Accept square (circ ~0.78)
            max_aspect_ratio=3.0,  # Filter elongated
        )

        # Only large_regular should pass all filters
        assert len(filtered) == 1

    def test_features_length_mismatch_raises(self) -> None:
        """Test that mismatched features length raises ValueError."""
        square = np.array([[[0, 0]], [[50, 0]], [[50, 50]], [[0, 50]]], dtype=np.int32)
        features = [extract_features(square)]  # One feature

        with pytest.raises(ValueError, match="features length"):
            filter_contours(
                [square, square],  # Two contours
                features=features,  # One feature
            )
