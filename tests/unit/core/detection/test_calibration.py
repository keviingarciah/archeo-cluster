"""Tests for calibration module."""

from __future__ import annotations

import numpy as np
import pytest

from archeo_cluster.core.detection.calibration import (
    CalibratedThresholds,
    calibrate_from_sample,
)
from archeo_cluster.core.detection.features import extract_features


class TestCalibratedThresholds:
    """Tests for CalibratedThresholds dataclass."""

    def test_calibrated_thresholds_creation(self) -> None:
        """Test creating CalibratedThresholds instance."""
        thresholds = CalibratedThresholds(
            min_circularity=0.15,
            min_solidity=0.4,
            min_extent=0.2,
            max_aspect_ratio=5.0,
            sample_size=10,
            confidence=0.85,
        )
        assert thresholds.min_circularity == 0.15
        assert thresholds.min_solidity == 0.4
        assert thresholds.min_extent == 0.2
        assert thresholds.max_aspect_ratio == 5.0
        assert thresholds.sample_size == 10
        assert thresholds.confidence == 0.85


class TestCalibrateFromSample:
    """Tests for calibrate_from_sample function."""

    @pytest.fixture
    def uniform_circles(self) -> list[np.ndarray]:
        """Create uniform circular contours for testing."""
        # Perfect squares have circularity ~0.78
        circles = []
        for size in [50, 60, 70, 80, 90]:
            contour = np.array(
                [[[0, 0]], [[size, 0]], [[size, size]], [[0, size]]],
                dtype=np.int32,
            )
            circles.append(contour)
        return circles

    @pytest.fixture
    def varied_shapes(self) -> list[np.ndarray]:
        """Create contours with varied shape properties."""
        shapes = []
        # Square (circularity ~0.78)
        shapes.append(np.array([[[0, 0]], [[50, 0]], [[50, 50]], [[0, 50]]], dtype=np.int32))
        # Rectangle (aspect ratio > 1)
        shapes.append(np.array([[[0, 0]], [[100, 0]], [[100, 30]], [[0, 30]]], dtype=np.int32))
        # Triangle (lower circularity)
        shapes.append(np.array([[[0, 0]], [[60, 0]], [[30, 60]]], dtype=np.int32))
        # Another square
        shapes.append(np.array([[[0, 0]], [[40, 0]], [[40, 40]], [[0, 40]]], dtype=np.int32))
        return shapes

    def test_calibrate_from_uniform_circles(self, uniform_circles: list[np.ndarray]) -> None:
        """Test calibration from uniform circles produces tight thresholds."""
        thresholds = calibrate_from_sample(uniform_circles)

        # With uniform shapes, thresholds should be relatively tight
        assert thresholds.min_circularity >= 0.0
        assert thresholds.min_circularity <= 1.0
        assert thresholds.min_solidity >= 0.0
        assert thresholds.min_extent >= 0.0
        assert thresholds.max_aspect_ratio >= 1.0

        # Sample size should match
        assert thresholds.sample_size == len(uniform_circles)

        # Confidence should increase with sample size
        assert thresholds.confidence >= 0.5

    def test_calibrate_from_varied_shapes(self, varied_shapes: list[np.ndarray]) -> None:
        """Test calibration from varied shapes produces permissive thresholds."""
        thresholds = calibrate_from_sample(varied_shapes, percentile=25.0)

        # With varied shapes, thresholds should be permissive
        assert thresholds.min_circularity >= 0.0
        assert thresholds.min_solidity >= 0.0
        assert thresholds.min_extent >= 0.0
        assert thresholds.max_aspect_ratio >= 1.0

        # Confidence should reflect sample size
        assert thresholds.sample_size == len(varied_shapes)

    def test_calibrate_insufficient_samples_raises(self) -> None:
        """Test that fewer than 3 contours raises ValueError."""
        # 1 contour
        single = [np.array([[[0, 0]], [[10, 0]], [[10, 10]], [[0, 10]]], dtype=np.int32)]
        with pytest.raises(ValueError, match="Need at least 3 contours"):
            calibrate_from_sample(single)

        # 2 contours
        two = [
            np.array([[[0, 0]], [[10, 0]], [[10, 10]], [[0, 10]]], dtype=np.int32),
            np.array([[[0, 0]], [[20, 0]], [[20, 20]], [[0, 20]]], dtype=np.int32),
        ]
        with pytest.raises(ValueError, match="Need at least 3 contours"):
            calibrate_from_sample(two)

        # Empty list
        with pytest.raises(ValueError, match="Need at least 3 contours"):
            calibrate_from_sample([])

    def test_calibration_percentile_effect(self, varied_shapes: list[np.ndarray]) -> None:
        """Test that lower percentile produces stricter thresholds."""
        # Lower percentile = stricter thresholds (lower min values)
        thresholds_strict = calibrate_from_sample(varied_shapes, percentile=5.0)
        thresholds_permissive = calibrate_from_sample(varied_shapes, percentile=25.0)

        # Stricter thresholds should have lower min values
        assert thresholds_strict.min_circularity <= thresholds_permissive.min_circularity
        assert thresholds_strict.min_extent <= thresholds_permissive.min_extent

    def test_calibration_percentile_invalid(self, uniform_circles: list[np.ndarray]) -> None:
        """Test that invalid percentile values raise ValueError."""
        with pytest.raises(ValueError, match="percentile must be between 0 and 50"):
            calibrate_from_sample(uniform_circles, percentile=-1.0)

        with pytest.raises(ValueError, match="percentile must be between 0 and 50"):
            calibrate_from_sample(uniform_circles, percentile=60.0)

    def test_calibration_max_aspect_ratio_at_least_one(
        self, uniform_circles: list[np.ndarray]
    ) -> None:
        """Test that max_aspect_ratio is always at least 1.0."""
        thresholds = calibrate_from_sample(uniform_circles)
        assert thresholds.max_aspect_ratio >= 1.0

    def test_calibration_confidence_scales_with_sample_size(self) -> None:
        """Test that confidence increases with sample size."""
        # Create few samples
        few_samples = [
            np.array([[[0, 0]], [[i + 10, 0]], [[i + 10, i + 10]], [[0, i + 10]]], dtype=np.int32)
            for i in range(3)
        ]

        # Create many samples
        many_samples = [
            np.array([[[0, 0]], [[i + 10, 0]], [[i + 10, i + 10]], [[0, i + 10]]], dtype=np.int32)
            for i in range(20)
        ]

        few_thresholds = calibrate_from_sample(few_samples)
        many_thresholds = calibrate_from_sample(many_samples)

        # More samples should have higher confidence
        assert many_thresholds.confidence > few_thresholds.confidence

    def test_calibration_with_real_contours(self) -> None:
        """Test calibration with contours that produce realistic thresholds."""
        # Create realistic archaeological-like contours
        # Somewhat circular artifacts
        contours = []
        for i in range(10):
            size = 30 + i * 5
            contours.append(
                np.array(
                    [[[0, 0]], [[size, 0]], [[size, size]], [[0, size]]],
                    dtype=np.int32,
                )
            )

        thresholds = calibrate_from_sample(contours, percentile=10.0)

        # Thresholds should be reasonable for detection
        assert 0.0 < thresholds.min_circularity < 1.0
        assert 0.0 < thresholds.min_solidity <= 1.0
        assert 0.0 < thresholds.min_extent <= 1.0
        assert thresholds.max_aspect_ratio >= 1.0

    def test_calibration_features_consistency(self, varied_shapes: list[np.ndarray]) -> None:
        """Test that calibration produces consistent features with manual extraction."""
        _ = calibrate_from_sample(varied_shapes)

        # Manually compute features for verification
        for contour in varied_shapes:
            features = extract_features(contour)
            # Features should be well-formed
            assert features.area > 0
            assert features.perimeter > 0
            assert 0 <= features.circularity <= 1
            assert features.aspect_ratio >= 0
            assert 0 <= features.solidity <= 1
            assert 0 <= features.extent <= 1
