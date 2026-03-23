"""Integration tests for detection shape filtering."""

from __future__ import annotations

import numpy as np
import pytest

from archeo_cluster.core.detection import (
    ObjectDetector,
    calibrate_from_sample,
    filter_contours,
)
from archeo_cluster.core.detection.features import extract_features
from archeo_cluster.models import DetectionConfig


class TestFullPipelineShapeFiltering:
    """Integration tests for full detection pipeline with shape filtering."""

    @pytest.fixture
    def sample_bgr_image(self) -> np.ndarray:
        """Create a sample BGR image with detectable regions."""
        # Create 200x200 black image
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        # Add a brownish region (target color)
        image[50:100, 50:100] = [118, 136, 169]  # BGR for #A98876
        # Add another region
        image[120:170, 120:170] = [100, 130, 160]
        return image

    def test_full_pipeline_with_shape_filtering(self, sample_bgr_image: np.ndarray) -> None:
        """Test detection pipeline with shape filtering enabled."""
        config = DetectionConfig(
            min_area=10,
            max_area=50000,
            min_circularity=0.3,
            min_solidity=0.5,
            min_extent=0.3,
        )
        detector = ObjectDetector(config=config, save_intermediate=False)

        result = detector.detect(sample_bgr_image, "test_image")

        # Should detect regions passing shape filters
        assert result.count >= 0
        assert len(result.contours) == result.count

    def test_full_pipeline_without_shape_filtering(self, sample_bgr_image: np.ndarray) -> None:
        """Test detection pipeline without shape filtering (backward compatible)."""
        config = DetectionConfig(
            min_area=10,
            max_area=50000,
            # All shape params default to 0 or inf (no filtering)
        )
        detector = ObjectDetector(config=config, save_intermediate=False)

        result = detector.detect(sample_bgr_image, "test_image")

        # Should detect all region-based contours
        assert result.count >= 0

    def test_auto_calibrate_mode(self, sample_bgr_image: np.ndarray) -> None:
        """Test detection pipeline with auto-calibration enabled."""
        config = DetectionConfig(
            min_area=10,
            max_area=50000,
            auto_calibrate=True,
            calibration_percentile=10.0,
        )
        detector = ObjectDetector(config=config, save_intermediate=False)

        result = detector.detect(sample_bgr_image, "test_image")

        # Should execute without errors
        assert result.count >= 0

    def test_strict_shape_filtering_filters_more(self, sample_bgr_image: np.ndarray) -> None:
        """Test that strict shape filtering results in fewer detections."""
        # Permissive config
        permissive_config = DetectionConfig(
            min_area=10,
            max_area=50000,
            min_circularity=0.0,
            min_solidity=0.0,
            min_extent=0.0,
        )
        permissive_detector = ObjectDetector(config=permissive_config, save_intermediate=False)

        # Strict config
        strict_config = DetectionConfig(
            min_area=10,
            max_area=50000,
            min_circularity=0.5,
            min_solidity=0.7,
            min_extent=0.6,
        )
        strict_detector = ObjectDetector(config=strict_config, save_intermediate=False)

        permissive_result = permissive_detector.detect(sample_bgr_image, "permissive")
        strict_result = strict_detector.detect(sample_bgr_image, "strict")

        # Strict filtering should result in same or fewer detections
        assert strict_result.count <= permissive_result.count


class TestBackwardCompatibility:
    """Tests for backward compatibility with existing code."""

    def test_filter_contours_without_shape_params(self) -> None:
        """Test filter_contours works without shape parameters (backward compatible)."""
        # Create simple contours
        square = np.array([[[0, 0]], [[50, 0]], [[50, 50]], [[0, 50]]], dtype=np.int32)
        contours = [square]

        # Call with only area params (backward compatible)
        filtered, features = filter_contours(
            contours,
            min_area=0,
            max_area=100000,
        )

        assert len(filtered) == 1
        assert len(features) == 1

    def test_detection_config_defaults_unchanged(self) -> None:
        """Test that default DetectionConfig has expected defaults."""
        config = DetectionConfig()

        # Original defaults should remain
        assert config.target_color == "#A98876"
        assert config.min_area == 50
        assert config.max_area == 500000
        assert config.kernel_size == (5, 5)
        assert config.hue_offset == 10

        # Permissive defaults (v0.2.1)
        assert config.saturation_offset == 50
        assert config.value_offset == 50
        assert config.min_circularity == 0.0
        assert config.min_solidity == 0.0
        assert config.min_extent == 0.0
        assert config.max_aspect_ratio == 5.0
        assert config.auto_calibrate is False
        assert config.calibration_percentile == 10.0

    def test_detector_works_with_old_config_pattern(self) -> None:
        """Test that ObjectDetector works with old-style config creation."""
        # Old pattern: only specifying target_color and area
        config = DetectionConfig(
            target_color="#FF0000",
            min_area=100,
            max_area=10000,
        )
        detector = ObjectDetector(config=config)

        # Should work without errors
        assert detector.config.target_color == "#FF0000"
        assert detector.config.min_area == 100


class TestContourFixtures:
    """Tests using known contour fixtures with specific shape values."""

    @pytest.fixture
    def circular_contour(self) -> np.ndarray:
        """Create a nearly circular contour."""
        # Approximate circle with polygon
        angles = np.linspace(0, 2 * np.pi, 20)
        radius = 50
        points = np.array(
            [[[int(radius * np.cos(a) + 50), int(radius * np.sin(a) + 50)]] for a in angles],
            dtype=np.int32,
        )
        return points

    @pytest.fixture
    def elongated_contour(self) -> np.ndarray:
        """Create an elongated rectangular contour."""
        return np.array(
            [[[0, 0]], [[200, 0]], [[200, 10]], [[0, 10]]],
            dtype=np.int32,
        )

    @pytest.fixture
    def irregular_contour(self) -> np.ndarray:
        """Create an irregular/fragmented shape contour."""
        # L-shaped contour
        return np.array(
            [[[0, 0]], [[100, 0]], [[100, 40]], [[40, 40]], [[40, 100]], [[0, 100]]],
            dtype=np.int32,
        )

    def test_circular_contour_passes_circularity_filter(self, circular_contour: np.ndarray) -> None:
        """Test that circular contours pass circularity filter."""
        features = extract_features(circular_contour)

        # Circular contour should have high circularity
        assert features.circularity > 0.5

    def test_elongated_contour_filtered_by_aspect_ratio(
        self, elongated_contour: np.ndarray
    ) -> None:
        """Test that elongated contours are filtered by aspect ratio."""
        features = extract_features(elongated_contour)

        # Elongated contour should have high aspect ratio
        assert features.aspect_ratio > 10.0

        # Should be filtered by aspect ratio constraint
        filtered, _ = filter_contours(
            [elongated_contour],
            min_area=0,
            max_area=100000,
            max_aspect_ratio=5.0,
        )
        assert len(filtered) == 0

    def test_irregular_contour_filtered_by_shape_params(
        self, irregular_contour: np.ndarray
    ) -> None:
        """Test that irregular contours are filtered by shape parameters."""
        features = extract_features(irregular_contour)

        # Irregular contour should have lower solidity/extent
        # L-shape has lower solidity due to concavity
        assert features.solidity < 1.0

        # Should be filtered by solidity constraint
        filtered, _ = filter_contours(
            [irregular_contour],
            min_area=0,
            max_area=100000,
            min_solidity=0.9,
        )
        # L-shape should not pass strict solidity filter
        assert len(filtered) == 0

    def test_multiple_contours_with_mixed_shapes(
        self,
        circular_contour: np.ndarray,
        elongated_contour: np.ndarray,
        irregular_contour: np.ndarray,
    ) -> None:
        """Test filtering of multiple contours with mixed shapes."""
        contours = [circular_contour, elongated_contour, irregular_contour]

        # Area-only filter (should keep all)
        filtered_area, _ = filter_contours(
            contours,
            min_area=0,
            max_area=100000,
        )
        assert len(filtered_area) == 3

        # Shape filter (should keep only circular)
        filtered_shape, features = filter_contours(
            contours,
            min_area=0,
            max_area=100000,
            min_circularity=0.5,
            min_solidity=0.8,
            max_aspect_ratio=3.0,
        )
        # Only circular should pass
        assert len(filtered_shape) == 1


class TestCalibrationIntegration:
    """Integration tests for calibration with detection."""

    @pytest.fixture
    def sample_contours(self) -> list[np.ndarray]:
        """Create sample contours for calibration testing."""
        contours = []
        for i in range(10):
            size = 30 + i * 10
            contour = np.array(
                [[[0, 0]], [[size, 0]], [[size, size]], [[0, size]]],
                dtype=np.int32,
            )
            contours.append(contour)
        return contours

    def test_calibration_produces_valid_thresholds(self, sample_contours: list[np.ndarray]) -> None:
        """Test that calibration produces valid thresholds."""
        thresholds = calibrate_from_sample(sample_contours, percentile=10.0)

        # All thresholds should be in valid ranges
        assert 0.0 <= thresholds.min_circularity <= 1.0
        assert 0.0 <= thresholds.min_solidity <= 1.0
        assert 0.0 <= thresholds.min_extent <= 1.0
        assert thresholds.max_aspect_ratio >= 1.0
        assert thresholds.sample_size == len(sample_contours)
        assert 0.0 <= thresholds.confidence <= 1.0

    def test_calibration_thresholds_filter_correctly(
        self, sample_contours: list[np.ndarray]
    ) -> None:
        """Test that calibrated thresholds correctly filter contours."""
        thresholds = calibrate_from_sample(sample_contours, percentile=10.0)

        # Apply thresholds
        filtered, _ = filter_contours(
            sample_contours,
            min_area=0,
            max_area=100000,
            min_circularity=thresholds.min_circularity,
            min_solidity=thresholds.min_solidity,
            min_extent=thresholds.min_extent,
            max_aspect_ratio=thresholds.max_aspect_ratio,
        )

        # Most contours should pass (calibrated from same sample)
        # At 10th percentile, we expect most to pass
        assert len(filtered) >= len(sample_contours) // 2
