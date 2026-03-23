"""Tests for configuration models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from archeo_cluster.models import DetectionConfig


class TestDetectionConfigDefaults:
    """Tests for DetectionConfig default values."""

    def test_default_shape_parameters(self) -> None:
        """Test default values for shape filtering parameters."""
        config = DetectionConfig()
        assert config.min_circularity == 0.0
        assert config.min_solidity == 0.0
        assert config.min_extent == 0.0
        assert config.max_aspect_ratio == 5.0

    def test_default_hsv_parameters(self) -> None:
        """Test permissive default values for HSV parameters."""
        config = DetectionConfig()
        assert config.saturation_offset == 50
        assert config.value_offset == 50

    def test_default_calibration_parameters(self) -> None:
        """Test default values for auto-calibration parameters."""
        config = DetectionConfig()
        assert config.auto_calibrate is False
        assert config.calibration_percentile == 10.0

    def test_backward_compatible_defaults(self) -> None:
        """Test that existing configuration without shape params works."""
        # This should not raise - all new parameters have defaults
        config = DetectionConfig(
            target_color="#A98876",
            min_area=50,
            max_area=500000,
        )
        assert config.min_circularity == 0.0  # Default
        assert config.min_solidity == 0.0  # Default


class TestDetectionConfigValidation:
    """Tests for DetectionConfig parameter validation."""

    # min_circularity validation
    def test_min_circularity_valid_boundary_values(self) -> None:
        """Test that boundary values for min_circularity are valid."""
        config_min = DetectionConfig(min_circularity=0.0)
        assert config_min.min_circularity == 0.0

        config_max = DetectionConfig(min_circularity=1.0)
        assert config_max.min_circularity == 1.0

    def test_min_circularity_invalid_negative(self) -> None:
        """Test that negative min_circularity is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(min_circularity=-0.1)

    def test_min_circularity_invalid_above_one(self) -> None:
        """Test that min_circularity > 1.0 is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(min_circularity=1.5)

    # min_solidity validation
    def test_min_solidity_valid_boundary_values(self) -> None:
        """Test that boundary values for min_solidity are valid."""
        config_min = DetectionConfig(min_solidity=0.0)
        assert config_min.min_solidity == 0.0

        config_max = DetectionConfig(min_solidity=1.0)
        assert config_max.min_solidity == 1.0

    def test_min_solidity_invalid_negative(self) -> None:
        """Test that negative min_solidity is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(min_solidity=-0.1)

    def test_min_solidity_invalid_above_one(self) -> None:
        """Test that min_solidity > 1.0 is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(min_solidity=1.5)

    # min_extent validation
    def test_min_extent_valid_boundary_values(self) -> None:
        """Test that boundary values for min_extent are valid."""
        config_min = DetectionConfig(min_extent=0.0)
        assert config_min.min_extent == 0.0

        config_max = DetectionConfig(min_extent=1.0)
        assert config_max.min_extent == 1.0

    def test_min_extent_invalid_negative(self) -> None:
        """Test that negative min_extent is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(min_extent=-0.1)

    def test_min_extent_invalid_above_one(self) -> None:
        """Test that min_extent > 1.0 is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(min_extent=1.5)

    # max_aspect_ratio validation
    def test_max_aspect_ratio_valid_minimum(self) -> None:
        """Test that max_aspect_ratio minimum value (1.0) is valid."""
        config = DetectionConfig(max_aspect_ratio=1.0)
        assert config.max_aspect_ratio == 1.0

    def test_max_aspect_ratio_valid_large_value(self) -> None:
        """Test that large max_aspect_ratio values are valid."""
        config = DetectionConfig(max_aspect_ratio=100.0)
        assert config.max_aspect_ratio == 100.0

    def test_max_aspect_ratio_invalid_below_one(self) -> None:
        """Test that max_aspect_ratio < 1.0 is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(max_aspect_ratio=0.5)

    # calibration_percentile validation
    def test_calibration_percentile_valid_boundary_values(self) -> None:
        """Test that boundary values for calibration_percentile are valid."""
        config_min = DetectionConfig(calibration_percentile=0.0)
        assert config_min.calibration_percentile == 0.0

        config_max = DetectionConfig(calibration_percentile=50.0)
        assert config_max.calibration_percentile == 50.0

    def test_calibration_percentile_invalid_negative(self) -> None:
        """Test that negative calibration_percentile is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(calibration_percentile=-1.0)

    def test_calibration_percentile_invalid_above_fifty(self) -> None:
        """Test that calibration_percentile > 50.0 is rejected."""
        with pytest.raises(ValidationError):
            DetectionConfig(calibration_percentile=60.0)


class TestDetectionConfigCustomValues:
    """Tests for DetectionConfig with custom values."""

    def test_custom_shape_parameters(self) -> None:
        """Test configuration with custom shape parameters."""
        config = DetectionConfig(
            min_circularity=0.4,
            min_solidity=0.6,
            min_extent=0.4,
            max_aspect_ratio=3.0,
        )
        assert config.min_circularity == 0.4
        assert config.min_solidity == 0.6
        assert config.min_extent == 0.4
        assert config.max_aspect_ratio == 3.0

    def test_custom_hsv_parameters(self) -> None:
        """Test configuration with custom HSV parameters."""
        config = DetectionConfig(
            saturation_offset=50,
            value_offset=60,
        )
        assert config.saturation_offset == 50
        assert config.value_offset == 60

    def test_auto_calibrate_enabled(self) -> None:
        """Test configuration with auto-calibration enabled."""
        config = DetectionConfig(
            auto_calibrate=True,
            calibration_percentile=15.0,
        )
        assert config.auto_calibrate is True
        assert config.calibration_percentile == 15.0


class TestDetectionConfigEdgeCases:
    """Tests for DetectionConfig edge cases."""

    def test_all_shape_filters_disabled_via_zero(self) -> None:
        """Test that setting all min thresholds to 0 disables shape filtering."""
        config = DetectionConfig(
            min_circularity=0.0,
            min_solidity=0.0,
            min_extent=0.0,
        )
        # All thresholds at minimum - effectively disables filtering
        assert config.min_circularity == 0.0
        assert config.min_solidity == 0.0
        assert config.min_extent == 0.0

    def test_strict_shape_filtering(self) -> None:
        """Test configuration for strict shape filtering."""
        config = DetectionConfig(
            min_circularity=0.8,  # Only very circular shapes
            min_solidity=0.9,  # Only very solid shapes
            min_extent=0.7,  # Only very compact shapes
            max_aspect_ratio=2.0,  # Only near-square shapes
        )
        assert config.min_circularity == 0.8
        assert config.min_solidity == 0.9
        assert config.min_extent == 0.7
        assert config.max_aspect_ratio == 2.0

    def test_permissive_shape_filtering(self) -> None:
        """Test configuration for permissive shape filtering."""
        config = DetectionConfig(
            min_circularity=0.01,  # Very permissive
            min_solidity=0.1,  # Very permissive
            min_extent=0.05,  # Very permissive
            max_aspect_ratio=20.0,  # Allow elongated shapes
        )
        assert config.min_circularity == 0.01
        assert config.min_solidity == 0.1
        assert config.min_extent == 0.05
        assert config.max_aspect_ratio == 20.0
