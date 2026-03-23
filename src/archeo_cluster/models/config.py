"""Configuration models using Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field


class DetectionConfig(BaseModel):
    """Configuration for object detection parameters.

    Attributes:
        target_color: Hex color code of the target object (e.g., "#A98876").
        min_area: Minimum contour area in pixels to be considered valid.
        max_area: Maximum contour area in pixels to be considered valid.
        kernel_size: Size of the morphological operation kernel.
        hue_offset: Tolerance for hue channel in HSV color matching.
        saturation_offset: Tolerance for saturation channel in HSV.
        value_offset: Tolerance for value channel in HSV.
        min_circularity: Minimum circularity ratio for shape filtering (0-1).
        min_solidity: Minimum solidity ratio for shape filtering (0-1).
        min_extent: Minimum extent ratio for shape filtering (0-1).
        max_aspect_ratio: Maximum aspect ratio for shape filtering (>=1).
        auto_calibrate: Enable automatic threshold calibration from detected objects.
        calibration_percentile: Percentile for threshold calibration (0-50).
    """

    target_color: str = Field(default="#A98876", description="Target color in hex format")
    min_area: Annotated[int, Field(ge=1)] = Field(
        default=50, description="Minimum contour area in pixels"
    )
    max_area: Annotated[int, Field(ge=1)] = Field(
        default=500000, description="Maximum contour area in pixels"
    )
    kernel_size: tuple[int, int] = Field(default=(5, 5), description="Morphological kernel size")
    hue_offset: Annotated[int, Field(ge=0, le=90)] = Field(
        default=10, description="Hue tolerance for color matching"
    )
    saturation_offset: Annotated[int, Field(ge=0, le=127)] = Field(
        default=50, description="Saturation tolerance for color matching"
    )
    value_offset: Annotated[int, Field(ge=0, le=127)] = Field(
        default=50, description="Value tolerance for color matching"
    )
    # Shape filtering parameters
    min_circularity: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=0.0, description="Minimum circularity (0=irregular, 1=perfect circle)"
    )
    min_solidity: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=0.0, description="Minimum solidity (area/convex_hull_area)"
    )
    min_extent: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=0.0, description="Minimum extent (area/bounding_rect_area)"
    )
    max_aspect_ratio: Annotated[float, Field(ge=1.0)] = Field(
        default=5.0, description="Maximum aspect ratio (width/height)"
    )
    # Auto-calibration
    auto_calibrate: bool = Field(
        default=False, description="Automatically calibrate thresholds from detected objects"
    )
    calibration_percentile: Annotated[float, Field(ge=0.0, le=50.0)] = Field(
        default=10.0, description="Percentile for threshold calibration (lower = more filtering)"
    )


class ClusteringConfig(BaseModel):
    """Configuration for K-Means clustering parameters.

    Attributes:
        max_k: Maximum number of clusters to evaluate in elbow method.
        random_state: Random seed for reproducibility.
        min_samples_per_cluster: Minimum samples required to form a cluster.
        compute_silhouette: Whether to compute silhouette scores as complementary
            validation metric alongside the elbow method.
    """

    max_k: Annotated[int, Field(ge=2, le=50)] = Field(
        default=10, description="Maximum clusters for elbow method"
    )
    random_state: int = Field(default=42, description="Random seed for reproducibility")
    min_samples_per_cluster: Annotated[int, Field(ge=1)] = Field(
        default=2, description="Minimum samples per cluster"
    )
    compute_silhouette: bool = Field(
        default=True, description="Compute silhouette scores for validation"
    )


class PathConfig(BaseModel):
    """Configuration for file paths.

    Attributes:
        data_dir: Base directory for input data.
        results_dir: Directory for output results.
        plots_dir: Directory for generated plots.
    """

    data_dir: Path = Field(default=Path("data"), description="Input data directory")
    results_dir: Path = Field(default=Path("results"), description="Output results directory")
    plots_dir: Path = Field(default=Path("plots"), description="Plots output directory")

    def ensure_directories(self) -> None:
        """Create output directories if they don't exist."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)


class AppConfig(BaseModel):
    """Main application configuration.

    Combines all sub-configurations into a single model.
    """

    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    paths: PathConfig = Field(default_factory=PathConfig)
    debug: bool = Field(default=False, description="Enable debug mode")
    log_level: str = Field(default="INFO", description="Logging level")

    @classmethod
    def from_yaml(cls, path: Path) -> AppConfig:
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            AppConfig instance with loaded values.
        """
        import yaml

        with path.open() as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data or {})

    def to_yaml(self, path: Path) -> None:
        """Save configuration to a YAML file.

        Args:
            path: Path to save the YAML configuration file.
        """
        import yaml

        with path.open("w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)
