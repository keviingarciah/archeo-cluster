"""Data models for detection results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from numpy.typing import NDArray


class ContourFeatures(BaseModel):
    """Features extracted from a single contour.

    Attributes:
        area: Area of the contour in pixels.
        perimeter: Perimeter of the contour in pixels.
        centroid_x: X coordinate of the centroid (spatial, not for clustering).
        centroid_y: Y coordinate of the centroid (spatial, not for clustering).
        circularity: Measure of how circular the shape is (1.0 = perfect circle).
        aspect_ratio: Ratio of width to height of bounding rectangle.
        solidity: Ratio of contour area to convex hull area.
        extent: Ratio of contour area to bounding rectangle area.
    """

    area: float = Field(ge=0, description="Contour area in pixels")
    perimeter: float = Field(ge=0, description="Contour perimeter in pixels")
    centroid_x: int = Field(description="X coordinate of centroid")
    centroid_y: int = Field(description="Y coordinate of centroid")
    circularity: float = Field(ge=0, description="Circularity (4*pi*area/perimeter^2)")
    aspect_ratio: float = Field(ge=0, description="Aspect ratio (width/height)")
    solidity: float = Field(ge=0, description="Solidity (area/convex_hull_area)")
    extent: float = Field(ge=0, description="Extent (area/bounding_rect_area)")


class DetectedObject(BaseModel):
    """A detected object with its features and metadata.

    Attributes:
        image_name: Name of the source image.
        contour_index: Index of the contour within the image.
        features: Extracted features for this object.
    """

    image_name: str = Field(description="Source image filename")
    contour_index: int = Field(ge=0, description="Contour index in image")
    features: ContourFeatures = Field(description="Extracted contour features")


@dataclass
class DetectionResult:
    """Result of object detection on a single image.

    Attributes:
        image_name: Name of the processed image.
        contours: List of detected contours as numpy arrays.
        objects: List of detected objects with features.
        processing_steps: Dictionary of intermediate processing images.
    """

    image_name: str
    contours: list[NDArray[Any]] = field(default_factory=list)
    objects: list[DetectedObject] = field(default_factory=list)
    processing_steps: dict[str, NDArray[Any]] = field(default_factory=dict)

    @property
    def count(self) -> int:
        """Return the number of detected objects."""
        return len(self.objects)

    def to_feature_rows(self) -> list[dict[str, float | int | str]]:
        """Convert detection results to a list of feature dictionaries.

        Returns:
            List of dictionaries suitable for DataFrame creation.
        """
        return [
            {
                "image_filename": self.image_name,
                "contour_index": obj.contour_index,
                "area": obj.features.area,
                "perimeter": obj.features.perimeter,
                "centroid_x": obj.features.centroid_x,
                "centroid_y": obj.features.centroid_y,
                "circularity": obj.features.circularity,
                "aspect_ratio": obj.features.aspect_ratio,
                "solidity": obj.features.solidity,
                "extent": obj.features.extent,
            }
            for obj in self.objects
        ]


@dataclass
class BatchDetectionResult:
    """Results from processing multiple images.

    Attributes:
        results: List of detection results for each image.
    """

    results: list[DetectionResult] = field(default_factory=list)

    @property
    def total_objects(self) -> int:
        """Return total number of detected objects across all images."""
        return sum(r.count for r in self.results)

    @property
    def image_count(self) -> int:
        """Return the number of processed images."""
        return len(self.results)

    def to_feature_rows(self) -> list[dict[str, float | int | str]]:
        """Convert all detection results to feature dictionaries.

        Returns:
            List of all feature dictionaries from all images.
        """
        rows: list[dict[str, float | int | str]] = []
        for result in self.results:
            rows.extend(result.to_feature_rows())
        return rows
