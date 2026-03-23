"""GeoJSON export for QGIS visualization."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ImageReference:
    """Reference data for georeferencing pixel coordinates.

    Attributes:
        origin_x: X coordinate of image origin in real-world units.
        origin_y: Y coordinate of image origin in real-world units.
        pixel_size_x: Size of one pixel in X direction (real-world units).
        pixel_size_y: Size of one pixel in Y direction (real-world units).
        crs: Coordinate reference system. None indicates pixel/local coordinates.
    """

    origin_x: float
    origin_y: float
    pixel_size_x: float
    pixel_size_y: float
    crs: str | None = None

    def pixel_to_geo(self, pixel_x: float, pixel_y: float) -> tuple[float, float]:
        """Convert pixel coordinates to geographic coordinates.

        Args:
            pixel_x: X coordinate in pixels.
            pixel_y: Y coordinate in pixels.

        Returns:
            Tuple of (longitude, latitude) or (x, y) in the target CRS.
        """
        geo_x = self.origin_x + (pixel_x * self.pixel_size_x)
        geo_y = self.origin_y - (pixel_y * self.pixel_size_y)  # Y often inverted
        return geo_x, geo_y


def create_feature(
    coords: tuple[float, float],
    properties: dict[str, Any],
) -> dict[str, Any]:
    """Create a GeoJSON Point feature.

    Args:
        coords: (longitude, latitude) coordinates.
        properties: Feature properties.

    Returns:
        GeoJSON feature dictionary.
    """
    return {
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [coords[0], coords[1]],
        },
        "properties": properties,
    }


def export_to_geojson(
    df: pd.DataFrame,
    output_path: Path | str,
    image_reference: ImageReference | None = None,
) -> None:
    """Export clustered data to GeoJSON format.

    Args:
        df: DataFrame with centroid_x, centroid_y, and other columns.
        output_path: Path for output GeoJSON file.
        image_reference: Optional reference for georeferencing.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    features: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        pixel_x = float(row["centroid_x"])
        pixel_y = float(row["centroid_y"])

        # Convert to geographic coordinates if reference provided
        if image_reference:
            coords = image_reference.pixel_to_geo(pixel_x, pixel_y)
        else:
            coords = (pixel_x, pixel_y)

        # Build properties from all columns except coordinates
        properties = {
            col: (
                int(row[col])
                if isinstance(row[col], (int, float)) and col in ["cluster", "contour_index"]
                else float(row[col])
                if isinstance(row[col], float)
                else row[col]
            )
            for col in df.columns
            if col not in ["centroid_x", "centroid_y"]
        }

        features.append(create_feature(coords, properties))

    if not image_reference or not image_reference.crs:
        logger.warning(
            "Exporting GeoJSON without georeferencing. "
            "Coordinates are in pixel space, not geographic CRS."
        )

    geojson = {
        "type": "FeatureCollection",
        "crs": {
            "type": "name",
            "properties": {
                "name": (
                    image_reference.crs
                    if image_reference and image_reference.crs
                    else "Simple Cartesian / Pixel Space (Local Coordinates)"
                )
            },
        },
        "features": features,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(geojson, f, indent=2)

    logger.info("Exported %d features to %s", len(features), output_path)


def export_clusters_to_geojson(
    csv_path: Path | str,
    output_path: Path | str,
    image_reference: ImageReference | None = None,
) -> None:
    """Export clustered CSV data to GeoJSON.

    Args:
        csv_path: Path to input clustered CSV file.
        output_path: Path for output GeoJSON file.
        image_reference: Optional reference for georeferencing.
    """
    df = pd.read_csv(csv_path)
    export_to_geojson(df, output_path, image_reference)
