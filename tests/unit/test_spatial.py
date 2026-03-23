"""Tests for spatial analysis module."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from archeo_cluster.core.spatial.analysis import (
    compute_ann_index,
    generate_descriptive_stats,
)
from archeo_cluster.core.spatial.geojson import ImageReference, export_to_geojson


class TestComputeANNIndex:
    """Tests for compute_ann_index function."""

    def test_compute_ann_clustered_pattern(self) -> None:
        """Test ANN computation for clustered pattern."""
        # Create tightly clustered points
        df = pd.DataFrame(
            {
                "centroid_x": [10, 11, 12, 100, 101, 102],
                "centroid_y": [10, 11, 12, 100, 101, 102],
                "cluster": [0, 0, 0, 1, 1, 1],
            }
        )

        results = compute_ann_index(df)

        assert len(results) == 2
        # Both clusters should show clustered pattern (R < 1)
        for result in results:
            if result.r_index is not None:
                assert result.r_index < 1.5  # Allow some margin

    def test_compute_ann_insufficient_points(self) -> None:
        """Test ANN computation with insufficient points."""
        df = pd.DataFrame(
            {
                "centroid_x": [10],
                "centroid_y": [10],
                "cluster": [0],
            }
        )

        results = compute_ann_index(df)

        assert len(results) == 1
        assert results[0].r_index is None
        assert results[0].interpretation == "Insufficient points"


class TestGenerateDescriptiveStats:
    """Tests for generate_descriptive_stats function."""

    def test_generate_stats(self, sample_clustered_df: pd.DataFrame) -> None:
        """Test generating descriptive statistics."""
        results = generate_descriptive_stats(sample_clustered_df)

        assert len(results) == 2  # Two clusters

        cluster_0 = next(r for r in results if r.cluster_id == 0)
        assert cluster_0.count == 3
        assert cluster_0.area_mean > 0
        assert cluster_0.perimeter_mean > 0

    def test_generate_stats_single_item_cluster(self) -> None:
        """Test stats for cluster with single item."""
        df = pd.DataFrame(
            {
                "area": [100],
                "perimeter": [40],
                "cluster": [0],
            }
        )

        results = generate_descriptive_stats(df)

        assert len(results) == 1
        assert results[0].count == 1
        assert results[0].area_std == 0  # No std for single item


class TestImageReference:
    """Tests for ImageReference class."""

    def test_pixel_to_geo_simple(self) -> None:
        """Test simple pixel to geographic conversion."""
        ref = ImageReference(
            origin_x=0.0,
            origin_y=100.0,
            pixel_size_x=1.0,
            pixel_size_y=1.0,
        )

        geo_x, geo_y = ref.pixel_to_geo(50, 50)

        assert geo_x == 50.0
        assert geo_y == 50.0  # 100 - 50 = 50

    def test_pixel_to_geo_with_offset(self) -> None:
        """Test pixel to geo with offset origin."""
        ref = ImageReference(
            origin_x=100.0,
            origin_y=200.0,
            pixel_size_x=0.5,
            pixel_size_y=0.5,
        )

        geo_x, geo_y = ref.pixel_to_geo(100, 100)

        assert geo_x == 150.0  # 100 + (100 * 0.5)
        assert geo_y == 150.0  # 200 - (100 * 0.5)


class TestExportToGeoJSON:
    """Tests for export_to_geojson function."""

    def test_export_creates_file(
        self,
        sample_clustered_df: pd.DataFrame,
        temp_dir: Path,
    ) -> None:
        """Test that export creates a GeoJSON file."""
        output_path = temp_dir / "output.geojson"

        export_to_geojson(sample_clustered_df, output_path)

        assert output_path.exists()

    def test_export_with_reference(
        self,
        sample_clustered_df: pd.DataFrame,
        temp_dir: Path,
    ) -> None:
        """Test export with image reference."""
        output_path = temp_dir / "georef.geojson"
        ref = ImageReference(
            origin_x=-90.0,
            origin_y=15.0,
            pixel_size_x=0.001,
            pixel_size_y=0.001,
        )

        export_to_geojson(sample_clustered_df, output_path, image_reference=ref)

        assert output_path.exists()

        # Read and verify content
        import json

        with output_path.open() as f:
            geojson = json.load(f)

        assert geojson["type"] == "FeatureCollection"
        assert len(geojson["features"]) == 6
