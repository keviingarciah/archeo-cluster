"""Spatial analysis and GeoJSON export."""

from __future__ import annotations

from archeo_cluster.core.spatial.analysis import (
    ANNResult,
    DescriptiveStats,
    compute_ann_index,
    generate_descriptive_stats,
    plot_ann_results,
    plot_boxplots,
    run_spatial_analysis,
)
from archeo_cluster.core.spatial.geojson import (
    ImageReference,
    export_clusters_to_geojson,
    export_to_geojson,
)

__all__ = [
    # Analysis
    "ANNResult",
    "DescriptiveStats",
    "compute_ann_index",
    "generate_descriptive_stats",
    "plot_ann_results",
    "plot_boxplots",
    "run_spatial_analysis",
    # GeoJSON
    "ImageReference",
    "export_clusters_to_geojson",
    "export_to_geojson",
]
