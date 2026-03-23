"""K-Means clustering module."""

from __future__ import annotations

from archeo_cluster.core.clustering.elbow import (
    compute_inertias,
    compute_silhouette_scores,
    elbow_method,
    find_optimal_k,
    find_optimal_k_silhouette,
    silhouette_method,
)
from archeo_cluster.core.clustering.kmeans import KMeansAnalyzer
from archeo_cluster.core.clustering.visualization import (
    draw_cluster_groups,
    draw_clustered_centroids,
    plot_cluster_distribution,
    plot_elbow,
    plot_morphological_scatter,
    plot_silhouette,
)

__all__ = [
    "KMeansAnalyzer",
    # Elbow method functions
    "compute_inertias",
    "elbow_method",
    "find_optimal_k",
    # Silhouette method functions
    "compute_silhouette_scores",
    "find_optimal_k_silhouette",
    "silhouette_method",
    # Visualization functions
    "draw_clustered_centroids",
    "draw_cluster_groups",
    "plot_cluster_distribution",
    "plot_elbow",
    "plot_morphological_scatter",
    "plot_silhouette",
]
