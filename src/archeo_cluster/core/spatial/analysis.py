"""Spatial analysis and statistics for clustered data."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial import KDTree

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


@dataclass
class ANNResult:
    """Result of Average Nearest Neighbor analysis.

    Attributes:
        cluster_id: Cluster identifier.
        r_index: ANN R-index value.
        interpretation: Spatial pattern interpretation.
    """

    cluster_id: int
    r_index: float | None
    interpretation: str


@dataclass
class DescriptiveStats:
    """Descriptive statistics for a cluster.

    Attributes:
        cluster_id: Cluster identifier.
        area_mean: Mean area of objects.
        area_std: Standard deviation of area.
        area_min: Minimum area.
        area_max: Maximum area.
        perimeter_mean: Mean perimeter.
        perimeter_std: Standard deviation of perimeter.
        count: Number of objects in cluster.
    """

    cluster_id: int
    area_mean: float
    area_std: float
    area_min: float
    area_max: float
    perimeter_mean: float
    perimeter_std: float
    count: int


def compute_ann_index(
    df: pd.DataFrame,
    cluster_col: str = "cluster",
) -> list[ANNResult]:
    """Compute Average Nearest Neighbor index for each cluster.

    The ANN index (R) indicates spatial clustering:
    - R < 1: Clustered pattern
    - R = 1: Random pattern
    - R > 1: Dispersed pattern

    Args:
        df: DataFrame with centroid_x, centroid_y, and cluster columns.
        cluster_col: Name of the cluster column.

    Returns:
        List of ANNResult for each cluster.
    """
    results: list[ANNResult] = []

    # Calculate study area bounds
    x_range = df["centroid_x"].max() - df["centroid_x"].min()
    y_range = df["centroid_y"].max() - df["centroid_y"].min()
    total_area = x_range * y_range

    if total_area == 0:
        logger.warning("Study area has zero extent")
        # Still process clusters but mark them as insufficient for spatial analysis
        for cluster_id in sorted(df[cluster_col].unique()):
            results.append(
                ANNResult(
                    cluster_id=int(cluster_id),
                    r_index=None,
                    interpretation="Insufficient points",
                )
            )
        return results

    for cluster_id in sorted(df[cluster_col].unique()):
        cluster_points = df[df[cluster_col] == cluster_id][["centroid_x", "centroid_y"]].values

        n_points = len(cluster_points)

        if n_points < 2:
            results.append(
                ANNResult(
                    cluster_id=int(cluster_id),
                    r_index=None,
                    interpretation="Insufficient points",
                )
            )
            continue

        # Build KD-tree for efficient nearest neighbor search
        tree = KDTree(cluster_points)
        distances, _ = tree.query(cluster_points, k=2)
        nn_distances = distances[:, 1]  # Distance to nearest neighbor (not self)

        # Calculate observed mean nearest neighbor distance
        mean_nn_distance = float(np.mean(nn_distances))

        # Calculate expected mean distance for random pattern
        point_density = n_points / total_area
        expected_distance = 0.5 / np.sqrt(point_density)

        # Calculate R index
        r_index = mean_nn_distance / expected_distance

        # Interpret the result
        if r_index < 0.9:
            interpretation = "Clustered"
        elif r_index > 1.1:
            interpretation = "Dispersed"
        else:
            interpretation = "Random"

        results.append(
            ANNResult(
                cluster_id=int(cluster_id),
                r_index=round(r_index, 3),
                interpretation=interpretation,
            )
        )

    return results


def generate_descriptive_stats(
    df: pd.DataFrame,
    cluster_col: str = "cluster",
) -> list[DescriptiveStats]:
    """Generate descriptive statistics for each cluster.

    Args:
        df: DataFrame with area, perimeter, and cluster columns.
        cluster_col: Name of the cluster column.

    Returns:
        List of DescriptiveStats for each cluster.
    """
    results: list[DescriptiveStats] = []

    for cluster_id in sorted(df[cluster_col].unique()):
        cluster_df = df[df[cluster_col] == cluster_id]

        stats = DescriptiveStats(
            cluster_id=int(cluster_id),
            area_mean=float(cluster_df["area"].mean()),
            area_std=float(cluster_df["area"].std()) if len(cluster_df) > 1 else 0.0,
            area_min=float(cluster_df["area"].min()),
            area_max=float(cluster_df["area"].max()),
            perimeter_mean=float(cluster_df["perimeter"].mean()),
            perimeter_std=(float(cluster_df["perimeter"].std()) if len(cluster_df) > 1 else 0.0),
            count=len(cluster_df),
        )
        results.append(stats)

    return results


def plot_boxplots(
    df: pd.DataFrame,
    output_dir: Path | str,
    cluster_col: str = "cluster",
) -> None:
    """Generate boxplots for morphological features by cluster.

    Args:
        df: DataFrame with morphological features and cluster columns.
        output_dir: Directory to save plots.
        cluster_col: Name of the cluster column.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set(style="whitegrid")

    features_to_plot = ["area", "perimeter", "circularity", "aspect_ratio", "solidity"]

    for feature in features_to_plot:
        if feature not in df.columns:
            logger.warning("Column '%s' not found in DataFrame, skipping...", feature)
            continue

        plt.figure(figsize=(10, 6))
        sns.boxplot(
            x=cluster_col, y=feature, hue=cluster_col, data=df, palette="Set2", legend=False
        )
        plt.title(f"Distribution of {feature.capitalize()} by Cluster", fontsize=14)
        plt.xlabel("Cluster", fontsize=12)
        plt.ylabel(feature.capitalize(), fontsize=12)
        plt.tight_layout()

        output_path = output_dir / f"boxplot_{feature}.png"
        plt.savefig(output_path, dpi=150)
        plt.close()
        logger.debug("Saved boxplot to %s", output_path)


def plot_ann_results(
    ann_results: list[ANNResult],
    output_path: Path | str,
) -> None:
    """Plot ANN index results as a bar chart.

    Args:
        ann_results: List of ANN analysis results.
        output_path: Path to save the plot.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Filter out results without R-index
    valid_results = [r for r in ann_results if r.r_index is not None]

    if not valid_results:
        logger.warning("No valid ANN results to plot")
        return

    clusters = [str(r.cluster_id) for r in valid_results]
    r_values: list[float] = [r.r_index for r in valid_results if r.r_index is not None]
    interpretations = [r.interpretation for r in valid_results]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(clusters, r_values, color="skyblue", edgecolor="navy")

    # Add interpretation labels
    for bar, label in zip(bars, interpretations, strict=True):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.05,
            label,
            ha="center",
            fontsize=9,
        )

    plt.axhline(y=1.0, color="red", linestyle="--", alpha=0.7, label="Random (R=1)")
    plt.xlabel("Cluster", fontsize=12)
    plt.ylabel("ANN R-Index", fontsize=12)
    plt.title("Spatial Distribution Analysis by Cluster", fontsize=14)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.debug("Saved ANN plot to %s", output_path)


def plot_spatial_map(
    df: pd.DataFrame,
    output_dir: Path | str,
    cluster_col: str = "cluster",
) -> None:
    """Generate spatial distribution map with objects colored by cluster.

    Creates a scatter plot showing object positions in image coordinates,
    with colors indicating cluster membership.

    Args:
        df: DataFrame with centroid_x, centroid_y, and cluster columns.
        output_dir: Directory to save the plot.
        cluster_col: Name of the cluster column.

    Note:
        The Y-axis is inverted to match image coordinate systems where
        the origin (0,0) is at the top-left corner.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 10))

    clusters = sorted(df[cluster_col].unique())
    cmap = plt.get_cmap("Set2")
    colors = [cmap(i / max(len(clusters) - 1, 1)) for i in range(len(clusters))]

    for i, cluster_id in enumerate(clusters):
        cluster_data = df[df[cluster_col] == cluster_id]
        plt.scatter(
            cluster_data["centroid_x"],
            cluster_data["centroid_y"],
            c=[colors[i]],
            label=f"Cluster {cluster_id}",
            alpha=0.7,
            s=50,
            edgecolors="black",
            linewidths=0.5,
        )

    plt.gca().invert_yaxis()

    plt.axis("equal")

    plt.xlabel("X Position (pixels)", fontsize=12)
    plt.ylabel("Y Position (pixels)", fontsize=12)
    plt.title("Spatial Distribution of Objects by Cluster", fontsize=14)
    plt.legend(title="Clusters", loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = output_dir / "spatial_distribution_map.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.debug("Saved spatial map to %s", output_path)


def run_spatial_analysis(
    csv_path: Path | str,
    output_dir: Path | str = "plots",
) -> tuple[list[DescriptiveStats], list[ANNResult]]:
    """Run complete spatial analysis on clustered data.

    Args:
        csv_path: Path to the clustered CSV file.
        output_dir: Directory for output files.

    Returns:
        Tuple of (descriptive_stats, ann_results).
    """
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = pd.read_csv(csv_path)
    logger.info("Loaded %d records from %s", len(df), csv_path)

    # Verify required columns
    required = ["area", "perimeter", "cluster", "centroid_x", "centroid_y"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Ensure numeric types
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Generate descriptive statistics
    desc_stats = generate_descriptive_stats(df)

    # Save descriptive stats
    stats_df = pd.DataFrame(
        [
            {
                "cluster": s.cluster_id,
                "count": s.count,
                "area_mean": round(s.area_mean, 2),
                "area_std": round(s.area_std, 2),
                "area_min": round(s.area_min, 2),
                "area_max": round(s.area_max, 2),
                "perimeter_mean": round(s.perimeter_mean, 2),
                "perimeter_std": round(s.perimeter_std, 2),
            }
            for s in desc_stats
        ]
    )
    stats_df.to_csv(output_dir / "descriptive_stats.csv", index=False)

    plot_boxplots(df, output_dir)

    plot_spatial_map(df, output_dir)

    ann_results = compute_ann_index(df)

    # Save ANN results
    ann_df = pd.DataFrame(
        [
            {"cluster": r.cluster_id, "R_index": r.r_index, "interpretation": r.interpretation}
            for r in ann_results
        ]
    )
    ann_df.to_csv(output_dir / "ann_results.csv", index=False)

    # Plot ANN results
    plot_ann_results(ann_results, output_dir / "ann_results.png")

    logger.info("Spatial analysis complete. Results saved to %s", output_dir)

    return desc_stats, ann_results
