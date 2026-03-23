"""Cluster visualization functions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from archeo_cluster.models import ElbowResult, SilhouetteResult

logger = logging.getLogger(__name__)

# Cluster colors for visualization (BGR format for OpenCV)
CLUSTER_COLORS = [
    (0, 255, 0),  # Green
    (255, 0, 0),  # Blue
    (0, 0, 255),  # Red
    (255, 255, 0),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
    (128, 0, 0),  # Dark Blue
    (0, 128, 0),  # Dark Green
    (0, 0, 128),  # Dark Red
    (128, 128, 0),  # Dark Cyan
]


def plot_elbow(
    elbow_result: ElbowResult,
    output_path: Path | str,
    title: str = "Elbow Method for Optimal K",
) -> None:
    """Generate and save elbow method plot.

    Args:
        elbow_result: Result from elbow method analysis.
        output_path: Path to save the plot.
        title: Plot title.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(elbow_result.k_values, elbow_result.inertias, "bo-", linewidth=2, markersize=8)
    plt.axvline(
        x=elbow_result.optimal_k,
        color="r",
        linestyle="--",
        linewidth=2,
        label=f"Optimal k = {elbow_result.optimal_k}",
    )
    plt.xlabel("Number of Clusters (k)", fontsize=12)
    plt.ylabel("Inertia", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.debug("Saved elbow plot to %s", output_path)


def plot_silhouette(
    silhouette_result: SilhouetteResult,
    output_path: Path | str,
    title: str = "Silhouette Analysis for Optimal K",
) -> None:
    """Generate and save silhouette score plot.

    Displays silhouette scores across K values, highlighting the optimal K
    with a vertical line. None values (k=1) are skipped in the plot.

    Args:
        silhouette_result: Result from silhouette analysis.
        output_path: Path to save the plot.
        title: Plot title.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Filter out None values for plotting
    valid_k = []
    valid_scores = []
    for k, score in zip(
        silhouette_result.k_values,
        silhouette_result.silhouette_scores,
        strict=True,
    ):
        if score is not None:
            valid_k.append(k)
            valid_scores.append(score)

    if not valid_k:
        logger.warning("No valid silhouette scores to plot")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(valid_k, valid_scores, "bo-", linewidth=2, markersize=8)

    # Highlight optimal K if available
    if silhouette_result.optimal_k is not None:
        plt.axvline(
            x=silhouette_result.optimal_k,
            color="r",
            linestyle="--",
            linewidth=2,
            label=f"Optimal k = {silhouette_result.optimal_k}",
        )

    plt.xlabel("Number of Clusters (k)", fontsize=12)
    plt.ylabel("Silhouette Score", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.debug("Saved silhouette plot to %s", output_path)


def plot_cluster_distribution(
    centroids_x: list[float],
    centroids_y: list[float],
    labels: list[int],
    output_path: Path | str,
    title: str = "Cluster Distribution",
) -> None:
    """Generate scatter plot of cluster distribution.

    Args:
        centroids_x: X coordinates of object centroids.
        centroids_y: Y coordinates of object centroids.
        labels: Cluster labels for each object.
        output_path: Path to save the plot.
        title: Plot title.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        centroids_x,
        centroids_y,
        c=labels,
        cmap="tab10",
        alpha=0.7,
        s=50,
        edgecolors="k",
        linewidth=0.5,
    )
    plt.xlabel("X Coordinate", fontsize=14)
    plt.ylabel("Y Coordinate", fontsize=14)
    plt.title(title, fontsize=16)
    plt.colorbar(scatter, label="Cluster")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.debug("Saved cluster distribution plot to %s", output_path)


def plot_morphological_scatter(
    df: pd.DataFrame,
    output_path: Path | str,
    title: str = "Morphological Clustering: Area vs Circularity",
) -> None:
    """Generate scatter plot of morphological features by cluster.

    Args:
        df: DataFrame with area, circularity, and cluster columns.
        output_path: Path to save the plot.
        title: Plot title.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        df["area"],
        df["circularity"],
        c=df["cluster"],
        cmap="tab10",
        alpha=0.7,
        s=50,
        edgecolors="k",
        linewidth=0.5,
    )
    plt.xlabel("Area (pixels)", fontsize=14)
    plt.ylabel("Circularity", fontsize=14)
    plt.title(title, fontsize=16)
    plt.colorbar(scatter, label="Cluster")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.debug("Saved morphological scatter plot to %s", output_path)


def draw_clustered_centroids(
    image: NDArray[np.uint8],
    centroids: NDArray[np.float64],
    labels: NDArray[np.int32],
) -> NDArray[np.uint8]:
    """Draw colored centroids with legend overlay.

    Draws solid circles at each centroid location colored by cluster,
    plus a semi-transparent legend in the top-right corner.

    Args:
        image: Input image in BGR format.
        centroids: Array of (x, y) centroid coordinates.
        labels: Cluster labels for each centroid.

    Returns:
        Image with colored centroids and legend.
    """
    result = image.copy()
    unique_labels = np.unique(labels)

    for centroid, label in zip(centroids, labels, strict=True):
        color = CLUSTER_COLORS[int(label) % len(CLUSTER_COLORS)]
        cv2.circle(
            result,
            (int(centroid[0]), int(centroid[1])),
            12,
            color,
            -1,
        )

    legend_width = 150
    legend_height = len(unique_labels) * 25 + 20
    overlay = result.copy()

    cv2.rectangle(
        overlay,
        (image.shape[1] - legend_width - 10, 10),
        (image.shape[1] - 10, legend_height),
        (255, 255, 255),
        -1,
    )
    cv2.addWeighted(overlay, 0.7, result, 0.3, 0, result)

    for i, cluster_id in enumerate(unique_labels):
        color = CLUSTER_COLORS[int(cluster_id) % len(CLUSTER_COLORS)]
        y_pos = 35 + i * 25
        cv2.circle(
            result,
            (image.shape[1] - legend_width + 10, y_pos),
            8,
            color,
            -1,
        )
        cv2.putText(
            result,
            f"Cluster {cluster_id}",
            (image.shape[1] - legend_width + 25, y_pos + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
        )

    return result


def draw_cluster_groups(
    image: NDArray[np.uint8],
    centroids: NDArray[np.float64],
    labels: NDArray[np.int32],
) -> NDArray[np.uint8]:
    """Draw cluster groups with rotated rectangles and element count legend.

    Uses cv2.minAreaRect() to draw rotated rectangles that enclose all
    points of each cluster. This provides a more compact and visually
    accurate grouping than circles, especially for elongated distributions.

    Args:
        image: Input image in BGR format.
        centroids: Array of (x, y) centroid coordinates.
        labels: Cluster labels for each centroid.

    Returns:
        Image with rotated rectangles, centroids, and count legend.
    """
    result = image.copy()
    unique_labels = np.unique(labels)

    for cluster_id in unique_labels:
        mask = labels == cluster_id
        cluster_points = centroids[mask]

        if len(cluster_points) >= 3:
            points_int = cluster_points.astype(np.int32)
            rect = cv2.minAreaRect(points_int)
            box = cv2.boxPoints(rect).astype(np.int32)
            color = CLUSTER_COLORS[int(cluster_id) % len(CLUSTER_COLORS)]
            cv2.drawContours(result, [box], 0, color, 2)

    for centroid, label in zip(centroids, labels, strict=True):
        color = CLUSTER_COLORS[int(label) % len(CLUSTER_COLORS)]
        cv2.circle(
            result,
            (int(centroid[0]), int(centroid[1])),
            12,
            color,
            -1,
        )

    legend_width = 180
    legend_height = len(unique_labels) * 25 + 20
    overlay = result.copy()

    cv2.rectangle(
        overlay,
        (image.shape[1] - legend_width - 10, 10),
        (image.shape[1] - 10, legend_height),
        (255, 255, 255),
        -1,
    )
    cv2.addWeighted(overlay, 0.7, result, 0.3, 0, result)

    for i, cluster_id in enumerate(unique_labels):
        color = CLUSTER_COLORS[int(cluster_id) % len(CLUSTER_COLORS)]
        count = int(np.sum(labels == cluster_id))
        y_pos = 35 + i * 25
        cv2.circle(
            result,
            (image.shape[1] - legend_width + 10, y_pos),
            8,
            color,
            -1,
        )
        cv2.putText(
            result,
            f"Cluster {cluster_id} ({count})",
            (image.shape[1] - legend_width + 25, y_pos + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
        )

    return result
