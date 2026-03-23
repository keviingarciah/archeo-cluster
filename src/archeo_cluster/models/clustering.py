"""Data models for clustering results."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field


class ClusterInfo(BaseModel):
    """Information about a single cluster.

    Attributes:
        cluster_id: Unique identifier for the cluster.
        size: Number of objects in the cluster.
        centroid_x: X coordinate of cluster centroid.
        centroid_y: Y coordinate of cluster centroid.
        mean_area: Average area of objects in cluster.
        mean_perimeter: Average perimeter of objects in cluster.
    """

    cluster_id: int = Field(ge=0, description="Cluster identifier")
    size: int = Field(ge=0, description="Number of objects in cluster")
    centroid_x: float = Field(description="X coordinate of cluster centroid")
    centroid_y: float = Field(description="Y coordinate of cluster centroid")
    mean_area: float = Field(ge=0, description="Mean object area in cluster")
    mean_perimeter: float = Field(ge=0, description="Mean object perimeter in cluster")


class ElbowResult(BaseModel):
    """Result of the elbow method analysis.

    Attributes:
        k_values: List of k values evaluated.
        inertias: Corresponding inertia values.
        optimal_k: The optimal number of clusters determined.
    """

    k_values: list[int] = Field(description="Evaluated k values")
    inertias: list[float] = Field(description="Inertia values for each k")
    optimal_k: int = Field(ge=1, description="Optimal number of clusters")


class SilhouetteResult(BaseModel):
    """Result of silhouette score analysis for K selection.

    Silhouette coefficient measures both cohesion (intra-cluster distance)
    and separation (inter-cluster distance). Values range from -1 (poor)
    to 1 (perfect). The optimal K is selected by maximizing silhouette score.

    Attributes:
        k_values: List of k values evaluated.
        silhouette_scores: Corresponding silhouette scores. None for k=1
            (silhouette is undefined for single cluster).
        optimal_k: The optimal number of clusters from maximum silhouette
            score. None if computation was not possible (e.g., insufficient
            samples).
    """

    k_values: list[int] = Field(description="Evaluated k values")
    silhouette_scores: list[float | None] = Field(
        description="Silhouette scores for each k. None for k=1."
    )
    optimal_k: int | None = Field(
        default=None, ge=2, description="Optimal k from maximum silhouette"
    )


@dataclass
class ClusteringResult:
    """Result of K-Means clustering on a single image.

    Attributes:
        image_name: Name of the source image.
        optimal_k: Optimal number of clusters found.
        labels: Cluster assignment for each object.
        clusters: Information about each cluster.
        elbow_result: Results from elbow method analysis.
        silhouette_result: Results from silhouette score analysis.
            Complementary validation metric to elbow method.
    """

    image_name: str
    optimal_k: int
    labels: list[int] = field(default_factory=list)
    clusters: list[ClusterInfo] = field(default_factory=list)
    elbow_result: ElbowResult | None = None
    silhouette_result: SilhouetteResult | None = None

    @property
    def cluster_count(self) -> int:
        """Return the number of clusters."""
        return len(self.clusters)


@dataclass
class BatchClusteringResult:
    """Results from clustering multiple images.

    Attributes:
        results: List of clustering results for each image.
    """

    results: list[ClusteringResult] = field(default_factory=list)

    @property
    def image_count(self) -> int:
        """Return the number of images processed."""
        return len(self.results)

    @property
    def total_clusters(self) -> int:
        """Return total number of clusters across all images."""
        return sum(r.cluster_count for r in self.results)

    def get_result(self, image_name: str) -> ClusteringResult | None:
        """Get clustering result for a specific image.

        Args:
            image_name: Name of the image to find.

        Returns:
            ClusteringResult if found, None otherwise.
        """
        for result in self.results:
            if result.image_name == image_name:
                return result
        return None
