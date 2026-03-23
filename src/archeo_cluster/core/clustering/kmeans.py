"""K-Means clustering analyzer."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from archeo_cluster.core.clustering.elbow import elbow_method, silhouette_method
from archeo_cluster.core.clustering.visualization import (
    draw_cluster_groups,
    draw_clustered_centroids,
    plot_cluster_distribution,
    plot_elbow,
    plot_morphological_scatter,
    plot_silhouette,
)
from archeo_cluster.models import (
    BatchClusteringResult,
    ClusterInfo,
    ClusteringConfig,
    ClusteringResult,
)
from archeo_cluster.utils import load_image, save_image

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class KMeansAnalyzer:
    """K-Means clustering analyzer for archaeological feature data.

    This class provides methods for clustering detected objects based on
    their features, using the elbow method to determine optimal K.

    Attributes:
        config: Clustering configuration parameters.
        feature_columns: List of feature column names to use for clustering.
    """

    config: ClusteringConfig = field(default_factory=ClusteringConfig)
    feature_columns: list[str] = field(
        default_factory=lambda: [
            "area",
            "perimeter",
            "circularity",
            "aspect_ratio",
            "solidity",
            "extent",
        ]
    )

    def _scale_features(
        self,
        features: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], StandardScaler]:
        """Scale features using StandardScaler.

        Args:
            features: Raw feature array.

        Returns:
            Tuple of (scaled_features, fitted_scaler).
        """
        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)
        return scaled, scaler

    def _extract_features_from_df(
        self,
        df: pd.DataFrame,
    ) -> NDArray[np.float64]:
        """Extract feature matrix from DataFrame.

        Args:
            df: DataFrame with feature columns.

        Returns:
            Feature matrix as numpy array.
        """
        return df[self.feature_columns].values.astype(np.float64)

    def cluster_single_image(
        self,
        df: pd.DataFrame,
        image_name: str,
    ) -> ClusteringResult | None:
        """Perform clustering on a single image's features.

        Args:
            df: DataFrame containing features for one image.
            image_name: Name of the image being processed.

        Returns:
            ClusteringResult or None if clustering failed.
        """
        n_samples = len(df)

        if n_samples < self.config.min_samples_per_cluster:
            logger.warning(
                "Image %s has only %d samples, skipping clustering",
                image_name,
                n_samples,
            )
            return None

        # Extract and scale features
        features = self._extract_features_from_df(df)
        scaled_features, _ = self._scale_features(features)

        # Run elbow method
        elbow_result = elbow_method(
            scaled_features,
            max_k=self.config.max_k,
            random_state=self.config.random_state,
        )

        logger.info("Image %s: optimal k = %d", image_name, elbow_result.optimal_k)

        # Run silhouette method as complementary validation (if enabled)
        silhouette_result = None
        if self.config.compute_silhouette:
            try:
                silhouette_result = silhouette_method(
                    scaled_features,
                    max_k=self.config.max_k,
                    random_state=self.config.random_state,
                )
                if silhouette_result.optimal_k is not None:
                    logger.info(
                        "Image %s: silhouette optimal k = %d",
                        image_name,
                        silhouette_result.optimal_k,
                    )
            except ValueError as e:
                logger.warning("Could not compute silhouette for %s: %s", image_name, e)

        # Perform K-Means clustering
        kmeans = KMeans(
            n_clusters=elbow_result.optimal_k,
            random_state=self.config.random_state,
            n_init=10,
        )
        labels = kmeans.fit_predict(scaled_features)

        # Build cluster info
        clusters: list[ClusterInfo] = []
        for cluster_id in range(elbow_result.optimal_k):
            mask = labels == cluster_id
            cluster_df = df.iloc[mask]

            if len(cluster_df) > 0:
                cluster_info = ClusterInfo(
                    cluster_id=cluster_id,
                    size=len(cluster_df),
                    centroid_x=float(cluster_df["centroid_x"].mean()),
                    centroid_y=float(cluster_df["centroid_y"].mean()),
                    mean_area=float(cluster_df["area"].mean()),
                    mean_perimeter=float(cluster_df["perimeter"].mean()),
                )
                clusters.append(cluster_info)

        return ClusteringResult(
            image_name=image_name,
            optimal_k=elbow_result.optimal_k,
            labels=labels.tolist(),
            clusters=clusters,
            elbow_result=elbow_result,
            silhouette_result=silhouette_result,
        )

    def process_features_csv(
        self,
        csv_path: Path | str,
        output_dir: Path | str,
        images_dir: Path | str | None = None,
    ) -> BatchClusteringResult:
        """Process a features CSV file and perform clustering per image.

        Args:
            csv_path: Path to the features CSV file.
            output_dir: Directory for output files.
            images_dir: Optional directory containing processed images for visualization.

        Returns:
            BatchClusteringResult with results for all images.
        """
        csv_path = Path(csv_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load features
        df = pd.read_csv(csv_path, dtype={"image_filename": str})
        logger.info("Loaded %d features from %s", len(df), csv_path)

        # Verify required columns
        required = ["image_filename", *self.feature_columns]
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in CSV: {missing}")

        batch_result = BatchClusteringResult()
        unique_images = df["image_filename"].unique()

        for image_name in unique_images:
            image_name = str(image_name)
            image_df = df[df["image_filename"] == image_name].copy()

            logger.info("Processing image: %s (%d features)", image_name, len(image_df))

            result = self.cluster_single_image(image_df, image_name)

            if result is None:
                continue

            batch_result.results.append(result)

            image_plot_dir = output_dir / image_name
            image_plot_dir.mkdir(parents=True, exist_ok=True)

            image_df["cluster"] = result.labels
            output_csv = image_plot_dir / f"{image_name}_clustered.csv"
            image_df.to_csv(output_csv, index=False)
            logger.debug("Saved clustered data to %s", output_csv)

            if result.elbow_result:
                plot_elbow(
                    result.elbow_result,
                    image_plot_dir / "elbow_method.png",
                    title=f"Elbow Method - {image_name}",
                )

            if result.silhouette_result:
                plot_silhouette(
                    result.silhouette_result,
                    image_plot_dir / "silhouette_analysis.png",
                    title=f"Silhouette Analysis - {image_name}",
                )

            plot_cluster_distribution(
                image_df["centroid_x"].tolist(),
                image_df["centroid_y"].tolist(),
                result.labels,
                image_plot_dir / "cluster_distribution.png",
                title=f"Cluster Distribution - {image_name}",
            )

            plot_morphological_scatter(
                image_df,
                image_plot_dir / "morphological_scatter.png",
                title=f"Morphological Clustering - {image_name}",
            )

            # Draw cluster boundaries on image if available
            if images_dir:
                self._visualize_clusters_on_image(
                    image_name,
                    image_df,
                    result.labels,
                    Path(images_dir),
                    output_dir,
                )

        logger.info(
            "Processed %d images with %d total clusters",
            batch_result.image_count,
            batch_result.total_clusters,
        )

        return batch_result

    def _visualize_clusters_on_image(
        self,
        image_name: str,
        df: pd.DataFrame,
        labels: list[int],
        images_dir: Path,
        output_dir: Path,
    ) -> None:
        """Visualize clusters on the processed image.

        Args:
            image_name: Name of the image.
            df: DataFrame with centroid coordinates.
            labels: Cluster labels.
            images_dir: Directory containing processed images.
            output_dir: Output directory for visualizations.
        """
        # Look for the filtered contours image
        image_path = images_dir / image_name / "06_filtered_contours_final.png"

        if not image_path.exists():
            logger.debug("Image not found: %s", image_path)
            return

        try:
            image = load_image(image_path)
            centroids = df[["centroid_x", "centroid_y"]].values.astype(np.float64)
            labels_array = np.array(labels, dtype=np.int32)

            result_image = draw_clustered_centroids(image, centroids, labels_array)

            output_path = output_dir / image_name / "clusters_visualization.png"
            save_image(result_image, output_path)
            logger.debug("Saved cluster visualization to %s", output_path)

            groups_image = draw_cluster_groups(image, centroids, labels_array)
            groups_path = output_dir / image_name / "cluster_groups.png"
            save_image(groups_image, groups_path)
            logger.debug("Saved cluster groups to %s", groups_path)

        except Exception as e:
            logger.warning("Failed to visualize clusters for %s: %s", image_name, e)
