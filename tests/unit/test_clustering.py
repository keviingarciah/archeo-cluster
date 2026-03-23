"""Tests for clustering module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from archeo_cluster.core.clustering.elbow import (
    compute_silhouette_scores,
    elbow_method,
    find_optimal_k,
    find_optimal_k_silhouette,
    silhouette_method,
)
from archeo_cluster.core.clustering.kmeans import KMeansAnalyzer
from archeo_cluster.models import ClusteringConfig, SilhouetteResult


class TestElbowMethod:
    """Tests for elbow method functions."""

    def test_find_optimal_k_with_clear_elbow(self) -> None:
        """Test finding optimal k with clear elbow pattern."""
        # Simulate clear elbow at k=3
        inertias = [1000, 500, 200, 180, 170, 165, 162, 160, 159, 158]
        k_range = list(range(1, 11))

        optimal_k = find_optimal_k(inertias, k_range)
        # Should find elbow around k=3
        assert 2 <= optimal_k <= 4

    def test_find_optimal_k_returns_default_on_failure(self) -> None:
        """Test that default k is returned when elbow detection fails."""
        # Flat inertias - no clear elbow
        inertias = [100.0, 99.0, 98.0, 97.0, 96.0]
        k_range = [1, 2, 3, 4, 5]

        optimal_k = find_optimal_k(inertias, k_range, default_k=3)
        assert optimal_k == 3

    def test_elbow_method_with_features(self) -> None:
        """Test elbow method with sample feature data."""
        # Create sample scaled features
        np.random.seed(42)
        features = np.random.randn(20, 4)

        result = elbow_method(features, max_k=5)

        assert len(result.k_values) == 5
        assert len(result.inertias) == 5
        assert 1 <= result.optimal_k <= 5

    def test_elbow_method_insufficient_samples(self) -> None:
        """Test elbow method with insufficient samples."""
        features = np.random.randn(1, 4)

        result = elbow_method(features, max_k=5)

        assert result.optimal_k == 1
        assert result.k_values == [1]


class TestKMeansAnalyzer:
    """Tests for KMeansAnalyzer class."""

    def test_analyzer_default_config(self) -> None:
        """Test analyzer with default configuration."""
        analyzer = KMeansAnalyzer()
        assert analyzer.config.max_k == 10
        assert analyzer.config.random_state == 42

    def test_analyzer_custom_config(self) -> None:
        """Test analyzer with custom configuration."""
        config = ClusteringConfig(max_k=5, random_state=123)
        analyzer = KMeansAnalyzer(config=config)
        assert analyzer.config.max_k == 5
        assert analyzer.config.random_state == 123

    def test_cluster_single_image(self, sample_features_df: pd.DataFrame) -> None:
        """Test clustering a single image's features."""
        analyzer = KMeansAnalyzer()
        image_df = sample_features_df[sample_features_df["image_filename"] == "test1"].copy()

        result = analyzer.cluster_single_image(image_df, "test1")

        assert result is not None
        assert result.image_name == "test1"
        assert len(result.labels) == 3
        assert result.optimal_k >= 1

    def test_cluster_insufficient_samples(self) -> None:
        """Test clustering with insufficient samples."""
        analyzer = KMeansAnalyzer()
        df = pd.DataFrame(
            {
                "image_filename": ["test"],
                "area": [100],
                "perimeter": [40],
                "centroid_x": [10],
                "centroid_y": [10],
                "circularity": [0.785],
                "aspect_ratio": [1.0],
                "solidity": [0.95],
                "extent": [1.0],
            }
        )

        result = analyzer.cluster_single_image(df, "test")

        assert result is None

    def test_process_features_csv(
        self,
        sample_csv_file: Path,
        temp_dir: Path,
    ) -> None:
        """Test processing a features CSV file."""
        analyzer = KMeansAnalyzer(config=ClusteringConfig(max_k=3))
        output_dir = temp_dir / "clusters"

        results = analyzer.process_features_csv(sample_csv_file, output_dir)

        assert results.image_count == 2  # test1 and test2
        assert (output_dir / "test1" / "test1_clustered.csv").exists()
        assert (output_dir / "test2" / "test2_clustered.csv").exists()


class TestClusteringConfig:
    """Tests for ClusteringConfig model."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = ClusteringConfig()
        assert config.max_k == 10
        assert config.random_state == 42
        assert config.min_samples_per_cluster == 2

    def test_config_validation(self) -> None:
        """Test configuration validation."""
        # max_k must be >= 2
        with pytest.raises(ValueError):
            ClusteringConfig(max_k=1)

    def test_compute_silhouette_config(self) -> None:
        """Test compute_silhouette config option."""
        config = ClusteringConfig()
        assert config.compute_silhouette is True

        config_disabled = ClusteringConfig(compute_silhouette=False)
        assert config_disabled.compute_silhouette is False


class TestSilhouetteResult:
    """Tests for SilhouetteResult model."""

    def test_valid_silhouette_result(self) -> None:
        """Test creating a valid SilhouetteResult."""
        result = SilhouetteResult(
            k_values=[2, 3, 4, 5],
            silhouette_scores=[0.45, 0.72, 0.65, 0.58],
            optimal_k=3,
        )

        assert result.k_values == [2, 3, 4, 5]
        assert result.silhouette_scores == [0.45, 0.72, 0.65, 0.58]
        assert result.optimal_k == 3

    def test_silhouette_result_with_k1_sentinel(self) -> None:
        """Test SilhouetteResult with None for k=1."""
        result = SilhouetteResult(
            k_values=[1, 2, 3],
            silhouette_scores=[None, 0.5, 0.6],
            optimal_k=3,
        )

        assert result.k_values == [1, 2, 3]
        assert result.silhouette_scores[0] is None
        assert result.silhouette_scores[1] == 0.5
        assert result.optimal_k == 3

    def test_silhouette_result_invalid_optimal_k(self) -> None:
        """Test SilhouetteResult validation for optimal_k."""
        # optimal_k must be >= 2 if not None
        with pytest.raises(ValueError):
            SilhouetteResult(
                k_values=[1],
                silhouette_scores=[None],
                optimal_k=1,
            )

    def test_silhouette_result_insufficient_data(self) -> None:
        """Test SilhouetteResult for insufficient data case."""
        result = SilhouetteResult(
            k_values=[1],
            silhouette_scores=[None],
            optimal_k=None,
        )

        assert result.optimal_k is None


class TestComputeSilhouetteScores:
    """Tests for compute_silhouette_scores function."""

    def test_compute_scores_valid_k_range(self) -> None:
        """Test computing scores for valid K range."""
        # Create well-separated clusters
        np.random.seed(42)
        cluster1 = np.random.randn(10, 2) + [0, 0]
        cluster2 = np.random.randn(10, 2) + [5, 5]
        cluster3 = np.random.randn(10, 2) + [10, 0]
        features = np.vstack([cluster1, cluster2, cluster3])

        scores = compute_silhouette_scores(features, range(2, 6), random_state=42)

        assert len(scores) == 4
        assert all(s is not None and -1.0 <= s <= 1.0 for s in scores)

    def test_compute_scores_k1_returns_none(self) -> None:
        """Test that k=1 returns None in scores list."""
        np.random.seed(42)
        features = np.random.randn(20, 4)

        scores = compute_silhouette_scores(features, range(1, 5), random_state=42)

        assert len(scores) == 4
        assert scores[0] is None  # k=1
        assert all(s is not None for s in scores[1:])  # k >= 2

    def test_compute_scores_insufficient_samples(self) -> None:
        """Test that insufficient samples raises ValueError."""
        features = np.random.randn(1, 4)

        with pytest.raises(ValueError, match="Need at least 2 samples"):
            compute_silhouette_scores(features, range(2, 5))

    def test_compute_scores_k_exceeds_samples(self) -> None:
        """Test handling when k exceeds number of samples."""
        np.random.seed(42)
        features = np.random.randn(5, 4)  # Only 5 samples

        scores = compute_silhouette_scores(features, range(2, 10), random_state=42)

        # k values > n_samples should return None
        assert (
            len(scores) == 8
        )  # k=2 to k=4 should work (k=5 fails because need >=2 samples per cluster)
        # When k=n_samples, sklearn requires at least 2 samples per cluster
        valid_scores = [s for s in scores if s is not None]
        # With 5 samples: k=2,3,4 work, k=5+ returns None (insufficient samples)
        assert len(valid_scores) >= 2  # At least k=2 and k=3 should work


class TestFindOptimalKSilhouette:
    """Tests for find_optimal_k_silhouette function."""

    def test_selects_max_score(self) -> None:
        """Test that K with maximum score is selected."""
        k_values = [2, 3, 4, 5]
        scores = [0.4, 0.7, 0.6, 0.5]  # Max at k=3

        optimal_k = find_optimal_k_silhouette(scores, k_values, default_k=3)

        assert optimal_k == 3

    def test_tie_breaking_prefers_smaller_k(self) -> None:
        """Test that smaller K is preferred on tie."""
        k_values = [2, 3, 4, 5]
        scores = [0.7, 0.5, 0.7, 0.4]  # Tie at k=2 and k=4

        optimal_k = find_optimal_k_silhouette(scores, k_values, default_k=3)

        assert optimal_k == 2  # Prefer smaller K

    def test_all_none_scores_returns_default(self) -> None:
        """Test that default K is returned when all scores are None."""
        k_values = [1, 2, 3]
        scores = [None, None, None]

        optimal_k = find_optimal_k_silhouette(scores, k_values, default_k=3)

        assert optimal_k == 3

    def test_with_sentinel_k1(self) -> None:
        """Test finding optimal K when k=1 is included."""
        k_values = [1, 2, 3, 4]
        scores = [None, 0.5, 0.8, 0.6]  # Max at k=3

        optimal_k = find_optimal_k_silhouette(scores, k_values, default_k=2)

        assert optimal_k == 3


class TestSilhouetteMethod:
    """Tests for silhouette_method function."""

    def test_silhouette_method_end_to_end(self) -> None:
        """Test silhouette method with real sklearn on synthetic data."""
        # Create well-separated clusters
        np.random.seed(42)
        cluster1 = np.random.randn(10, 2) + [0, 0]
        cluster2 = np.random.randn(10, 2) + [5, 5]
        cluster3 = np.random.randn(10, 2) + [10, 0]
        features = np.vstack([cluster1, cluster2, cluster3])

        result = silhouette_method(features, max_k=10, random_state=42)

        assert isinstance(result, SilhouetteResult)
        assert len(result.k_values) == 10
        assert len(result.silhouette_scores) == 10
        assert result.optimal_k is not None
        assert result.optimal_k >= 2

    def test_silhouette_method_includes_k1(self) -> None:
        """Test that k_values includes k=1 with None score."""
        np.random.seed(42)
        features = np.random.randn(20, 4)

        result = silhouette_method(features, max_k=5, random_state=42)

        assert result.k_values[0] == 1
        assert result.silhouette_scores[0] is None

    def test_silhouette_method_max_k_capped(self) -> None:
        """Test that max_k is capped to n_samples."""
        np.random.seed(42)
        features = np.random.randn(8, 4)  # Only 8 samples

        result = silhouette_method(features, max_k=20, random_state=42)

        # max_k should be capped to 8
        assert len(result.k_values) == 8

    def test_silhouette_method_insufficient_samples(self) -> None:
        """Test silhouette method with insufficient samples."""
        features = np.random.randn(1, 4)

        result = silhouette_method(features, max_k=5)

        assert result.k_values == [1]
        assert result.silhouette_scores == [None]
        assert result.optimal_k is None

    def test_silhouette_method_result_structure(self) -> None:
        """Test that result structure matches spec."""
        np.random.seed(42)
        features = np.random.randn(30, 4)

        result = silhouette_method(features, max_k=6)

        # Check all k_values are present
        assert result.k_values == [1, 2, 3, 4, 5, 6]
        # Check one None for k=1, rest are floats
        assert result.silhouette_scores[0] is None
        assert all(isinstance(s, float) for s in result.silhouette_scores[1:] if s is not None)


class TestSilhouetteIntegration:
    """Integration tests for silhouette in KMeansAnalyzer."""

    def test_clustering_result_includes_silhouette(self, sample_features_df: pd.DataFrame) -> None:
        """Test that ClusteringResult includes silhouette_result."""
        analyzer = KMeansAnalyzer()
        image_df = sample_features_df[sample_features_df["image_filename"] == "test1"].copy()

        result = analyzer.cluster_single_image(image_df, "test1")

        assert result is not None
        assert result.elbow_result is not None
        # Silhouette should be computed by default
        assert result.silhouette_result is not None
        assert isinstance(result.silhouette_result, SilhouetteResult)

    def test_clustering_with_silhouette_disabled(self, sample_features_df: pd.DataFrame) -> None:
        """Test that silhouette can be disabled via config."""
        config = ClusteringConfig(compute_silhouette=False)
        analyzer = KMeansAnalyzer(config=config)
        image_df = sample_features_df[sample_features_df["image_filename"] == "test1"].copy()

        result = analyzer.cluster_single_image(image_df, "test1")

        assert result is not None
        assert result.silhouette_result is None

    def test_process_features_csv_produces_silhouette_plot(
        self,
        sample_csv_file: Path,
        temp_dir: Path,
    ) -> None:
        """Test that silhouette plot is generated when sufficient samples exist."""
        analyzer = KMeansAnalyzer(config=ClusteringConfig(max_k=3))
        output_dir = temp_dir / "clusters"

        results = analyzer.process_features_csv(sample_csv_file, output_dir)

        assert results.image_count == 2
        # Check silhouette plot was generated for test1 (3 samples, sufficient for k=2)
        test1_result = results.get_result("test1")
        assert test1_result is not None
        # Note: test1 has 3 samples which allows k=2 silhouette computation
        # test2 has only 2 samples which is insufficient for silhouette (need k < n_samples)
        if test1_result.silhouette_result is not None:
            assert (output_dir / "test1" / "silhouette_analysis.png").exists()

    def test_backward_compatibility_elbow_result(self, sample_features_df: pd.DataFrame) -> None:
        """Test backward compatibility: existing code accessing elbow_result still works."""
        analyzer = KMeansAnalyzer()
        image_df = sample_features_df[sample_features_df["image_filename"] == "test1"].copy()

        result = analyzer.cluster_single_image(image_df, "test1")

        assert result is not None
        # Existing elbow_result access should still work
        assert result.elbow_result.optimal_k >= 1
        assert len(result.elbow_result.inertias) > 0
