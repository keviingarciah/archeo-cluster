"""Elbow method for optimal K selection."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from kneed import KneeLocator
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

from archeo_cluster.models import ElbowResult, SilhouetteResult

logger = logging.getLogger(__name__)


def compute_inertias(
    features: NDArray[np.float64],
    k_range: range,
    random_state: int = 42,
) -> list[float]:
    """Compute inertia values for a range of K values.

    Args:
        features: Scaled feature array of shape (n_samples, n_features).
        k_range: Range of K values to evaluate.
        random_state: Random seed for reproducibility.

    Returns:
        List of inertia values for each K.
    """
    inertias: list[float] = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        kmeans.fit(features)
        inertias.append(float(kmeans.inertia_))
    return inertias


def find_optimal_k(
    inertias: list[float],
    k_range: list[int],
    default_k: int = 3,
) -> int:
    """Find optimal K using the elbow method with kneed library.

    Args:
        inertias: List of inertia values.
        k_range: Corresponding K values.
        default_k: Default K to use if elbow detection fails.

    Returns:
        Optimal number of clusters.
    """
    try:
        knee = KneeLocator(
            k_range,
            inertias,
            curve="convex",
            direction="decreasing",
            interp_method="polynomial",
        )
        if knee.knee is None:
            logger.warning("Could not find elbow point, using default k=%d", default_k)
            return min(default_k, max(k_range))
        return int(knee.knee)
    except Exception as e:
        logger.warning("Error finding optimal k: %s. Using default k=%d", e, default_k)
        return min(default_k, max(k_range))


def elbow_method(
    features: NDArray[np.float64],
    max_k: int = 10,
    random_state: int = 42,
) -> ElbowResult:
    """Run the elbow method to find optimal number of clusters.

    Args:
        features: Scaled feature array.
        max_k: Maximum K to evaluate.
        random_state: Random seed for reproducibility.

    Returns:
        ElbowResult with K values, inertias, and optimal K.
    """
    n_samples = features.shape[0]

    if n_samples < 2:
        logger.warning("Not enough samples for clustering: %d", n_samples)
        return ElbowResult(k_values=[1], inertias=[0.0], optimal_k=1)

    # Limit max_k to number of samples
    max_k = min(max_k, n_samples)
    k_range = range(1, max_k + 1)

    inertias = compute_inertias(features, k_range, random_state)
    optimal_k = find_optimal_k(inertias, list(k_range))

    return ElbowResult(
        k_values=list(k_range),
        inertias=inertias,
        optimal_k=optimal_k,
    )


def compute_silhouette_scores(
    features: NDArray[np.float64],
    k_range: range,
    random_state: int = 42,
) -> list[float | None]:
    """Compute silhouette scores for a range of K values.

    Silhouette coefficient measures how similar an object is to its own
    cluster compared to other clusters. Values range from -1 (poor) to 1 (perfect).

    Args:
        features: Scaled feature array of shape (n_samples, n_features).
        k_range: Range of K values to evaluate (must include k >= 2).
        random_state: Random seed for K-Means reproducibility.

    Returns:
        List of silhouette scores for each K. None for k=1 entries
        (silhouette is undefined for single cluster).

    Raises:
        ValueError: If fewer than 2 samples provided.
    """
    n_samples = features.shape[0]

    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples for silhouette, got {n_samples}")

    scores: list[float | None] = []

    for k in k_range:
        if k < 2:
            # Silhouette score is undefined for k=1 (single cluster)
            scores.append(None)
            continue

        # Limit k to number of samples
        if k > n_samples:
            logger.warning("k=%d exceeds n_samples=%d, skipping", k, n_samples)
            scores.append(None)
            continue

        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(features)

        try:
            score = float(silhouette_score(features, labels))
            scores.append(score)
        except ValueError as e:
            # Handle edge case where all points are in one cluster
            logger.warning("Could not compute silhouette for k=%d: %s", k, e)
            scores.append(None)

    return scores


def find_optimal_k_silhouette(
    silhouette_scores: list[float | None],
    k_values: list[int],
    default_k: int = 3,
) -> int:
    """Find optimal K from silhouette scores.

    The optimal K is the one with the maximum silhouette score,
    indicating the best clustering quality.

    Args:
        silhouette_scores: List of scores (None for invalid entries like k=1).
        k_values: Corresponding K values.
        default_k: Default K to use if no valid scores found.

    Returns:
        K value with maximum silhouette score among valid entries.
        Returns default_k if all scores are None.
    """
    # Filter valid scores (non-None)
    valid_pairs = [
        (k, score)
        for k, score in zip(k_values, silhouette_scores, strict=True)
        if score is not None
    ]

    if not valid_pairs:
        logger.warning("No valid silhouette scores, using default k=%d", default_k)
        return default_k

    # Find K with maximum score (prefer smaller K on ties)
    max_score = max(score for _, score in valid_pairs)
    optimal_k = min(k for k, score in valid_pairs if score == max_score)

    return optimal_k


def silhouette_method(
    features: NDArray[np.float64],
    max_k: int = 10,
    random_state: int = 42,
) -> SilhouetteResult:
    """Run silhouette analysis to find optimal number of clusters.

    Computes silhouette scores for a range of K values and identifies
    the optimal K as the one with the highest silhouette coefficient.

    Args:
        features: Scaled feature array.
        max_k: Maximum K to evaluate.
        random_state: Random seed for reproducibility.

    Returns:
        SilhouetteResult with K values, scores, and optimal K.
        Returns result with empty lists and optimal_k=None if n_samples < 2.
    """
    n_samples = features.shape[0]

    if n_samples < 2:
        logger.warning("Not enough samples for silhouette: %d", n_samples)
        return SilhouetteResult(
            k_values=[1],
            silhouette_scores=[None],
            optimal_k=None,
        )

    # Limit max_k to number of samples
    max_k = min(max_k, n_samples)
    # Silhouette requires k >= 2, but we include k=1 for consistency
    k_range = range(1, max_k + 1)

    scores = compute_silhouette_scores(features, k_range, random_state)
    optimal_k = find_optimal_k_silhouette(scores, list(k_range))

    return SilhouetteResult(
        k_values=list(k_range),
        silhouette_scores=scores,
        optimal_k=optimal_k,
    )
