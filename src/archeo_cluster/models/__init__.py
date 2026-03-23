"""Data models for archeo-cluster.

This module exports all Pydantic models and dataclasses used throughout
the application.
"""

from __future__ import annotations

from archeo_cluster.models.clustering import (
    BatchClusteringResult,
    ClusterInfo,
    ClusteringResult,
    ElbowResult,
    SilhouetteResult,
)
from archeo_cluster.models.config import (
    AppConfig,
    ClusteringConfig,
    DetectionConfig,
    PathConfig,
)
from archeo_cluster.models.detection import (
    BatchDetectionResult,
    ContourFeatures,
    DetectedObject,
    DetectionResult,
)
from archeo_cluster.models.performance import (
    PerformanceSummary,
    StageMetrics,
)

__all__ = [
    # Config models
    "AppConfig",
    "ClusteringConfig",
    "DetectionConfig",
    "PathConfig",
    # Detection models
    "BatchDetectionResult",
    "ContourFeatures",
    "DetectedObject",
    "DetectionResult",
    # Clustering models
    "BatchClusteringResult",
    "ClusterInfo",
    "ClusteringResult",
    "ElbowResult",
    "SilhouetteResult",
    # Performance models
    "PerformanceSummary",
    "StageMetrics",
]
