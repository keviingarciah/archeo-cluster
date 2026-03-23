"""Performance metrics models for pipeline monitoring.

This module provides Pydantic models for capturing and aggregating
performance metrics during pipeline execution (timing, memory, CPU).

These metrics support the thesis requirement for validating system
performance on "low-capacity hardware" (pages 51-52).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class StageMetrics(BaseModel):
    """Performance metrics for a single pipeline stage.

    Captures timing, memory delta, and CPU usage for a measured
    stage (detection, clustering, or analysis).

    Attributes:
        stage_name: Human-readable name of the pipeline stage.
        duration_seconds: Wall-clock time in seconds with millisecond precision.
        memory_peak_mb: Peak memory delta in megabytes (process RSS).
        memory_before_mb: Memory before stage start (MB, for baseline).
        memory_after_mb: Memory after stage completion (MB).
        cpu_percent: Average CPU usage during stage execution (0-100 per core).
        timestamp: When the measurement was taken.
    """

    stage_name: str = Field(description="Stage identifier")
    duration_seconds: float = Field(description="Wall-clock duration in seconds")
    memory_peak_mb: float = Field(description="Peak memory delta in MB")
    memory_before_mb: float = Field(default=0.0, description="Memory before stage (MB)")
    memory_after_mb: float = Field(default=0.0, description="Memory after stage (MB)")
    cpu_percent: float = Field(default=0.0, description="CPU usage percentage")
    timestamp: datetime = Field(default_factory=datetime.now, description="Measurement timestamp")


class PerformanceSummary(BaseModel):
    """Aggregated performance metrics for entire pipeline run.

    Collects metrics from all pipeline stages and provides
    aggregate statistics for the complete pipeline execution.

    Attributes:
        detection: Metrics for object detection stage.
        clustering: Metrics for K-Means clustering stage.
        analysis: Metrics for spatial analysis stage.
        total_duration_seconds: Sum of all stage durations.
        peak_memory_mb: Maximum memory seen across all stages.
    """

    detection: StageMetrics | None = Field(default=None, description="Detection stage metrics")
    clustering: StageMetrics | None = Field(default=None, description="Clustering stage metrics")
    analysis: StageMetrics | None = Field(default=None, description="Analysis stage metrics")
    total_duration_seconds: float = Field(default=0.0, description="Total pipeline duration")
    peak_memory_mb: float = Field(default=0.0, description="Peak memory across all stages")

    def is_complete(self) -> bool:
        """Check if all stages have been measured.

        Returns:
            True if detection, clustering, and analysis have metrics.
        """
        return all(
            [
                self.detection is not None,
                self.clustering is not None,
                self.analysis is not None,
            ]
        )
