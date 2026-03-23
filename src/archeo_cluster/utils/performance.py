"""Performance metrics collection utilities.

This module provides a thread-safe performance collector for measuring
timing, memory, and CPU usage during pipeline execution. Uses psutil
for cross-platform process metrics.

Example:
    from archeo_cluster.utils.performance import measure_stage, get_performance_summary

    with measure_stage("detection"):
        # ... detection code ...

    summary = get_performance_summary()
    print(f"Total duration: {summary.total_duration_seconds}s")
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import TYPE_CHECKING

from archeo_cluster.models.performance import PerformanceSummary, StageMetrics

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Flag to track if psutil is available
_PSUTIL_AVAILABLE = True

try:
    import psutil
except ImportError:
    _PSUTIL_AVAILABLE = False
    logger.warning(
        "psutil not available. Performance metrics will be limited. "
        "Install psutil for full memory and CPU tracking."
    )


@dataclass
class PerformanceCollector:
    """Thread-safe collector for pipeline performance metrics.

    Collects timing, memory, and CPU metrics for each pipeline stage.
    Uses context manager pattern for automatic measurement.

    Example:
        collector = PerformanceCollector()    with collector.measure_stage("detection"):
            # ... detection code ...
        metrics = collector.get_stage("detection")
    """

    _stages: dict[str, StageMetrics] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    @contextmanager
    def measure_stage(self, name: str) -> Generator[None, None, None]:
        """Context manager to measure a pipeline stage.

        Captures timing, memory, and CPU metrics before and after
        stage execution. Handles exceptions gracefully - metrics are
        still recorded if an exception occurs.

        Args:
            name: Stage identifier (e.g., "detection", "clustering", "analysis").

        Yields:
            Nothing; context manager for measurement only.

        Note:
            If psutil is not available, memory and CPU metrics default to 0.0.
            Timing measurement always succeeds using stdlib time.perf_counter().
        """
        # Baseline measurements
        mem_before = 0.0

        if _PSUTIL_AVAILABLE:
            try:
                process = psutil.Process()
                mem_before = process.memory_info().rss / (1024 * 1024)  # MB
            except (psutil.Error, OSError) as e:
                logger.debug("Failed to get baseline metrics: %s", e)

        start_time = time.perf_counter()

        try:
            yield
        finally:
            # Final measurements
            end_time = time.perf_counter()
            duration = end_time - start_time

            mem_after = mem_before  # Default to no change
            mem_peak = 0.0
            cpu_after = 0.0

            if _PSUTIL_AVAILABLE:
                try:
                    process = psutil.Process()
                    mem_after = process.memory_info().rss / (1024 * 1024)  # MB
                    mem_peak = mem_after - mem_before
                    cpu_after = process.cpu_percent()
                except (psutil.Error, OSError) as e:
                    logger.debug("Failed to get final metrics: %s", e)

            # Create metrics
            stage_metrics = StageMetrics(
                stage_name=name,
                duration_seconds=duration,
                memory_peak_mb=mem_peak,
                memory_before_mb=mem_before,
                memory_after_mb=mem_after,
                cpu_percent=cpu_after,
                timestamp=datetime.now(),
            )

            with self._lock:
                self._stages[name] = stage_metrics

    def get_stage(self, name: str) -> StageMetrics | None:
        """Get metrics for a specific stage.

        Args:
            name: Stage identifier.

        Returns:
            StageMetrics if measured, None otherwise.
        """
        with self._lock:
            return self._stages.get(name)

    def get_summary(self) -> PerformanceSummary:
        """Get aggregated performance summary.

        Returns:
            PerformanceSummary with all stage metrics and aggregates.
        """
        with self._lock:
            total = sum(s.duration_seconds for s in self._stages.values())
            # Peak memory is the maximum memory_after across all stages
            peak = max(
                (s.memory_after_mb for s in self._stages.values()),
                default=0.0,
            )

            return PerformanceSummary(
                detection=self._stages.get("detection"),
                clustering=self._stages.get("clustering"),
                analysis=self._stages.get("analysis"),
                total_duration_seconds=total,
                peak_memory_mb=peak,
            )

    def reset(self) -> None:
        """Clear all collected metrics."""
        with self._lock:
            self._stages.clear()


# Module-level singleton for CLI usage
_collector: PerformanceCollector | None = None


def get_collector() -> PerformanceCollector:
    """Get or create the global performance collector.

    Returns:
        Singleton PerformanceCollector instance.
    """
    global _collector
    if _collector is None:
        _collector = PerformanceCollector()
    return _collector


@contextmanager
def measure_stage(name: str) -> Generator[None, None, None]:
    """Convenience context manager using global collector.

    Args:
        name: Stage identifier.

    Yields:
        Nothing; for measurement only.

    Example:
        with measure_stage("detection"):
            detector.process_directory(input_dir)
    """
    collector = get_collector()
    with collector.measure_stage(name):
        yield


def get_performance_summary() -> PerformanceSummary:
    """Get summary from global collector.

    Returns:
        PerformanceSummary with all collected metrics.
    """
    return get_collector().get_summary()


def reset_collector() -> None:
    """Reset the global collector.

    Useful for testing or when starting a new pipeline run.
    """
    global _collector
    _collector = None
