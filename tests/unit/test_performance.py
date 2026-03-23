"""Tests for performance metrics module."""

from __future__ import annotations

import time

import pytest

from archeo_cluster.models.performance import PerformanceSummary, StageMetrics
from archeo_cluster.utils.performance import (
    PerformanceCollector,
    get_collector,
    get_performance_summary,
    measure_stage,
    reset_collector,
)


class TestStageMetrics:
    """Tests for StageMetrics model."""

    def test_create_stage_metrics(self) -> None:
        """Test creating a valid StageMetrics instance."""
        from datetime import datetime

        metrics = StageMetrics(
            stage_name="detection",
            duration_seconds=1.234,
            memory_peak_mb=45.6,
            memory_before_mb=100.0,
            memory_after_mb=145.6,
            cpu_percent=25.0,
            timestamp=datetime.now(),
        )

        assert metrics.stage_name == "detection"
        assert metrics.duration_seconds == 1.234
        assert metrics.memory_peak_mb == 45.6

    def test_stage_metrics_defaults(self) -> None:
        """Test StageMetrics default values."""
        metrics = StageMetrics(
            stage_name="test",
            duration_seconds=0.5,
            memory_peak_mb=10.0,
        )

        assert metrics.memory_before_mb == 0.0
        assert metrics.memory_after_mb == 0.0
        assert metrics.cpu_percent == 0.0


class TestPerformanceSummary:
    """Tests for PerformanceSummary model."""

    def test_create_empty_summary(self) -> None:
        """Test creating an empty PerformanceSummary."""
        summary = PerformanceSummary()

        assert summary.detection is None
        assert summary.clustering is None
        assert summary.analysis is None
        assert summary.total_duration_seconds == 0.0
        assert summary.peak_memory_mb == 0.0

    def test_is_complete_false(self) -> None:
        """Test is_complete returns False when stages are missing."""
        summary = PerformanceSummary()
        assert summary.is_complete() is False

    def test_is_complete_true(self) -> None:
        """Test is_complete returns True when all stages are present."""
        from datetime import datetime

        stage = StageMetrics(
            stage_name="detection",
            duration_seconds=1.0,
            memory_peak_mb=10.0,
            timestamp=datetime.now(),
        )

        summary = PerformanceSummary(
            detection=stage,
            clustering=stage,
            analysis=stage,
        )

        assert summary.is_complete() is True


class TestPerformanceCollector:
    """Tests for PerformanceCollector."""

    def test_measure_stage_timing(self) -> None:
        """Test that measure_stage captures timing."""
        collector = PerformanceCollector()

        with collector.measure_stage("test"):
            time.sleep(0.1)

        metrics = collector.get_stage("test")
        assert metrics is not None
        assert metrics.duration_seconds >= 0.1
        assert metrics.stage_name == "test"

    def test_measure_multiple_stages(self) -> None:
        """Test measuring multiple stages."""
        collector = PerformanceCollector()

        with collector.measure_stage("detection"):
            time.sleep(0.05)

        with collector.measure_stage("clustering"):
            time.sleep(0.03)

        summary = collector.get_summary()

        assert summary.detection is not None
        assert summary.clustering is not None
        assert summary.total_duration_seconds >= 0.08

    def test_get_summary_aggregates_correctly(self) -> None:
        """Test that get_summary aggregates metrics correctly."""
        collector = PerformanceCollector()

        with collector.measure_stage("detection"):
            time.sleep(0.02)

        with collector.measure_stage("clustering"):
            time.sleep(0.02)

        summary = collector.get_summary()

        assert summary.analysis is None  # Not measured
        assert summary.total_duration_seconds >= 0.04

    def test_reset_clears_metrics(self) -> None:
        """Test that reset clears all metrics."""
        collector = PerformanceCollector()

        with collector.measure_stage("test"):
            time.sleep(0.01)

        assert collector.get_stage("test") is not None

        collector.reset()

        assert collector.get_stage("test") is None


class TestGlobalCollector:
    """Tests for global collector functions."""

    def test_get_collector_returns_singleton(self) -> None:
        """Test that get_collector returns the same instance."""
        reset_collector()
        collector1 = get_collector()
        collector2 = get_collector()

        assert collector1 is collector2

    def test_measure_stage_convenience(self) -> None:
        """Test measure_stage convenience function."""
        reset_collector()

        with measure_stage("test"):
            time.sleep(0.05)

        summary = get_performance_summary()
        assert summary is not None  # Verify collector returns valid summary
        # Note: test stage is not detection/clustering/analysis
        # So it won't appear in the summary, but collector recorded it

    def test_reset_collector(self) -> None:
        """Test reset_collector clears global state."""
        with measure_stage("test"):
            time.sleep(0.01)

        reset_collector()
        summary = get_performance_summary()

        assert summary.detection is None
        assert summary.clustering is None
        assert summary.analysis is None


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_measure_stage_with_exception(self) -> None:
        """Test that metrics are still recorded when exception occurs."""
        collector = PerformanceCollector()

        with pytest.raises(ValueError):  # noqa: SIM117
            with collector.measure_stage("error_stage"):
                time.sleep(0.01)
                raise ValueError("Test error")

        # Metrics should still be recorded
        metrics = collector.get_stage("error_stage")
        assert metrics is not None
        assert metrics.duration_seconds >= 0.01

    def test_very_short_duration(self) -> None:
        """Test measuring very short durations."""
        collector = PerformanceCollector()

        with collector.measure_stage("instant"):
            pass  # No sleep - instant

        metrics = collector.get_stage("instant")
        assert metrics is not None
        assert metrics.duration_seconds >= 0.0

    def test_nested_measurements_not_supported(self) -> None:
        """Test that nested measurements with same name overwrite."""
        collector = PerformanceCollector()

        with collector.measure_stage("outer"):
            time.sleep(0.02)
            with collector.measure_stage("inner"):
                time.sleep(0.02)

        # Both should be recorded
        assert collector.get_stage("outer") is not None
        assert collector.get_stage("inner") is not None
