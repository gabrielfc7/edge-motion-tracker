"""Tests for edge hardware latency and throughput benchmarking module."""

import pytest
from edge_motion.benchmark import EdgeLatencyBenchmark


def test_edge_latency_profiling_runs():
    """Verify latency profilers produce valid positive measurements."""
    # Run lightweight profile on 128x128
    lk_metrics = EdgeLatencyBenchmark.profile_sparse_lk(
        image_shape=(128, 128),
        n_points=50,
        n_warmup=2,
        n_runs=10,
    )
    assert lk_metrics.mean_latency_ms > 0.0
    assert lk_metrics.throughput_fps > 0.0
    assert lk_metrics.resolution == "128x128"

    fb_metrics = EdgeLatencyBenchmark.profile_dense_farneback(
        image_shape=(128, 128),
        n_warmup=2,
        n_runs=5,
    )
    assert fb_metrics.mean_latency_ms > 0.0
    assert fb_metrics.throughput_fps > 0.0


def test_benchmark_matrix_dataframe():
    """Verify full matrix execution produces clean pandas summary table."""
    df = EdgeLatencyBenchmark.run_benchmark_matrix(resolutions=[(128, 128)])
    assert len(df) == 2  # LK and Farneback
    assert "Mean Latency (ms)" in df.columns
    assert "Throughput (FPS)" in df.columns
