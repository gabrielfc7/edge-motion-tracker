"""Edge hardware profiling matrix comparing optical flow latency, FPS throughput, and memory."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import pandas as pd

from edge_motion.tracking.dense_farneback import DenseFarnebackTracker
from edge_motion.tracking.keypoint_detector import KeypointDetector
from edge_motion.tracking.sparse_lk import SparseLKTracker


@dataclass
class LatencyMetrics:
    """Performance telemetry for a motion tracking algorithm on a given resolution."""

    algorithm: str
    resolution: str
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    throughput_fps: float


class EdgeLatencyBenchmark:
    """Profiles latency and throughput across video resolutions and tracking algorithms."""

    @staticmethod
    def profile_sparse_lk(
        image_shape: tuple[int, int] = (256, 256),
        n_points: int = 100,
        n_warmup: int = 5,
        n_runs: int = 40,
    ) -> LatencyMetrics:
        """Measure frame-to-frame tracking latency for Sparse Pyramidal Lucas-Kanade."""
        h, w = image_shape
        rng = np.random.default_rng(42)
        frame1 = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        frame2 = rng.integers(0, 256, size=(h, w), dtype=np.uint8)

        pts = KeypointDetector.generate_uniform_grid((h, w), grid_step=max(8, int(np.sqrt(h * w / n_points))))
        tracker = SparseLKTracker(win_size=(21, 21), max_level=3)

        # Warmup
        for _ in range(n_warmup):
            tracker.track_frame_pair(frame1, frame2, pts)

        latencies_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            tracker.track_frame_pair(frame1, frame2, pts)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        latencies = np.array(latencies_ms)
        mean_lat = float(np.mean(latencies))
        fps = 1000.0 / mean_lat if mean_lat > 0 else 0.0

        return LatencyMetrics(
            algorithm="Sparse Lucas-Kanade (PyrLK)",
            resolution=f"{w}x{h}",
            mean_latency_ms=mean_lat,
            median_latency_ms=float(np.median(latencies)),
            p95_latency_ms=float(np.percentile(latencies, 95.0)),
            throughput_fps=fps,
        )

    @staticmethod
    def profile_dense_farneback(
        image_shape: tuple[int, int] = (256, 256),
        n_warmup: int = 3,
        n_runs: int = 25,
    ) -> LatencyMetrics:
        """Measure frame-to-frame flow calculation latency for Dense Gunnar Farneback."""
        h, w = image_shape
        rng = np.random.default_rng(42)
        frame1 = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        frame2 = rng.integers(0, 256, size=(h, w), dtype=np.uint8)

        tracker = DenseFarnebackTracker(pyr_scale=0.5, levels=3, winsize=15, iterations=3)

        # Warmup
        for _ in range(n_warmup):
            tracker.compute_flow(frame1, frame2)

        latencies_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            tracker.compute_flow(frame1, frame2)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        latencies = np.array(latencies_ms)
        mean_lat = float(np.mean(latencies))
        fps = 1000.0 / mean_lat if mean_lat > 0 else 0.0

        return LatencyMetrics(
            algorithm="Dense Farneback",
            resolution=f"{w}x{h}",
            mean_latency_ms=mean_lat,
            median_latency_ms=float(np.median(latencies)),
            p95_latency_ms=float(np.percentile(latencies, 95.0)),
            throughput_fps=fps,
        )

    @classmethod
    def run_benchmark_matrix(
        cls,
        resolutions: list[tuple[int, int]] | None = None,
    ) -> pd.DataFrame:
        """Run standard benchmarking matrix across resolution profiles."""
        if resolutions is None:
            resolutions = [(128, 128), (256, 256), (512, 512)]

        records = []
        for shape in resolutions:
            lk_res = cls.profile_sparse_lk(image_shape=shape)
            records.append({
                "Algorithm": lk_res.algorithm,
                "Resolution": lk_res.resolution,
                "Mean Latency (ms)": lk_res.mean_latency_ms,
                "Median Latency (ms)": lk_res.median_latency_ms,
                "95th % Latency (ms)": lk_res.p95_latency_ms,
                "Throughput (FPS)": lk_res.throughput_fps,
            })

            fb_res = cls.profile_dense_farneback(image_shape=shape)
            records.append({
                "Algorithm": fb_res.algorithm,
                "Resolution": fb_res.resolution,
                "Mean Latency (ms)": fb_res.mean_latency_ms,
                "Median Latency (ms)": fb_res.median_latency_ms,
                "95th % Latency (ms)": fb_res.p95_latency_ms,
                "Throughput (FPS)": fb_res.throughput_fps,
            })

        return pd.DataFrame(records)
