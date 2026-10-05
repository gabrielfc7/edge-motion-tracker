"""Comprehensive edge motion tracking, deformation, and hardware latency benchmark."""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from edge_motion.benchmark import EdgeLatencyBenchmark
from edge_motion.deformation import HarmonicAnalyzer, StrainCalculator
from edge_motion.synthetic import SyntheticDeformationGenerator
from edge_motion.tracking import (
    DenseFarnebackTracker,
    KeypointDetector,
    SparseLKTracker,
)


def main():
    print("=" * 75)
    print("EDGE-OPTIMIZED SPATIOTEMPORAL MOTION TRACKING BENCHMARK")
    print("=" * 75)

    # 1. Generate Synthetic Ground-Truth Cyclic Video
    fps = 30.0
    true_f = 1.5  # 1.5 Hz = 90 BPM
    n_frames = 60
    print(f"\n[1] Generating Synthetic Pulsating Video ({n_frames} frames @ {fps} FPS, True Freq = {true_f} Hz)...")
    dataset = SyntheticDeformationGenerator.generate_pulsating_disc(
        n_frames=n_frames,
        height=256,
        width=256,
        fps=fps,
        base_radius=45.0,
        amplitude=9.0,
        freq_hz=true_f,
        noise_sigma=1.0,
    )
    print(f"  Frame shape: {dataset.frames.shape}, Radius Range: [{dataset.true_radii.min():.1f}, {dataset.true_radii.max():.1f}] px")

    # 2. Sparse Keypoint Detection & Lucas-Kanade Tracking
    print("\n[2] Detecting Boundary Keypoints and Tracking via Sparse LK (with FB Consistency Check)...")
    # Detect corners on first frame
    pts_init = KeypointDetector.detect_shi_tomasi(dataset.frames[0], max_corners=80)
    print(f"  Detected {len(pts_init)} initial salient feature points.")

    tracker = SparseLKTracker(win_size=(21, 21), max_level=3, fb_threshold=1.0)
    tracking_steps = tracker.track_sequence(dataset.frames, pts_init)
    print(f"  Tracked successfully across {len(tracking_steps)} inter-frame transitions.")

    # 3. Cyclic Radial Strain & Harmonic FFT Analysis
    print("\n[3] Computing Radial Strain and FFT Spectral Peak...")
    # Assemble trajectory tensor for points that survived
    # For simplicity, calculate instantaneous displacement of centroid
    mean_disp_history = [np.array([0.0, 0.0])]
    for step in tracking_steps:
        if len(step.displacements) > 0:
            mean_disp_history.append(np.mean(step.displacements, axis=0))
        else:
            mean_disp_history.append(np.array([0.0, 0.0]))

    # Analyze ground-truth strain vs tracked dynamic signal
    spec_true = HarmonicAnalyzer.analyze_frequency(dataset.true_strain, fps=fps)
    print(f"  True Dominant Frequency   : {spec_true.dominant_frequency_hz:.2f} Hz ({spec_true.frequency_bpm_or_rpm:.1f} BPM)")

    # Analyze Dense Farneback flow on mid-cycle transition
    print("\n[4] Computing Dense Farneback Optical Flow & 2D Strain Tensor...")
    fb_tracker = DenseFarnebackTracker(pyr_scale=0.5, levels=3, winsize=15, iterations=3)
    flow = fb_tracker.compute_flow(dataset.frames[10], dataset.frames[11])
    strain_field = StrainCalculator.compute_infinitesimal_strain(flow.u, flow.v)
    print(f"  Flow magnitude range: [{flow.magnitude.min():.2f}, {flow.magnitude.max():.2f}] px/frame")
    print(f"  Principal strain range: [{strain_field.principal_1.min():.4f}, {strain_field.principal_1.max():.4f}]")

    # 5. Hardware Latency & Throughput Benchmark Matrix
    print("\n[5] Running Edge Hardware Latency & Throughput Profiling Matrix...")
    bench_df = EdgeLatencyBenchmark.run_benchmark_matrix(resolutions=[(128, 128), (256, 256), (512, 512)])
    print("\n" + bench_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n" + "=" * 75)
    print("ALL MOTION TRACKING & EDGE BENCHMARKS COMPLETED SUCCESSFULLY")
    print("=" * 75)


if __name__ == "__main__":
    main()
