"""Tests for strain tensor computation and harmonic FFT spectral analysis."""

import pytest
import numpy as np
from edge_motion.deformation import HarmonicAnalyzer, StrainCalculator


def test_infinitesimal_strain_uniaxial_extension():
    """Verify strain tensor on a pure uniaxial displacement field u(x, y) = 0.05 * x, v = 0."""
    h, w = 50, 50
    y_grid, x_grid = np.mgrid[:h, :w]
    u = 0.05 * x_grid.astype(np.float64)
    v = np.zeros_like(u)

    strain = StrainCalculator.compute_infinitesimal_strain(u, v, dx=1.0, dy=1.0)

    # Interior pixels should have eps_xx = 0.05, eps_yy = 0.0, eps_xy = 0.0
    interior = np.s_[5:-5, 5:-5]
    assert np.allclose(strain.eps_xx[interior], 0.05, atol=1e-4)
    assert np.allclose(strain.eps_yy[interior], 0.0, atol=1e-4)
    assert np.allclose(strain.eps_xy[interior], 0.0, atol=1e-4)
    assert np.allclose(strain.principal_1[interior], 0.05, atol=1e-4)


def test_radial_strain_from_points():
    """Verify radial strain computation on a circular ring of points that expands by 10%."""
    n_pts = 30
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    r0 = 20.0
    r1 = 22.0  # +10% strain

    pts_t0 = np.column_stack([50.0 + r0 * np.cos(angles), 50.0 + r0 * np.sin(angles)])
    pts_t1 = np.column_stack([50.0 + r1 * np.cos(angles), 50.0 + r1 * np.sin(angles)])

    trajectory = np.stack([pts_t0, pts_t1], axis=0)  # Shape (2, 30, 2)
    radii, strain = StrainCalculator.compute_radial_strain_from_points(trajectory, center=(50.0, 50.0))

    assert len(radii) == 2
    assert np.isclose(radii[0], 20.0)
    assert np.isclose(radii[1], 22.0)
    assert np.isclose(strain[0], 0.0)
    assert np.isclose(strain[1], 0.10)  # Exactly +10% strain


def test_harmonic_fft_frequency_estimation():
    """Verify that FFT analysis extracts the exact cyclic frequency of an oscillation."""
    fps = 30.0
    duration_sec = 4.0
    t = np.arange(int(fps * duration_sec)) / fps
    true_f = 1.8  # 1.8 Hz = 108 BPM
    signal = 5.0 * np.sin(2.0 * np.pi * true_f * t) + 2.0

    result = HarmonicAnalyzer.analyze_frequency(signal, fps=fps, min_freq_hz=0.5, max_freq_hz=5.0)

    # Identified frequency should be within 1 FFT bin (resolution = 1 / 4.0 = 0.25 Hz)
    assert np.isclose(result.dominant_frequency_hz, true_f, atol=0.25)
    assert np.isclose(result.frequency_bpm_or_rpm, true_f * 60.0, atol=15.0)
