"""Tests for synthetic video generator."""

import pytest
import numpy as np
from edge_motion.synthetic import SyntheticDeformationGenerator


def test_synthetic_pulsating_disc():
    """Verify ground-truth radius oscillation and frame generation."""
    ds = SyntheticDeformationGenerator.generate_pulsating_disc(
        n_frames=30,
        height=128,
        width=128,
        fps=30.0,
        base_radius=30.0,
        amplitude=6.0,
        freq_hz=1.0,
    )

    assert ds.frames.shape == (30, 128, 128)
    assert len(ds.true_radii) == 30
    assert len(ds.true_strain) == 30
    assert np.isclose(ds.true_radii.min(), 24.0, atol=0.1)
    assert np.isclose(ds.true_radii.max(), 36.0, atol=0.1)
    assert np.isclose(ds.true_strain[0], 0.0, atol=0.01)


def test_synthetic_translating_target():
    """Verify translating target trajectory ground truths."""
    ds = SyntheticDeformationGenerator.generate_translating_target(
        n_frames=30,
        height=128,
        width=128,
        fps=30.0,
        amp_x=10.0,
        amp_y=5.0,
        freq_hz=1.0,
    )

    assert ds.frames.shape == (30, 128, 128)
    assert ds.true_positions.shape == (30, 2)
    assert ds.true_displacements.shape == (30, 2)
    assert np.allclose(ds.true_displacements[0], [0.0, 0.0])
