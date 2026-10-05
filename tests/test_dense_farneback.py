"""Tests for Gunnar Farneback dense optical flow estimation."""

import pytest
import numpy as np
import cv2
from edge_motion.tracking import DenseFarnebackTracker


def test_dense_farneback_uniform_translation():
    """Verify dense optical flow estimates directional velocity field."""
    # Create textured frames shifted by (dx=+2, dy=+0)
    rng = np.random.default_rng(42)
    base_tex = rng.integers(50, 200, size=(128, 128), dtype=np.uint8)

    # Frame 1 has a bright centered blob
    frame1 = base_tex.copy()
    cv2.circle(frame1, (64, 64), 20, 255, -1)

    # Frame 2 has blob shifted right by 2 pixels
    frame2 = base_tex.copy()
    cv2.circle(frame2, (66, 64), 20, 255, -1)

    tracker = DenseFarnebackTracker(pyr_scale=0.5, levels=2, winsize=13, iterations=3)
    flow = tracker.compute_flow(frame1, frame2)

    assert flow.u.shape == (128, 128)
    assert flow.v.shape == (128, 128)
    assert flow.magnitude.shape == (128, 128)

    # In the region of the moving circle (center 64, 64, radius 15), u should be positive
    mask_circle = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(mask_circle, (65, 64), 15, 1, -1)

    mean_u, mean_v = tracker.compute_roi_mean_velocity(flow, mask=mask_circle)
    assert mean_u > 0.5  # Positive horizontal flow detected
    assert abs(mean_v) < abs(mean_u)  # Horizontal flow dominates vertical
