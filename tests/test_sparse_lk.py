"""Tests for Sparse Lucas-Kanade tracker and feature point detectors."""

import pytest
import numpy as np
import cv2
from edge_motion.tracking import KeypointDetector, SparseLKTracker


def test_keypoint_detection():
    """Verify Shi-Tomasi and uniform grid keypoint generators."""
    # Create synthetic checkerboard/square image with sharp corners
    img = np.zeros((128, 128), dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (70, 70), 255, -1)
    cv2.rectangle(img, (80, 80), (110, 110), 255, -1)

    pts = KeypointDetector.detect_shi_tomasi(img, max_corners=50)
    assert len(pts) > 0
    assert pts.shape[1] == 2

    # Grid generator
    grid = KeypointDetector.generate_uniform_grid((128, 128), grid_step=16, margin=16)
    assert len(grid) > 0
    assert np.all(grid[:, 0] >= 16) and np.all(grid[:, 0] <= 112)
    assert np.all(grid[:, 1] >= 16) and np.all(grid[:, 1] <= 112)


def test_sparse_lk_translation_tracking():
    """Verify LK tracker tracks a rigid 2D translation accurately with FB error check."""
    # Frame 1: Circle at (50, 50)
    frame1 = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(frame1, (50, 50), 12, 220, -1)

    # Frame 2: Shifted by dx=+3, dy=+2 to (53, 52)
    frame2 = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(frame2, (53, 52), 12, 220, -1)

    pts_init = KeypointDetector.detect_shi_tomasi(frame1, max_corners=20)
    assert len(pts_init) > 0

    tracker = SparseLKTracker(win_size=(21, 21), fb_threshold=1.0)
    res = tracker.track_frame_pair(frame1, frame2, pts_init)

    assert len(res.points_next) > 0
    # Average measured displacement should match (+3, +2) within 0.5 pixels
    mean_disp = np.mean(res.displacements, axis=0)
    assert np.isclose(mean_disp[0], 3.0, atol=0.5)
    assert np.isclose(mean_disp[1], 2.0, atol=0.5)

    # Forward-backward errors must all be below fb_threshold
    assert np.all(res.fb_errors <= 1.0)
