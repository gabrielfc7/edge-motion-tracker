"""Sparse pyramidal Lucas-Kanade optical flow tracker with forward-backward error validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import cv2
import numpy as np


@dataclass
class SparseTrackingResult:
    """Outcome of sparse optical flow tracking across a pair of frames."""

    points_prev: np.ndarray      # Shape (N_valid, 2)
    points_next: np.ndarray      # Shape (N_valid, 2)
    displacements: np.ndarray    # Shape (N_valid, 2): points_next - points_prev
    fb_errors: np.ndarray        # Shape (N_valid,): forward-backward consistency errors
    valid_mask: np.ndarray       # Boolean mask indicating valid tracked subset


class SparseLKTracker:
    """Pyramidal Lucas-Kanade tracker with forward-backward error pruning.

    Parameters
    ----------
    win_size : tuple[int, int], default=(21, 21)
        Size of the search window at each pyramid level.
    max_level : int, default=3
        0-based maximal pyramid level number.
    max_count : int, default=30
        Maximum number of iterations.
    epsilon : float, default=0.01
        Convergence threshold.
    fb_threshold : float, default=1.0
        Maximum forward-backward consistency error (in pixels) for accepted tracks.
    """

    def __init__(
        self,
        win_size: tuple[int, int] = (21, 21),
        max_level: int = 3,
        max_count: int = 30,
        epsilon: float = 0.01,
        fb_threshold: float = 1.0,
    ):
        self.win_size = win_size
        self.max_level = max_level
        self.fb_threshold = float(fb_threshold)
        self.criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            max_count,
            epsilon,
        )

    def track_frame_pair(
        self,
        img_prev: np.ndarray,
        img_next: np.ndarray,
        points_prev: np.ndarray,
    ) -> SparseTrackingResult:
        """Track points from img_prev to img_next and enforce forward-backward consistency."""
        if len(points_prev) == 0:
            empty = np.empty((0, 2), dtype=np.float32)
            return SparseTrackingResult(empty, empty, empty, np.empty(0, dtype=np.float32), np.empty(0, dtype=bool))

        p0 = points_prev.reshape(-1, 1, 2).astype(np.float32)

        # 1. Forward flow: img_prev -> img_next
        p1, st_fwd, err_fwd = cv2.calcOpticalFlowPyrLK(
            img_prev,
            img_next,
            p0,
            None,
            winSize=self.win_size,
            maxLevel=self.max_level,
            criteria=self.criteria,
        )

        # 2. Backward flow: img_next -> img_prev
        p0_back, st_bwd, err_bwd = cv2.calcOpticalFlowPyrLK(
            img_next,
            img_prev,
            p1,
            None,
            winSize=self.win_size,
            maxLevel=self.max_level,
            criteria=self.criteria,
        )

        # 3. Compute Forward-Backward Euclidean Error
        fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)

        # 4. Consistency filter
        valid = (
            (st_fwd.reshape(-1) == 1)
            & (st_bwd.reshape(-1) == 1)
            & (fb_err <= self.fb_threshold)
        )

        pts_prev_valid = points_prev[valid]
        pts_next_valid = p1.reshape(-1, 2)[valid]
        displacements = pts_next_valid - pts_prev_valid

        return SparseTrackingResult(
            points_prev=pts_prev_valid,
            points_next=pts_next_valid,
            displacements=displacements,
            fb_errors=fb_err[valid],
            valid_mask=valid,
        )

    def track_sequence(
        self,
        frames: Sequence[np.ndarray],
        initial_points: np.ndarray,
    ) -> list[SparseTrackingResult]:
        """Track feature points across a contiguous sequence of video frames."""
        results = []
        current_pts = initial_points.copy()

        for t in range(len(frames) - 1):
            res = self.track_frame_pair(frames[t], frames[t + 1], current_pts)
            results.append(res)
            # Carry over valid next points for next frame step
            current_pts = res.points_next

        return results
