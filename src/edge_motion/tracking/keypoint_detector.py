"""Feature point detectors and adaptive spatial grid samplers."""

from __future__ import annotations

import cv2
import numpy as np


class KeypointDetector:
    """Feature keypoint detection for sparse optical flow tracking."""

    @staticmethod
    def detect_shi_tomasi(
        image: np.ndarray,
        max_corners: int = 150,
        quality_level: float = 0.01,
        min_distance: float = 10.0,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Detect salient corner features using the Shi-Tomasi (Good Features to Track) criterion.

        Parameters
        ----------
        image : np.ndarray
            Grayscale image (uint8 or float32).
        max_corners : int
            Maximum number of corners to return.
        quality_level : float
            Parameter characterizing minimal accepted quality of image corners.
        min_distance : float
            Minimum possible Euclidean distance between returned corners.
        mask : np.ndarray, optional
            Optional region of interest mask.

        Returns
        -------
        np.ndarray
            Array of shape (N, 2) containing (x, y) feature coordinates.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            mask=mask,
        )

        if corners is None or len(corners) == 0:
            return np.empty((0, 2), dtype=np.float32)

        return corners.reshape(-1, 2).astype(np.float32)

    @staticmethod
    def generate_uniform_grid(
        image_shape: tuple[int, int],
        grid_step: int = 16,
        margin: int = 16,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Generate uniformly spaced grid of keypoints across image area or mask.

        Parameters
        ----------
        image_shape : tuple[int, int]
            (Height, Width) of image.
        grid_step : int
            Pixel distance between neighboring sample points.
        margin : int
            Boundary margin excluded from sampling.
        mask : np.ndarray, optional
            Binary mask restricting point placement.

        Returns
        -------
        np.ndarray
            Array of shape (N, 2) containing (x, y) grid coordinates.
        """
        h, w = image_shape[:2]
        xs = np.arange(margin, w - margin, grid_step, dtype=np.float32)
        ys = np.arange(margin, h - margin, grid_step, dtype=np.float32)

        grid_x, grid_y = np.meshgrid(xs, ys)
        pts = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float32)

        if mask is not None:
            # Filter points inside non-zero mask pixels
            int_pts = np.round(pts).astype(int)
            valid = (
                (int_pts[:, 1] >= 0)
                & (int_pts[:, 1] < h)
                & (int_pts[:, 0] >= 0)
                & (int_pts[:, 0] < w)
            )
            pts = pts[valid]
            int_pts = int_pts[valid]
            in_mask = mask[int_pts[:, 1], int_pts[:, 0]] > 0
            pts = pts[in_mask]

        return pts
