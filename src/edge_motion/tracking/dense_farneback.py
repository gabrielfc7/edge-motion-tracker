"""Dense optical flow computation using Gunnar Farneback's quadratic polynomial expansion."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class DenseFlowResult:
    """Outcome of dense optical flow field calculation."""

    u: np.ndarray          # Horizontal flow field (H, W)
    v: np.ndarray          # Vertical flow field (H, W)
    magnitude: np.ndarray  # Flow speed field (H, W)
    angle: np.ndarray      # Flow direction in radians (H, W)


class DenseFarnebackTracker:
    """Gunnar Farneback dense optical flow estimator.

    Parameters
    ----------
    pyr_scale : float, default=0.5
        Image scale (<1) to build pyramids for each frame.
    levels : int, default=3
        Number of pyramid layers including the initial image.
    winsize : int, default=15
        Averaging window size.
    iterations : int, default=3
        Number of iterations at each pyramid level.
    poly_n : int, default=5
        Size of pixel neighborhood used to find polynomial expansion.
    poly_sigma : float, default=1.2
        Standard deviation of Gaussian used to smooth derivatives.
    """

    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
    ):
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        self.poly_n = poly_n
        self.poly_sigma = poly_sigma

    def compute_flow(
        self,
        img_prev: np.ndarray,
        img_next: np.ndarray,
    ) -> DenseFlowResult:
        """Compute 2D dense velocity vector field between two consecutive frames."""
        if len(img_prev.shape) == 3:
            prev_gray = cv2.cvtColor(img_prev, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = img_prev

        if len(img_next.shape) == 3:
            next_gray = cv2.cvtColor(img_next, cv2.COLOR_BGR2GRAY)
        else:
            next_gray = img_next

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            next_gray,
            None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=self.poly_n,
            poly_sigma=self.poly_sigma,
            flags=0,
        )

        u = flow[..., 0]
        v = flow[..., 1]
        magnitude = np.sqrt(u ** 2 + v ** 2)
        angle = np.arctan2(v, u)

        return DenseFlowResult(u=u, v=v, magnitude=magnitude, angle=angle)

    @staticmethod
    def compute_roi_mean_velocity(
        flow_result: DenseFlowResult,
        mask: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Compute spatial average (u, v) velocity vector over a region of interest."""
        if mask is not None:
            valid_pixels = mask > 0
            if not np.any(valid_pixels):
                return 0.0, 0.0
            mean_u = float(np.mean(flow_result.u[valid_pixels]))
            mean_v = float(np.mean(flow_result.v[valid_pixels]))
        else:
            mean_u = float(np.mean(flow_result.u))
            mean_v = float(np.mean(flow_result.v))

        return mean_u, mean_v
