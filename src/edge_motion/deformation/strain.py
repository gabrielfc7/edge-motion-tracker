"""Spatiotemporal strain tensor and deformation measurement engine."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class StrainField2D:
    """2D spatial distribution of mechanical/biomedical strain components."""

    eps_xx: np.ndarray      # Normal strain in X direction
    eps_yy: np.ndarray      # Normal strain in Y direction
    eps_xy: np.ndarray      # Shear strain
    principal_1: np.ndarray # Maximum principal strain
    principal_2: np.ndarray # Minimum principal strain
    max_shear: np.ndarray   # Maximum in-plane shear strain


class StrainCalculator:
    """Calculates infinitesimal and Green-Lagrangian strain tensors from displacement fields."""

    @staticmethod
    def compute_infinitesimal_strain(u: np.ndarray, v: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> StrainField2D:
        """Compute infinitesimal 2D Cauchy strain tensor from displacement fields.

        Parameters
        ----------
        u : np.ndarray
            Horizontal displacement field (H, W).
        v : np.ndarray
            Vertical displacement field (H, W).
        dx, dy : float
            Spatial grid spacing (in pixels or physical units).
        """
        # Central difference gradients
        # np.gradient returns [d/dy, d/dx] along axes 0 and 1
        du_dy, du_dx = np.gradient(u, dy, dx)
        dv_dy, dv_dx = np.gradient(v, dy, dx)

        eps_xx = du_dx
        eps_yy = dv_dy
        eps_xy = 0.5 * (du_dy + dv_dx)

        # Eigenvalues of 2x2 symmetric strain tensor (Principal Strains)
        # lambda_{1,2} = (eps_xx + eps_yy)/2 +/- sqrt(((eps_xx - eps_yy)/2)^2 + eps_xy^2)
        mean_normal = 0.5 * (eps_xx + eps_yy)
        diff_radius = np.sqrt(0.25 * (eps_xx - eps_yy) ** 2 + eps_xy ** 2)

        principal_1 = mean_normal + diff_radius
        principal_2 = mean_normal - diff_radius
        max_shear = diff_radius

        return StrainField2D(
            eps_xx=eps_xx,
            eps_yy=eps_yy,
            eps_xy=eps_xy,
            principal_1=principal_1,
            principal_2=principal_2,
            max_shear=max_shear,
        )

    @staticmethod
    def compute_radial_strain_from_points(
        points_trajectory: np.ndarray,
        center: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute radial deformation and fractional strain over time for tracked points.

        Parameters
        ----------
        points_trajectory : np.ndarray
            Tracked coordinates array of shape (T, N, 2) where T is frames, N is points.
        center : tuple[float, float], optional
            Fixed center coordinate (x_c, y_c). If None, calculated from initial frame centroid.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (mean_radius_over_time, radial_strain_over_time) of shape (T,).
        """
        t_steps, n_pts, _ = points_trajectory.shape

        if center is None:
            c = np.mean(points_trajectory[0], axis=0)
        else:
            c = np.asarray(center, dtype=np.float32)

        radii_t = np.zeros(t_steps, dtype=np.float64)

        for t in range(t_steps):
            diffs = points_trajectory[t] - c
            r_pts = np.linalg.norm(diffs, axis=1)
            radii_t[t] = np.mean(r_pts)

        r0 = radii_t[0]
        if r0 == 0:
            radial_strain = np.zeros_like(radii_t)
        else:
            radial_strain = (radii_t - r0) / r0

        return radii_t, radial_strain
