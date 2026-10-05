"""Synthetic cyclic deformation and motion video generator for quantitative validation."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class SyntheticPulsatingDataset:
    """Dataset with ground-truth radial deformation and cyclic dynamics."""

    frames: np.ndarray       # Shape (T, H, W), uint8
    true_radii: np.ndarray   # Shape (T,)
    true_strain: np.ndarray  # Shape (T,)
    fps: float
    true_freq_hz: float
    center: tuple[float, float]


@dataclass
class SyntheticTranslatingDataset:
    """Dataset with ground-truth translational motion trajectories."""

    frames: np.ndarray           # Shape (T, H, W), uint8
    true_positions: np.ndarray   # Shape (T, 2), (x, y)
    true_displacements: np.ndarray # Shape (T, 2)
    fps: float
    true_freq_hz: float


class SyntheticDeformationGenerator:
    """Generates ground-truth video streams simulating cyclic biomedical and mechanical motion."""

    @staticmethod
    def generate_pulsating_disc(
        n_frames: int = 60,
        height: int = 256,
        width: int = 256,
        fps: float = 30.0,
        base_radius: float = 45.0,
        amplitude: float = 9.0,
        freq_hz: float = 1.5,
        noise_sigma: float = 1.5,
        seed: int = 42,
    ) -> SyntheticPulsatingDataset:
        """Simulate a pulsating cylinder/cardiac chamber with radial expansion/contraction."""
        rng = np.random.default_rng(seed)
        center_x, center_y = width / 2.0, height / 2.0

        t_vec = np.arange(n_frames) / fps
        true_radii = base_radius + amplitude * np.sin(2.0 * np.pi * freq_hz * t_vec)
        true_strain = (true_radii - base_radius) / base_radius

        frames = np.zeros((n_frames, height, width), dtype=np.uint8)

        # Coordinate grid for fast vector rendering
        y_grid, x_grid = np.ogrid[:height, :width]
        dist_from_center = np.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)

        # Fixed background speckle texture
        texture_base = rng.uniform(40, 70, size=(height, width)).astype(np.float32)

        for t in range(n_frames):
            r_curr = true_radii[t]
            # Disc interior with Gaussian smooth boundary
            boundary_diff = r_curr - dist_from_center
            # Sigmoid edge
            mask = 1.0 / (1.0 + np.exp(-boundary_diff / 1.5))

            # Texture inside disc
            frame_float = texture_base + mask * 120.0
            if noise_sigma > 0:
                frame_float += rng.normal(0, noise_sigma, size=(height, width))

            frames[t] = np.clip(frame_float, 0, 255).astype(np.uint8)

        return SyntheticPulsatingDataset(
            frames=frames,
            true_radii=true_radii,
            true_strain=true_strain,
            fps=fps,
            true_freq_hz=freq_hz,
            center=(center_x, center_y),
        )

    @staticmethod
    def generate_translating_target(
        n_frames: int = 60,
        height: int = 256,
        width: int = 256,
        fps: float = 30.0,
        amp_x: float = 20.0,
        amp_y: float = 10.0,
        freq_hz: float = 2.0,
        seed: int = 42,
    ) -> SyntheticTranslatingDataset:
        """Simulate a periodic cyclic mechanical translation with known trajectory."""
        rng = np.random.default_rng(seed)
        c_x, c_y = width / 2.0, height / 2.0
        t_vec = np.arange(n_frames) / fps

        pos_x = c_x + amp_x * np.sin(2.0 * np.pi * freq_hz * t_vec)
        pos_y = c_y + amp_y * np.cos(2.0 * np.pi * freq_hz * t_vec)
        true_positions = np.column_stack([pos_x, pos_y])
        true_displacements = true_positions - true_positions[0]

        frames = np.zeros((n_frames, height, width), dtype=np.uint8)

        for t in range(n_frames):
            frame = np.full((height, width), 30, dtype=np.uint8)
            px = int(np.round(pos_x[t]))
            py = int(np.round(pos_y[t]))
            # Draw textured rectangle
            cv2.rectangle(frame, (px - 15, py - 15), (px + 15, py + 15), 180, -1)
            cv2.circle(frame, (px, py), 6, 240, -1)
            noise = rng.normal(0, 1.5, size=(height, width))
            frames[t] = np.clip(frame + noise, 0, 255).astype(np.uint8)

        return SyntheticTranslatingDataset(
            frames=frames,
            true_positions=true_positions,
            true_displacements=true_displacements,
            fps=fps,
            true_freq_hz=freq_hz,
        )
