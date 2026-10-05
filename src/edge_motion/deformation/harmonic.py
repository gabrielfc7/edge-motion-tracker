"""Harmonic analysis, cyclic frequency estimation, and phase decomposition."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import signal


@dataclass
class HarmonicSpectralResult:
    """Frequency domain spectral properties of cyclic deformation signal."""

    dominant_frequency_hz: float
    frequency_bpm_or_rpm: float
    peak_amplitude: float
    frequencies: np.ndarray
    power_spectral_density: np.ndarray


class HarmonicAnalyzer:
    """Extracts cyclic frequencies and harmonic components from temporal deformation signals."""

    @staticmethod
    def analyze_frequency(
        time_series: np.ndarray,
        fps: float,
        min_freq_hz: float = 0.2,
        max_freq_hz: float = 10.0,
    ) -> HarmonicSpectralResult:
        """Estimate dominant cyclic frequency (e.g. cardiac heart rate or oscillation frequency) via FFT.

        Parameters
        ----------
        time_series : np.ndarray
            1D temporal signal of deformation or displacement.
        fps : float
            Frame rate (sampling frequency in Hz).
        min_freq_hz : float, default=0.2
            Minimum physiological / physical frequency to consider.
        max_freq_hz : float, default=10.0
            Maximum frequency to consider.
        """
        s = np.asarray(time_series, dtype=np.float64)
        n = len(s)
        if n < 4:
            raise ValueError("Time series too short for spectral estimation (need at least 4 points).")

        # Detrend signal to remove DC offset and linear drift
        s_detrended = signal.detrend(s)

        # Compute FFT and power spectrum
        fft_vals = np.fft.rfft(s_detrended)
        freqs = np.fft.rfftfreq(n, d=1.0 / fps)
        psd = np.abs(fft_vals) ** 2

        # Mask within valid frequency band
        band_mask = (freqs >= min_freq_hz) & (freqs <= max_freq_hz)

        if np.any(band_mask) and np.max(psd[band_mask]) > 0:
            band_freqs = freqs[band_mask]
            band_psd = psd[band_mask]
            peak_idx = int(np.argmax(band_psd))
            dominant_freq = float(band_freqs[peak_idx])
        else:
            # Fallback if band is empty
            peak_idx = int(np.argmax(psd[1:])) + 1
            dominant_freq = float(freqs[peak_idx])

        peak_amplitude = float((np.max(s) - np.min(s)) / 2.0)
        bpm = dominant_freq * 60.0

        return HarmonicSpectralResult(
            dominant_frequency_hz=dominant_freq,
            frequency_bpm_or_rpm=bpm,
            peak_amplitude=peak_amplitude,
            frequencies=freqs,
            power_spectral_density=psd,
        )
