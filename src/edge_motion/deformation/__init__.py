"""Deformation, strain tensor, and harmonic analysis module."""

from edge_motion.deformation.harmonic import HarmonicAnalyzer, HarmonicSpectralResult
from edge_motion.deformation.strain import StrainCalculator, StrainField2D

__all__ = [
    "StrainCalculator",
    "StrainField2D",
    "HarmonicAnalyzer",
    "HarmonicSpectralResult",
]
