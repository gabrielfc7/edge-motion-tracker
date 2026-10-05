"""Edge-Optimized Spatiotemporal Motion Tracking and Cyclic Deformation Engine."""

from edge_motion.benchmark import EdgeLatencyBenchmark, LatencyMetrics
from edge_motion.deformation import (
    HarmonicAnalyzer,
    HarmonicSpectralResult,
    StrainCalculator,
    StrainField2D,
)
from edge_motion.synthetic import (
    SyntheticDeformationGenerator,
    SyntheticPulsatingDataset,
    SyntheticTranslatingDataset,
)
from edge_motion.tracking import (
    DenseFarnebackTracker,
    DenseFlowResult,
    KeypointDetector,
    SparseLKTracker,
    SparseTrackingResult,
)

__version__ = "0.1.0"

__all__ = [
    # Tracking
    "KeypointDetector",
    "SparseLKTracker",
    "SparseTrackingResult",
    "DenseFarnebackTracker",
    "DenseFlowResult",
    # Deformation & Strain
    "StrainCalculator",
    "StrainField2D",
    "HarmonicAnalyzer",
    "HarmonicSpectralResult",
    # Synthetic
    "SyntheticDeformationGenerator",
    "SyntheticPulsatingDataset",
    "SyntheticTranslatingDataset",
    # Benchmark
    "LatencyMetrics",
    "EdgeLatencyBenchmark",
]
