"""
SiT-DiffPath v2: Enhanced OOD Detection System
=====================================

Phase 1 & 2 Implementation:
- Basic DiffPath statistics (S^(1), S^(2))
- SiT-specific geometric statistics (L, η, κ̄)
- Hutchinson divergence computation
- Hybrid approach combining traditional and SiT-specific features
"""

from .core.statistics import (
    BasicDiffPathStatistics,
    SiTGeometricStatistics,
    HutchinsonDivergence
)
from .core.ood_system import SiTDiffPathV2
from .core.reverse_sampler import SiTReverseSamplerV2

__version__ = "2.0.0"
__all__ = [
    "BasicDiffPathStatistics",
    "SiTGeometricStatistics",
    "HutchinsonDivergence",
    "SiTDiffPathV2",
    "SiTReverseSamplerV2"
]