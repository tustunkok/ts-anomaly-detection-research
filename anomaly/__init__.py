"""Cheap, scalable, online anomaly detection (Tier 1 of the research note).

See `research/anomaly-detection-cheap-scalable-online.md` for the background,
and `research/tier1-seasonal-residual.md` for the in-depth intuition behind the
implementation in this package.
"""

from anomaly.tier1 import SeasonalResidualDetector

__all__ = ["SeasonalResidualDetector"]
