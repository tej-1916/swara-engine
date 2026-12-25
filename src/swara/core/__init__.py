"""Offline speech learning core (zero web/cloud dependencies)."""

from swara.core.engine import RecognitionOutcome, SwaraEngine
from swara.core.features import FeatureExtractor, MFCCExtractor

__all__ = ["FeatureExtractor", "MFCCExtractor", "RecognitionOutcome", "SwaraEngine"]
