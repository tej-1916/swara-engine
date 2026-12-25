"""Optional Sarvam AI adapters (strictly decoupled from swara.core)."""

from swara.sarvam.tts import (
    BULBUL_PRICE_PER_1K_CHARS_INR,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_SPEAKER,
    SarvamAPIError,
    SarvamAuthError,
    SarvamBudgetError,
    SarvamQuotaError,
    SarvamRateLimitError,
    SarvamTTSClient,
    SarvamTTSConfig,
    TTSResult,
    TTSUsageTracker,
)

__all__ = [
    "BULBUL_PRICE_PER_1K_CHARS_INR",
    "DEFAULT_TTS_MODEL",
    "DEFAULT_TTS_SPEAKER",
    "SarvamAPIError",
    "SarvamAuthError",
    "SarvamBudgetError",
    "SarvamQuotaError",
    "SarvamRateLimitError",
    "SarvamTTSClient",
    "SarvamTTSConfig",
    "TTSResult",
    "TTSUsageTracker",
]
