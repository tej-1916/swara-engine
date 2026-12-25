"""Stdlib-only Sarvam Bulbul TTS client with caching, retries, budget caps, and 16 kHz WAV norm."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field

from swara.core.audio import TARGET_SAMPLE_RATE, AudioValidationError, preprocess_audio

DEFAULT_TTS_ENDPOINT = "https://api.sarvam.ai/text-to-speech"
DEFAULT_TTS_MODEL = "bulbul:v4-flash"
# Verified default persona from docs.sarvam.ai for bulbul:v4-flash.
DEFAULT_TTS_SPEAKER = "shubh_enhi_ads"

# Documented public pay-as-you-go rates (INR per 1,000 input characters, docs.sarvam.ai).
BULBUL_PRICE_PER_1K_CHARS_INR: dict[str, float] = {
    "bulbul:v4-flash": 2.0,
    "bulbul:v3": 3.0,
}

TransportFn = Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]]


class SarvamAPIError(RuntimeError):
    """Base error raised for Sarvam API failures (never includes secret API keys)."""


class SarvamAuthError(SarvamAPIError):
    """Raised when SARVAM_API_KEY is missing or rejected (HTTP 401/403)."""


class SarvamQuotaError(SarvamAPIError):
    """Raised on credit/quota exhaustion (HTTP 402 insufficient_quota_error)."""


class SarvamRateLimitError(SarvamAPIError):
    """Raised after exhausting bounded retries on HTTP 429."""


class SarvamBudgetError(SarvamAPIError):
    """Raised when local sample or character budget caps would be exceeded."""


class SarvamTTSConfig(BaseModel):
    """Configuration for Sarvam TTS REST requests and local safety guards."""

    endpoint: str = DEFAULT_TTS_ENDPOINT
    model: str = DEFAULT_TTS_MODEL
    speaker: str = DEFAULT_TTS_SPEAKER
    speech_sample_rate: int = Field(default=TARGET_SAMPLE_RATE, gt=0)
    enable_preprocessing: bool = True
    timeout_s: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=5)
    backoff_base_s: float = Field(default=0.75, ge=0.0)
    cache_dir: Path = Path("benchmarks/cache/sarvam_tts")
    max_samples_budget: int = Field(default=60, ge=1)
    max_chars_budget: int = Field(default=5000, ge=1)


class TTSUsageTracker(BaseModel):
    """Tracks live API calls, cache hits, character counts, latency, and estimated INR cost."""

    api_calls: int = 0
    failed_calls: int = 0
    cache_hits: int = 0
    chars_billed_est: int = 0
    chars_cached: int = 0
    estimated_cost_inr: float = 0.0
    retries: int = 0
    total_api_latency_ms: float = 0.0


class TTSResult(BaseModel):
    """Metadata returned for one synthesized (or cached) 16 kHz mono WAV clip."""

    wav_path: str
    cache_key: str
    from_cache: bool
    model: str
    speaker: str
    language_code: str
    pace: float
    text_chars: int
    duration_s: float
    sample_rate: int
    estimated_cost_inr: float
    generation_latency_ms: float = 0.0


def estimate_cost_inr(model: str, chars: int) -> float:
    """Estimate TTS cost in INR from documented public pricing."""
    rate = BULBUL_PRICE_PER_1K_CHARS_INR.get(model, 2.0)
    return (max(0, chars) / 1000.0) * rate


def _redact_secret(text: str, api_key: str | None) -> str:
    if api_key and api_key in text:
        return text.replace(api_key, "[REDACTED]")
    return text


def _default_transport(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout_s: float,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), resp_headers, exc.read()


def _parse_retry_after(headers: dict[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(raw.strip())
        return max(0.0, min(val, 30.0))
    except ValueError:
        return None


def _decode_and_normalize_wav(wav_bytes: bytes, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Decode raw WAV bytes, validate integrity, and normalize to 16 kHz mono float32."""
    if not wav_bytes:
        raise SarvamAPIError("Sarvam TTS returned empty audio payload")
    try:
        audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    except Exception as exc:
        raise SarvamAPIError(f"Sarvam TTS returned invalid WAV bytes: {exc}") from exc
    try:
        return preprocess_audio(audio, sample_rate=int(sr), target_sr=target_sr)
    except AudioValidationError as exc:
        raise SarvamAPIError(f"Sarvam TTS audio failed validation: {exc}") from exc


class SarvamTTSClient:
    """Modular Sarvam TTS client with env auth, bounded retries, caching, and budget guards."""

    def __init__(
        self,
        config: SarvamTTSConfig | None = None,
        *,
        api_key: str | None = None,
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or SarvamTTSConfig()
        self._api_key = api_key if api_key is not None else os.environ.get("SARVAM_API_KEY", "")
        self._transport: TransportFn = transport or _default_transport
        self._sleep = sleep_fn
        self.usage = TTSUsageTracker()

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key and self._api_key.strip())

    def _cache_key(self, text: str, language_code: str, speaker: str, pace: float) -> str:
        payload = {
            "model": self.config.model,
            "language_code": language_code,
            "speaker": speaker,
            "pace": round(float(pace), 4),
            "sample_rate": self.config.speech_sample_rate,
            "preprocessing": self.config.enable_preprocessing,
            "text": text,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return digest[:24]

    def _load_cached(self, key: str, text_chars: int) -> TTSResult | None:
        wav_path = self.config.cache_dir / f"{key}.wav"
        meta_path = self.config.cache_dir / f"{key}.json"
        if not wav_path.is_file() or not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
            if sr != TARGET_SAMPLE_RATE or audio.size == 0:
                return None
            self.usage.cache_hits += 1
            self.usage.chars_cached += text_chars
            return TTSResult(
                wav_path=str(wav_path),
                cache_key=key,
                from_cache=True,
                model=str(meta["model"]),
                speaker=str(meta["speaker"]),
                language_code=str(meta["language_code"]),
                pace=float(meta["pace"]),
                text_chars=text_chars,
                duration_s=float(len(audio)) / float(sr),
                sample_rate=int(sr),
                estimated_cost_inr=0.0,
            )
        except Exception:
            return None

    def _request_with_retries(self, payload: dict[str, object]) -> dict[str, object]:
        if not self.has_api_key:
            raise SarvamAuthError(
                "SARVAM_API_KEY is not set in the environment. Export it before live TTS calls."
            )
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "api-subscription-key": self._api_key,
        }

        last_err: str = "unknown error"
        for attempt in range(self.config.max_retries + 1):
            try:
                status, resp_headers, raw = self._transport(
                    self.config.endpoint, headers, body, self.config.timeout_s
                )
            except (TimeoutError, urllib.error.URLError, OSError) as exc:
                last_err = _redact_secret(str(exc), self._api_key)
                if attempt < self.config.max_retries:
                    self.usage.retries += 1
                    self._sleep(self.config.backoff_base_s * (2**attempt))
                    continue
                raise SarvamAPIError(
                    f"Sarvam TTS network/timeout error after {attempt + 1} attempts: {last_err}"
                ) from exc

            if 200 <= status < 300:
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise SarvamAPIError(f"Sarvam TTS returned malformed JSON: {exc}") from exc
                if not isinstance(data, dict):
                    raise SarvamAPIError("Sarvam TTS response JSON must be an object")
                return data

            err_snippet = _redact_secret(raw.decode("utf-8", errors="replace")[:300], self._api_key)
            if status in (401, 403):
                raise SarvamAuthError(
                    f"Sarvam authentication failed (HTTP {status}): {err_snippet}"
                )
            if status == 402:
                raise SarvamQuotaError(f"Sarvam credit/quota exhausted (HTTP 402): {err_snippet}")
            if status == 429:
                last_err = f"HTTP 429: {err_snippet}"
                if attempt < self.config.max_retries:
                    self.usage.retries += 1
                    delay = _parse_retry_after(resp_headers)
                    if delay is None:
                        delay = self.config.backoff_base_s * (2**attempt)
                    self._sleep(delay)
                    continue
                raise SarvamRateLimitError(
                    f"Sarvam TTS rate limit persisted after {attempt + 1} attempts: {last_err}"
                )
            if status >= 500:
                last_err = f"HTTP {status}: {err_snippet}"
                if attempt < self.config.max_retries:
                    self.usage.retries += 1
                    self._sleep(self.config.backoff_base_s * (2**attempt))
                    continue
                raise SarvamAPIError(
                    f"Sarvam TTS server error after {attempt + 1} attempts: {last_err}"
                )
            raise SarvamAPIError(f"Sarvam TTS request rejected (HTTP {status}): {err_snippet}")

        raise SarvamAPIError(f"Sarvam TTS failed: {last_err}")

    def synthesize(
        self,
        *,
        text: str,
        language_code: str,
        speaker: str | None = None,
        pace: float = 1.0,
        use_cache: bool = True,
    ) -> TTSResult:
        """Synthesize text to a cached, validated 16 kHz mono WAV file."""
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("TTS text cannot be empty")
        if len(clean_text) > 2500:
            raise ValueError(f"TTS text exceeds 2500 char REST limit (got {len(clean_text)})")
        if not (0.5 <= pace <= 2.0):
            raise ValueError(f"TTS pace must be in [0.5, 2.0], got {pace}")

        chosen_speaker = speaker or self.config.speaker
        text_chars = len(clean_text)
        key = self._cache_key(clean_text, language_code, chosen_speaker, pace)

        if use_cache:
            cached = self._load_cached(key, text_chars)
            if cached is not None:
                return cached

        if self.usage.api_calls + 1 > self.config.max_samples_budget:
            raise SarvamBudgetError(
                f"Sample budget cap reached ({self.config.max_samples_budget} live API calls)"
            )
        if self.usage.chars_billed_est + text_chars > self.config.max_chars_budget:
            raise SarvamBudgetError(
                f"Character budget cap reached ({self.config.max_chars_budget} chars)"
            )

        payload: dict[str, object] = {
            "text": clean_text,
            "target_language_code": language_code,
            "model": self.config.model,
            "speaker": chosen_speaker,
            "pace": float(pace),
            "speech_sample_rate": int(self.config.speech_sample_rate),
            "enable_preprocessing": bool(self.config.enable_preprocessing),
        }
        t0 = time.perf_counter()
        try:
            data = self._request_with_retries(payload)
        except Exception:
            self.usage.failed_calls += 1
            raise
        api_latency_ms = (time.perf_counter() - t0) * 1000.0
        audios = data.get("audios")
        if not isinstance(audios, list) or not audios or not isinstance(audios[0], str):
            raise SarvamAPIError("Sarvam TTS response missing base64 'audios[0]' field")

        try:
            raw_wav = base64.b64decode(audios[0], validate=True)
        except Exception as exc:
            raise SarvamAPIError(f"Sarvam TTS returned invalid base64 audio: {exc}") from exc

        audio_16k = _decode_and_normalize_wav(raw_wav, target_sr=TARGET_SAMPLE_RATE)
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        wav_path = self.config.cache_dir / f"{key}.wav"
        meta_path = self.config.cache_dir / f"{key}.json"
        sf.write(wav_path, audio_16k, TARGET_SAMPLE_RATE, subtype="PCM_16")

        cost = estimate_cost_inr(self.config.model, text_chars)
        meta = {
            "cache_key": key,
            "model": self.config.model,
            "speaker": chosen_speaker,
            "language_code": language_code,
            "pace": float(pace),
            "text_chars": text_chars,
            "duration_s": float(len(audio_16k)) / float(TARGET_SAMPLE_RATE),
            "sample_rate": TARGET_SAMPLE_RATE,
            "estimated_cost_inr": cost,
            "generation_latency_ms": api_latency_ms,
            "request_id": data.get("request_id"),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        self.usage.api_calls += 1
        self.usage.chars_billed_est += text_chars
        self.usage.estimated_cost_inr += cost
        self.usage.total_api_latency_ms += api_latency_ms

        return TTSResult(
            wav_path=str(wav_path),
            cache_key=key,
            from_cache=False,
            model=self.config.model,
            speaker=chosen_speaker,
            language_code=language_code,
            pace=float(pace),
            text_chars=text_chars,
            duration_s=float(len(audio_16k)) / float(TARGET_SAMPLE_RATE),
            sample_rate=TARGET_SAMPLE_RATE,
            estimated_cost_inr=cost,
            generation_latency_ms=api_latency_ms,
        )

    def get_budget_status(self) -> dict[str, object]:
        """Return remaining sample/character budget and usage summary."""
        mean_lat = (
            self.usage.total_api_latency_ms / self.usage.api_calls
            if self.usage.api_calls > 0
            else 0.0
        )
        return {
            "model": self.config.model,
            "api_calls": self.usage.api_calls,
            "remaining_samples": max(0, self.config.max_samples_budget - self.usage.api_calls),
            "chars_billed_est": self.usage.chars_billed_est,
            "remaining_chars": max(0, self.config.max_chars_budget - self.usage.chars_billed_est),
            "estimated_cost_inr": self.usage.estimated_cost_inr,
            "mean_api_latency_ms": mean_lat,
            "failed_calls": self.usage.failed_calls,
            "retries": self.usage.retries,
            "cache_hits": self.usage.cache_hits,
        }

    def verify_minimal_tts(self, language_code: str = "en-IN", text: str = "ok") -> TTSResult:
        """Perform a single minimal authenticated TTS call to verify API access."""
        return self.synthesize(text=text, language_code=language_code, pace=1.0, use_cache=False)
