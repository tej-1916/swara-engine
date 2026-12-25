"""Mocked unit tests for SarvamTTSClient (zero live network calls)."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
import soundfile as sf

from swara.sarvam.tts import (
    SarvamAPIError,
    SarvamAuthError,
    SarvamBudgetError,
    SarvamQuotaError,
    SarvamRateLimitError,
    SarvamTTSClient,
    SarvamTTSConfig,
    estimate_cost_inr,
)


def _wav_b64(sample_rate: int = 24000, channels: int = 2, duration_s: float = 0.5) -> str:
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    tone = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    audio = np.stack([tone, tone], axis=1) if channels == 2 else tone
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_synthesize_decodes_resamples_caches_and_tracks_cost(tmp_path):
    calls: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def fake_transport(url, headers, body, timeout_s):
        calls.append((url, headers, json.loads(body.decode("utf-8"))))
        resp = json.dumps({"request_id": "req-1", "audios": [_wav_b64(24000, 2, 0.4)]}).encode()
        return 200, {}, resp

    client = SarvamTTSClient(
        SarvamTTSConfig(cache_dir=tmp_path / "cache", max_samples_budget=5),
        api_key="test-secret-key",
        transport=fake_transport,
    )
    r1 = client.synthesize(text="hello", language_code="en-IN", speaker="simran_en_customer")
    assert r1.from_cache is False
    assert r1.sample_rate == 16000
    assert abs(r1.duration_s - 0.4) < 0.02
    assert r1.estimated_cost_inr == pytest.approx(estimate_cost_inr("bulbul:v4-flash", 5))
    assert calls[0][2]["model"] == "bulbul:v4-flash"
    assert calls[0][2]["target_language_code"] == "en-IN"
    assert calls[0][1]["api-subscription-key"] == "test-secret-key"

    # Verify secret is never written into cache metadata JSON.
    meta_files = list((tmp_path / "cache").glob("*.json"))
    assert len(meta_files) == 1
    assert "test-secret-key" not in meta_files[0].read_text(encoding="utf-8")

    # Second call with identical params hits local SHA256 cache (no extra HTTP call).
    r2 = client.synthesize(text="hello", language_code="en-IN", speaker="simran_en_customer")
    assert r2.from_cache is True
    assert r2.estimated_cost_inr == 0.0
    assert len(calls) == 1
    assert client.usage.api_calls == 1
    assert client.usage.cache_hits == 1
    budget = client.get_budget_status()
    assert budget["remaining_samples"] == 4
    assert budget["api_calls"] == 1
    assert budget["failed_calls"] == 0


def test_missing_auth_and_error_codes_never_leak_key(tmp_path):
    no_key = SarvamTTSClient(SarvamTTSConfig(cache_dir=tmp_path / "c1"), api_key="")
    with pytest.raises(SarvamAuthError):
        no_key.synthesize(text="ok", language_code="en-IN")

    secret = "super-secret-xyz-123"

    def err_401(url, headers, body, timeout_s):
        return 401, {}, f"bad key {secret}".encode()

    c401 = SarvamTTSClient(
        SarvamTTSConfig(cache_dir=tmp_path / "c2"), api_key=secret, transport=err_401
    )
    with pytest.raises(SarvamAuthError) as exc_info:
        c401.synthesize(text="ok", language_code="en-IN")
    assert secret not in str(exc_info.value)

    def err_402(url, headers, body, timeout_s):
        return 402, {}, b'{"error":{"code":"insufficient_quota_error"}}'

    c402 = SarvamTTSClient(
        SarvamTTSConfig(cache_dir=tmp_path / "c3"), api_key=secret, transport=err_402
    )
    with pytest.raises(SarvamQuotaError):
        c402.synthesize(text="ok", language_code="en-IN")


def test_retries_429_and_respects_retry_after(tmp_path):
    attempts = 0
    sleeps: list[float] = []

    def flaky(url, headers, body, timeout_s):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 429, {"retry-after": "1.5"}, b"rate limited"
        return 200, {}, json.dumps({"audios": [_wav_b64(16000, 1, 0.3)]}).encode()

    client = SarvamTTSClient(
        SarvamTTSConfig(cache_dir=tmp_path / "c4", max_retries=2),
        api_key="k",
        transport=flaky,
        sleep_fn=sleeps.append,
    )
    res = client.synthesize(text="hi", language_code="hi-IN")
    assert res.from_cache is False
    assert attempts == 2
    assert sleeps == [1.5]
    assert client.usage.retries == 1

    # Always 429 exhausts retries cleanly.
    def always_429(url, headers, body, timeout_s):
        return 429, {}, b"slow down"

    c_fail = SarvamTTSClient(
        SarvamTTSConfig(cache_dir=tmp_path / "c5", max_retries=1, backoff_base_s=0.01),
        api_key="k",
        transport=always_429,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(SarvamRateLimitError):
        c_fail.synthesize(text="hi", language_code="hi-IN")


def test_budget_cap_and_corrupt_audio_payload_rejected(tmp_path):
    def ok_transport(url, headers, body, timeout_s):
        return 200, {}, json.dumps({"audios": [_wav_b64(16000, 1, 0.3)]}).encode()

    client = SarvamTTSClient(
        SarvamTTSConfig(cache_dir=tmp_path / "c6", max_samples_budget=1),
        api_key="k",
        transport=ok_transport,
    )
    client.synthesize(text="one", language_code="en-IN")
    with pytest.raises(SarvamBudgetError):
        client.synthesize(text="two", language_code="en-IN")

    def bad_wav(url, headers, body, timeout_s):
        return 200, {}, json.dumps({"audios": [base64.b64encode(b"garbage").decode()]}).encode()

    c_bad = SarvamTTSClient(
        SarvamTTSConfig(cache_dir=tmp_path / "c7"), api_key="k", transport=bad_wav
    )
    with pytest.raises(SarvamAPIError):
        c_bad.synthesize(text="bad", language_code="en-IN")
