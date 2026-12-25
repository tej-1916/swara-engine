"""Unit tests for 16 kHz audio preprocessing and energy-based VAD."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from swara.core.audio import (
    TARGET_SAMPLE_RATE,
    AudioValidationError,
    detect_speech_segments,
    load_audio,
    preprocess_audio,
    trim_silence_vad,
)


def test_preprocess_resamples_stereo_and_removes_dc(synth_word):
    mono_16k = synth_word("alpha", seed=1)
    # Upsample trivially by repeating samples to 32 kHz stereo with DC bias.
    stereo_32k = np.repeat(mono_16k, 2) + 0.25
    stereo_32k = np.stack([stereo_32k, stereo_32k], axis=1)

    out = preprocess_audio(stereo_32k, sample_rate=32000)

    assert out.dtype == np.float32
    assert out.ndim == 1
    assert abs(len(out) - len(mono_16k)) <= 4
    assert abs(float(np.mean(out))) < 0.02
    assert float(np.max(np.abs(out))) <= 1.0


def test_preprocess_rejects_nan_inf_empty_and_bad_rate():
    with pytest.raises(AudioValidationError):
        preprocess_audio(np.array([], dtype=np.float32), sample_rate=TARGET_SAMPLE_RATE)

    with pytest.raises(AudioValidationError):
        preprocess_audio(np.array([0.1, np.nan, 0.2], dtype=np.float32), sample_rate=16000)

    with pytest.raises(AudioValidationError):
        preprocess_audio(np.array([0.1, np.inf, 0.2], dtype=np.float32), sample_rate=16000)

    with pytest.raises(AudioValidationError):
        preprocess_audio(np.zeros(1600, dtype=np.float32), sample_rate=0)

    with pytest.raises(AudioValidationError):
        preprocess_audio(np.zeros((2, 2, 2), dtype=np.float32), sample_rate=16000)


def test_preprocess_handles_pure_silence_without_nan():
    out = preprocess_audio(np.zeros(1600, dtype=np.float32), sample_rate=16000)
    assert out.shape == (1600,)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) == 0.0


def test_vad_trims_leading_and_trailing_silence(synth_word):
    word = synth_word("alpha", seed=2, noise_std=0.0)
    padded = np.concatenate(
        [
            np.zeros(8000, dtype=np.float32),  # 0.5 s silence
            word,
            np.zeros(8000, dtype=np.float32),  # 0.5 s silence
        ]
    )

    trimmed = trim_silence_vad(padded)
    assert len(trimmed) < len(padded) - 10000
    assert abs(len(trimmed) - len(word)) < int(0.12 * TARGET_SAMPLE_RATE)


def test_vad_returns_empty_for_pure_silence_or_tiny_noise():
    assert len(trim_silence_vad(np.zeros(16000, dtype=np.float32))) == 0
    low_noise = np.random.default_rng(0).normal(0.0, 1e-5, 16000).astype(np.float32)
    assert len(trim_silence_vad(low_noise)) == 0


def test_vad_rejects_low_freq_rumble_and_flat_room_noise(synth_word):
    rng = np.random.default_rng(7)
    t = np.arange(24000, dtype=np.float32) / 16000.0
    # Heavy 80 Hz laptop fan/hum + steady broadband ambient noise, ZERO speech.
    hum = (0.12 * np.sin(2.0 * np.pi * 80.0 * t) + rng.normal(0.0, 0.015, len(t))).astype(
        np.float32
    )
    assert detect_speech_segments(hum) == []

    # Speech word embedded inside same 80 Hz hum + ambient room noise must trim noise tails!
    word = synth_word("alpha", seed=5)
    noisy = hum.copy()
    start = 8000
    noisy[start : start + len(word)] += word * 0.45
    segs = detect_speech_segments(noisy)
    assert len(segs) == 1
    seg_s, seg_e = segs[0]
    assert seg_s > 4000
    assert seg_e < 20000


def test_detect_speech_segments_finds_two_separated_words(synth_word):
    w1 = synth_word("alpha", seed=1, noise_std=0.0)
    w2 = synth_word("beta", seed=2, noise_std=0.0)
    audio = np.concatenate(
        [
            np.zeros(3200, dtype=np.float32),
            w1,
            np.zeros(4800, dtype=np.float32),  # 0.3 s pause
            w2,
            np.zeros(3200, dtype=np.float32),
        ]
    )
    segs = detect_speech_segments(audio, merge_gap_ms=100.0)
    assert len(segs) == 2


def test_load_audio_reads_wav_and_rejects_corrupt_file(tmp_path, synth_word):
    wav = tmp_path / "ok.wav"
    sf.write(wav, synth_word("alpha", seed=3), 16000)
    loaded = load_audio(wav)
    assert loaded.dtype == np.float32
    assert loaded.ndim == 1
    assert len(loaded) > 4000

    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"not a real wav header at all")
    with pytest.raises(AudioValidationError):
        load_audio(bad)

    with pytest.raises(AudioValidationError):
        load_audio(tmp_path / "missing.wav")
