"""Shared procedurally synthesized acoustic fixtures for unit tests.

NOTE: These fixtures are strictly synthetic signal-processing test inputs.
They verify DSP, DTW, parser, and persistence correctness — they MUST NOT be
presented as evidence of real human speech recognition accuracy.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

SR = 16000

# Arbitrary formant/consonant syllable recipes (abstract IDs only — no demo words in src/).
SYLLABLE_PROFILES: dict[str, list[tuple[float, float, float, float]]] = {
    # Each tuple: (f1_hz, f2_hz, duration_s, noise_mix)
    "alpha": [(320.0, 950.0, 0.20, 0.03), (480.0, 2200.0, 0.22, 0.02), (650.0, 1250.0, 0.18, 0.02)],
    "beta": [(720.0, 1850.0, 0.18, 0.08), (420.0, 1050.0, 0.22, 0.02), (310.0, 2400.0, 0.20, 0.03)],
    "gamma": [(550.0, 2600.0, 0.16, 0.14), (780.0, 1300.0, 0.22, 0.02), (390.0, 820.0, 0.18, 0.02)],
    "delta": [
        (290.0, 2100.0, 0.18, 0.05),
        (620.0, 1500.0, 0.20, 0.03),
        (410.0, 2550.0, 0.20, 0.04),
    ],
    "epsilon": [
        (800.0, 1150.0, 0.22, 0.02),
        (350.0, 1950.0, 0.18, 0.09),
        (600.0, 2300.0, 0.18, 0.02),
    ],
    "unknown_x": [
        (520.0, 1620.0, 0.15, 0.45),
        (300.0, 2700.0, 0.20, 0.35),
        (760.0, 900.0, 0.18, 0.40),
    ],
    # Confusable neighbor close to "alpha" (shares first 2 segments, differs slightly in tail).
    "alpha_near": [
        (330.0, 980.0, 0.20, 0.03),
        (490.0, 2150.0, 0.22, 0.02),
        (710.0, 1480.0, 0.18, 0.03),
    ],
}


def synthesize_word(
    profile_name: str,
    *,
    f0_hz: float = 140.0,
    speed: float = 1.0,
    noise_std: float = 0.005,
    seed: int = 0,
    sample_rate: int = SR,
) -> np.ndarray:
    """Synthesize a multi-segment formant-shaped voiced token at 16 kHz."""
    rng = np.random.default_rng(seed)
    segments = SYLLABLE_PROFILES[profile_name]
    chunks: list[np.ndarray] = []

    for f1, f2, dur_s, noise_mix in segments:
        n = max(64, int(round(dur_s * sample_rate / speed)))
        t = np.arange(n, dtype=np.float64) / sample_rate
        # Sawtooth-like harmonic glottal source with slight vibrato.
        f0 = f0_hz * (1.0 + 0.015 * np.sin(2.0 * np.pi * 4.5 * t))
        phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
        source = np.zeros(n, dtype=np.float64)
        for h in range(1, 14):
            source += np.sin(h * phase) / h

        # Two bandpass formant resonators.
        sos1 = butter(
            2,
            [max(80.0, f1 - 90.0), min(sample_rate * 0.45, f1 + 90.0)],
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        sos2 = butter(
            2,
            [max(120.0, f2 - 140.0), min(sample_rate * 0.45, f2 + 140.0)],
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        sig = 0.65 * sosfilt(sos1, source) + 0.35 * sosfilt(sos2, source)

        # Optional consonant-like frication noise.
        if noise_mix > 0.0:
            fric = rng.normal(0.0, 1.0, n)
            sos_hi = butter(2, [2200.0, 6200.0], btype="bandpass", fs=sample_rate, output="sos")
            sig = (1.0 - noise_mix) * sig + noise_mix * sosfilt(sos_hi, fric)

        # Smooth cosine taper at segment boundaries.
        fade = min(int(0.015 * sample_rate), n // 4)
        env = np.ones(n, dtype=np.float64)
        if fade > 0:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
        chunks.append(sig * env)

    audio = np.concatenate(chunks)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * 0.8
    if noise_std > 0:
        audio = audio + rng.normal(0.0, noise_std, audio.shape)
    return audio.astype(np.float32)


def add_silence(audio: np.ndarray, leading_s: float = 0.2, trailing_s: float = 0.2) -> np.ndarray:
    """Wrap an audio token in leading/trailing silence."""
    lead = np.zeros(int(round(leading_s * SR)), dtype=np.float32)
    trail = np.zeros(int(round(trailing_s * SR)), dtype=np.float32)
    return np.concatenate([lead, audio, trail])


@pytest.fixture
def synth_word():
    return synthesize_word
