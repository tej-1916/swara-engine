"""Interchangeable acoustic FeatureExtractor protocol and pure NumPy/SciPy MFCC baseline."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from scipy.fft import dct

from swara.core.audio import TARGET_SAMPLE_RATE


@runtime_checkable
class FeatureExtractor(Protocol):
    """Contract shared by Phase 01 MFCC and Phase 02+ neural SSL extractors."""

    name: str
    frame_rate_hz: float
    feature_dim: int

    def extract(self, audio_16k: np.ndarray) -> np.ndarray:
        """Extract frame-aligned features of shape [T, D] (float32)."""
        ...


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    low_freq_hz: float = 50.0,
    high_freq_hz: float | None = None,
) -> np.ndarray:
    """Create triangular Mel filterbank matrix of shape [n_mels, n_fft // 2 + 1]."""
    high = high_freq_hz if high_freq_hz is not None else min(7600.0, sample_rate * 0.5)
    mel_points = np.linspace(_hz_to_mel(low_freq_hz), _hz_to_mel(high), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    n_freqs = n_fft // 2 + 1
    fbank = np.zeros((n_mels, n_freqs), dtype=np.float64)

    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(max(0, left), min(n_freqs, center)):
            fbank[m - 1, k] = (k - left) / float(center - left)
        for k in range(max(0, center), min(n_freqs, right)):
            fbank[m - 1, k] = (right - k) / float(right - center)
    return fbank


def _compute_deltas(features: np.ndarray, width: int = 2) -> np.ndarray:
    """Compute regression delta coefficients along time axis with edge padding."""
    t_steps = features.shape[0]
    if t_steps == 0:
        return np.empty_like(features)
    padded = np.pad(features, ((width, width), (0, 0)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    deltas = np.zeros_like(features, dtype=np.float64)
    for n in range(1, width + 1):
        deltas += n * (
            padded[width + n : width + n + t_steps] - padded[width - n : width - n + t_steps]
        )
    return deltas / denom


class MFCCExtractor:
    """36-dim energy-invariant MFCC (c1..c12 + delta + delta-delta) with CMN & L2 frame norm."""

    def __init__(
        self,
        sample_rate: int = TARGET_SAMPLE_RATE,
        *,
        n_mfcc: int = 13,
        n_mels: int = 26,
        n_fft: int = 512,
        frame_ms: float = 25.0,
        hop_ms: float = 10.0,
        pre_emphasis: float = 0.97,
        include_c0: bool = False,
        apply_cmvn: bool = True,
        apply_variance_norm: bool = False,
        normalize_frames: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.frame_len = int(round(sample_rate * frame_ms / 1000.0))
        self.hop_len = int(round(sample_rate * hop_ms / 1000.0))
        self.pre_emphasis = pre_emphasis
        self.include_c0 = include_c0
        self.apply_cmvn = apply_cmvn
        self.apply_variance_norm = apply_variance_norm
        self.normalize_frames = normalize_frames

        n_static = n_mfcc if include_c0 else (n_mfcc - 1)
        self.frame_rate_hz = 1000.0 / hop_ms
        self.feature_dim = n_static * 3
        norm_tag = "cmvn" if apply_variance_norm else ("cmn" if apply_cmvn else "raw")
        self.name = f"mfcc-{self.feature_dim}-{norm_tag}"

        self._window = np.hamming(self.frame_len).astype(np.float64)
        self._mel_fb = _build_mel_filterbank(sample_rate, n_fft, n_mels)

    def extract(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute [T, 36] float32 MFCC (c1..c12) + delta + delta-delta features."""
        arr = np.asarray(audio_16k, dtype=np.float64)
        if arr.ndim != 1 or not np.all(np.isfinite(arr)):
            raise ValueError("Expected finite 1D audio array")
        if arr.shape[0] < self.frame_len:
            raise ValueError(
                f"Audio too short for MFCC extraction: {arr.shape[0]} < {self.frame_len} samples"
            )

        # Pre-emphasis high-pass filter.
        emphasized = np.empty_like(arr)
        emphasized[0] = arr[0]
        emphasized[1:] = arr[1:] - self.pre_emphasis * arr[:-1]

        # Frame slicing.
        n_frames = 1 + (emphasized.shape[0] - self.frame_len) // self.hop_len
        idx = (
            np.arange(self.frame_len, dtype=np.int64)[None, :]
            + np.arange(n_frames, dtype=np.int64)[:, None] * self.hop_len
        )
        frames = emphasized[idx] * self._window[None, :]

        # Power spectrum -> Mel log energies -> DCT cepstra.
        mag_spec = np.abs(np.fft.rfft(frames, n=self.n_fft, axis=1))
        pow_spec = (1.0 / self.n_fft) * (mag_spec * mag_spec)
        mel_energies = np.dot(pow_spec, self._mel_fb.T)
        log_mel = np.log(np.maximum(mel_energies, 1e-10))
        mfcc_all = dct(log_mel, type=2, axis=1, norm="ortho")[:, : self.n_mfcc]
        mfcc = mfcc_all if self.include_c0 else mfcc_all[:, 1:]

        # First and second temporal derivatives.
        delta = _compute_deltas(mfcc, width=2)
        delta2 = _compute_deltas(delta, width=2)
        feats = np.concatenate([mfcc, delta, delta2], axis=1)

        if self.apply_cmvn:
            mean = np.mean(feats, axis=0, keepdims=True)
            feats = feats - mean
            if self.apply_variance_norm:
                std = np.std(feats, axis=0, keepdims=True)
                feats = feats / np.maximum(std, 1e-6)

        if self.normalize_frames:
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats = feats / np.maximum(norms, 1e-8)

        return feats.astype(np.float32)
