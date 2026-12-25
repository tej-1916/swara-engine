"""16 kHz mono audio loading, validation, normalization, and energy VAD."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

TARGET_SAMPLE_RATE = 16000
MAX_DURATION_SECONDS = 30.0


class AudioValidationError(ValueError):
    """Raised when input audio is missing, corrupt, malformed, or out of bounds."""


def load_audio(path: Path | str, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Load an audio file, validate integrity, and return normalized 16 kHz mono float32."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise AudioValidationError(f"Audio file not found: {audio_path}")

    try:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    except Exception as exc:  # soundfile raises LibsndfileError / RuntimeError / ValueError
        raise AudioValidationError(f"Failed to decode audio file '{audio_path}': {exc}") from exc

    return preprocess_audio(data, sample_rate=int(sr), target_sr=target_sr)


def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    target_sr: int = TARGET_SAMPLE_RATE,
    *,
    peak_target: float = 0.95,
    max_duration_s: float = MAX_DURATION_SECONDS,
) -> np.ndarray:
    """Validate, mix down to mono, resample to 16 kHz, remove DC offset, and peak-normalize."""
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioValidationError(f"Sample rate must be a positive integer, got {sample_rate!r}")
    if target_sr <= 0:
        raise AudioValidationError(f"Target sample rate must be positive, got {target_sr!r}")

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        raise AudioValidationError("Audio array is empty")
    if arr.ndim == 2:
        # Handle both (samples, channels) and unexpected empty channels.
        if arr.shape[1] == 0:
            raise AudioValidationError("Audio array has zero channels")
        arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise AudioValidationError(f"Audio array must be 1D or 2D, got shape {arr.shape}")

    if not np.all(np.isfinite(arr)):
        raise AudioValidationError("Audio contains NaN or Inf values")

    duration_s = arr.shape[0] / float(sample_rate)
    if duration_s > max_duration_s:
        raise AudioValidationError(
            f"Audio duration {duration_s:.2f}s exceeds limit of {max_duration_s:.2f}s"
        )

    if sample_rate != target_sr:
        divisor = gcd(sample_rate, target_sr)
        up = target_sr // divisor
        down = sample_rate // divisor
        arr = resample_poly(arr, up, down).astype(np.float32, copy=False)

    # Remove DC offset.
    arr = (arr - np.mean(arr, dtype=np.float64)).astype(np.float32)

    peak = float(np.max(np.abs(arr)))
    if peak > 1e-7:
        arr = (arr * (peak_target / peak)).astype(np.float32)
    return arr


def _frame_rms(audio: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Compute per-frame RMS energy without dropping trailing partial frame."""
    if len(audio) < frame_len:
        padded = np.pad(audio, (0, frame_len - len(audio)))
        return np.array([float(np.sqrt(np.mean(padded * padded) + 1e-12))], dtype=np.float32)

    n_frames = 1 + (len(audio) - frame_len) // hop_len
    idx = (
        np.arange(frame_len, dtype=np.int64)[None, :]
        + np.arange(n_frames, dtype=np.int64)[:, None] * hop_len
    )
    frames = audio[idx]
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)


def _speech_band_signal(audio_16k: np.ndarray, sample_rate: int) -> np.ndarray:
    """Bandpass 250-3800 Hz for VAD so <200 Hz fan/hum rumble does not trigger speech."""
    if sample_rate < 8000 or len(audio_16k) < 32:
        return audio_16k
    high = min(3800.0, sample_rate * 0.45)
    sos = butter(4, [250.0, high], btype="bandpass", fs=sample_rate, output="sos")
    return sosfilt(sos, audio_16k).astype(np.float32)


def detect_speech_segments(
    audio_16k: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    relative_threshold_db: float = -16.0,
    absolute_rms_floor: float = 5e-4,
    min_speech_ms: float = 75.0,
    merge_gap_ms: float = 110.0,
    pad_ms: float = 15.0,
) -> list[tuple[int, int]]:
    """Return active speech sample intervals [(start, end), ...] using speech-band adaptive VAD."""
    arr = np.asarray(audio_16k, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise AudioValidationError("Expected non-empty finite 1D audio array for VAD")

    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    speech_sig = _speech_band_signal(arr, sample_rate)
    rms = _frame_rms(speech_sig, frame_len, hop_len)

    peak_rms = float(np.max(rms))
    if peak_rms < absolute_rms_floor:
        return []

    noise_floor = float(np.percentile(rms, 15))
    mod_ratio = peak_rms / max(noise_floor, 1e-8)

    # Low speech-band amplitude combined with flat modulation indicates room noise / hum only.
    if peak_rms < 0.09 and mod_ratio < 2.2:
        return []

    rel_thresh = peak_rms * (10.0 ** (relative_threshold_db / 20.0))
    if mod_ratio >= 3.5:
        adaptive_nf = min(noise_floor * 2.5, peak_rms * 0.5)
        threshold = max(absolute_rms_floor, adaptive_nf, rel_thresh)
    else:
        threshold = max(absolute_rms_floor, rel_thresh)

    active = rms >= threshold
    if not np.any(active):
        return []

    # Collect raw active spans in sample coordinates.
    raw_spans: list[tuple[int, int]] = []
    in_seg = False
    start_idx = 0
    for i, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            start_idx = i
        elif not flag and in_seg:
            in_seg = False
            raw_spans.append((start_idx * hop_len, min(len(arr), (i - 1) * hop_len + frame_len)))
    if in_seg:
        raw_spans.append(
            (start_idx * hop_len, min(len(arr), (len(active) - 1) * hop_len + frame_len))
        )

    # Merge spans separated by short gaps.
    merge_gap = int(round(sample_rate * merge_gap_ms / 1000.0))
    merged: list[tuple[int, int]] = []
    for s, e in raw_spans:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    # Drop tiny noise blips and add small boundary padding.
    min_len = int(round(sample_rate * min_speech_ms / 1000.0))
    pad = int(round(sample_rate * pad_ms / 1000.0))
    final: list[tuple[int, int]] = []
    for s, e in merged:
        if e - s < min_len:
            continue
        ps = max(0, s - pad)
        pe = min(len(arr), e + pad)
        if final and ps <= final[-1][1]:
            final[-1] = (final[-1][0], max(final[-1][1], pe))
        else:
            final.append((ps, pe))
    return final


def trim_silence_vad(
    audio_16k: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    **vad_kwargs: float,
) -> np.ndarray:
    """Trim leading and trailing silence; returns empty float32 array if no speech is detected."""
    segments = detect_speech_segments(audio_16k, sample_rate=sample_rate, **vad_kwargs)
    if not segments:
        return np.empty(0, dtype=np.float32)
    start = segments[0][0]
    end = segments[-1][1]
    return np.asarray(audio_16k[start:end], dtype=np.float32)
