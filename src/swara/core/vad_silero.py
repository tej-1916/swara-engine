"""Optional CPU-only Silero VAD adapter running directly on onnxruntime (MIT, ~2 MB)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from swara.core.audio import TARGET_SAMPLE_RATE, AudioValidationError


class SileroVADAdapter:
    """Thin onnxruntime wrapper for Silero VAD v5 (16 kHz mono, 512-sample windows)."""

    WINDOW_SAMPLES = 512
    CONTEXT_SAMPLES = 64

    def __init__(
        self,
        onnx_path: Path | str,
        *,
        threshold: float = 0.5,
        min_speech_ms: float = 80.0,
        merge_gap_ms: float = 120.0,
        pad_ms: float = 20.0,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Silero VAD ONNX model not found: {self.onnx_path}")
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.merge_gap_ms = merge_gap_ms
        self.pad_ms = pad_ms

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def frame_probabilities(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute per-512-sample speech probabilities in [0, 1]."""
        arr = np.asarray(audio_16k, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise AudioValidationError("Expected non-empty finite 1D 16 kHz audio array")

        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
        sr_tensor = np.array(TARGET_SAMPLE_RATE, dtype=np.int64)

        probs: list[float] = []
        n_total = arr.shape[0]
        for offset in range(0, n_total, self.WINDOW_SAMPLES):
            chunk = arr[offset : offset + self.WINDOW_SAMPLES]
            if chunk.shape[0] < self.WINDOW_SAMPLES:
                chunk = np.pad(chunk, (0, self.WINDOW_SAMPLES - chunk.shape[0]))
            inp = np.concatenate([context, chunk[None, :]], axis=1)
            out, state = self._session.run(None, {"input": inp, "state": state, "sr": sr_tensor})
            probs.append(float(out[0, 0]))
            context = inp[:, -self.CONTEXT_SAMPLES :]
        return np.asarray(probs, dtype=np.float32)

    def detect_speech_segments(self, audio_16k: np.ndarray) -> list[tuple[int, int]]:
        """Return active sample intervals [(start, end), ...] at 16 kHz."""
        probs = self.frame_probabilities(audio_16k)
        active = probs >= self.threshold
        if not np.any(active):
            return []

        n_samples = len(audio_16k)
        raw: list[tuple[int, int]] = []
        in_seg = False
        start_i = 0
        for i, flag in enumerate(active):
            if flag and not in_seg:
                in_seg = True
                start_i = i
            elif not flag and in_seg:
                in_seg = False
                raw.append((start_i * self.WINDOW_SAMPLES, min(n_samples, i * self.WINDOW_SAMPLES)))
        if in_seg:
            raw.append((start_i * self.WINDOW_SAMPLES, n_samples))

        merge_gap = int(round(TARGET_SAMPLE_RATE * self.merge_gap_ms / 1000.0))
        merged: list[tuple[int, int]] = []
        for s, e in raw:
            if merged and s - merged[-1][1] <= merge_gap:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        min_len = int(round(TARGET_SAMPLE_RATE * self.min_speech_ms / 1000.0))
        pad = int(round(TARGET_SAMPLE_RATE * self.pad_ms / 1000.0))
        final: list[tuple[int, int]] = []
        for s, e in merged:
            if e - s < min_len:
                continue
            ps = max(0, s - pad)
            pe = min(n_samples, e + pad)
            if final and ps <= final[-1][1]:
                final[-1] = (final[-1][0], max(final[-1][1], pe))
            else:
                final.append((ps, pe))
        return final
