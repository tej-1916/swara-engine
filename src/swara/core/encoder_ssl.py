"""Frozen ONNX Runtime SSL speech encoder implementing FeatureExtractor (CPU-only)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from swara.core.calibration import FeatureCalibrator


def _waveform_unit_norm(audio_16k: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance waveform norm matching Wav2Vec2/HuBERT feature extractor."""
    arr = np.asarray(audio_16k, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Expected non-empty finite 1D audio array")
    # Pad ultra-short inputs slightly so 7-layer CNN receptive field always emits >=1 frame.
    if arr.shape[0] < 480:
        arr = np.pad(arr, (0, 480 - arr.shape[0]))
    mean = float(np.mean(arr, dtype=np.float64))
    centered = arr - mean
    std = float(np.sqrt(np.mean(centered * centered, dtype=np.float64) + 1e-7))
    return (centered / std).astype(np.float32)


class OnnxSSLExtractor:
    """Swappable CPU-only ONNX speech encoder extracting dynamic-length 50 Hz embeddings."""

    def __init__(
        self,
        onnx_path: Path | str,
        *,
        layer: int = 8,
        output_name: str | None = None,
        model_tag: str = "mhubert147",
        calibrator: FeatureCalibrator | None = None,
        normalize_frames: bool = True,
        intra_op_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        self.layer = int(layer)
        self.output_name = output_name or f"layer_{self.layer}"
        self.calibrator = calibrator
        self.normalize_frames = normalize_frames
        self.frame_rate_hz = 50.0

        t0 = time.perf_counter()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = max(1, int(intra_op_threads))
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.cold_start_ms = (time.perf_counter() - t0) * 1000.0

        self._input_name = self._session.get_inputs()[0].name
        available = [out.name for out in self._session.get_outputs()]
        if self.output_name not in available:
            if len(available) == 1:
                self.output_name = available[0]
            else:
                raise ValueError(
                    f"Output '{self.output_name}' not found in ONNX graph; available={available}"
                )

        # Infer output feature dimension cleanly from metadata.
        out_meta = next(o for o in self._session.get_outputs() if o.name == self.output_name)
        raw_dim = out_meta.shape[-1] if out_meta.shape else 768
        inferred_dim = int(raw_dim) if isinstance(raw_dim, int) else 768
        self.raw_feature_dim = inferred_dim
        self.feature_dim = (
            calibrator.output_dim
            if (calibrator is not None and calibrator.output_dim is not None)
            else inferred_dim
        )
        cal_tag = calibrator.tag if calibrator is not None else "raw"
        self.name = f"{model_tag}-l{self.layer}-{cal_tag}-{self.feature_dim}"

    def extract_raw(self, audio_16k: np.ndarray) -> np.ndarray:
        """Return uncalibrated [T, raw_D] float32 hidden states for selected layer."""
        norm_wav = _waveform_unit_norm(audio_16k)
        inp = norm_wav[None, :]
        out = self._session.run([self.output_name], {self._input_name: inp})[0]
        if out.ndim != 3 or out.shape[0] != 1 or out.shape[1] == 0:
            raise RuntimeError(f"Unexpected ONNX encoder output shape: {out.shape}")
        return out[0].astype(np.float32)

    def extract_all_layers(self, audio_16k: np.ndarray) -> dict[str, np.ndarray]:
        """Extract all exported layer outputs in one CPU forward pass (for dev ablation)."""
        norm_wav = _waveform_unit_norm(audio_16k)
        out_names = [o.name for o in self._session.get_outputs()]
        outs = self._session.run(out_names, {self._input_name: norm_wav[None, :]})
        return {name: mat[0].astype(np.float32) for name, mat in zip(out_names, outs, strict=True)}

    def extract(self, audio_16k: np.ndarray) -> np.ndarray:
        """Extract calibrated, optionally L2-normalized [T, D] float32 embeddings."""
        feats = self.extract_raw(audio_16k)
        if self.calibrator is not None:
            return self.calibrator.transform(feats)
        if self.normalize_frames:
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats = feats / np.maximum(norms, 1e-8)
        return feats.astype(np.float32)
