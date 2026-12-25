#!/usr/bin/env python3
"""Download utter-project/mHuBERT-147 (weights only, NO 4.74 GB Faiss index) and export ONNX.

Exports a truncated HuBERT encoder returning intermediate layers 6..10 (or a single
selected layer for lean runtime deployment) using dynamic input/output sequence lengths
for CPU-only ONNX Runtime inference.

Provenance:
- Hugging Face repo : utter-project/mHuBERT-147
- License           : CC-BY-NC-SA-4.0 (research / non-commercial hackathon use)
- Fetched files     : config.json, preprocessor_config.json, model.safetensors (378 MB)
- Explicitly skipped: mhubert147_faiss.index (4.74 GB), checkpoint_best.pt, pytorch_model.bin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ID = "utter-project/mHuBERT-147"
ALLOW_PATTERNS = ("config.json", "preprocessor_config.json", "model.safetensors")
DEFAULT_LAYERS = (6, 7, 8, 9, 10)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_mhubert_onnx(
    output_dir: Path,
    *,
    layers: tuple[int, ...] = DEFAULT_LAYERS,
    revision: str | None = None,
    opset: int = 17,
    output_name: str = "mhubert147_layers.onnx",
    force_download: bool = False,
) -> dict[str, object]:
    """Download weights (safe subset) and export truncated HuBERT ONNX with parity check."""
    import onnxruntime as ort
    import torch
    from huggingface_hub import snapshot_download
    from transformers import HubertConfig, HubertModel

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "hf_raw"
    t0 = time.perf_counter()

    print(f"Fetching {REPO_ID} ({', '.join(ALLOW_PATTERNS)}) -> {raw_dir}")
    snapshot_download(
        repo_id=REPO_ID,
        revision=revision,
        local_dir=str(raw_dir),
        allow_patterns=list(ALLOW_PATTERNS),
        force_download=force_download,
    )
    safetensors_path = raw_dir / "model.safetensors"
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Expected weights not found at {safetensors_path}")

    max_layer = max(layers)
    min_layer = min(layers)
    if min_layer < 1 or max_layer > 12:
        raise ValueError(f"Layers must lie in [1, 12], got {layers}")

    config = HubertConfig.from_pretrained(str(raw_dir))
    config.output_hidden_states = True
    print(f"Loading HubertModel (CPU, FP32) and truncating layers > {max_layer}...")
    full_model = HubertModel.from_pretrained(str(raw_dir), config=config)
    full_model.eval()
    # Prune unused upper transformer layers to cut RAM, disk, and CPU FLOPs.
    full_model.encoder.layers = full_model.encoder.layers[:max_layer]

    class _MultiLayerHubert(torch.nn.Module):
        def __init__(self, backbone: HubertModel, selected: tuple[int, ...]) -> None:
            super().__init__()
            self.backbone = backbone
            self.selected = selected

        def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
            out = self.backbone(input_values=input_values, output_hidden_states=True)
            # hidden_states[0] is CNN feature projection; hidden_states[L] is layer L output.
            return tuple(out.hidden_states[layer] for layer in self.selected)

    wrapper = _MultiLayerHubert(full_model, layers)
    wrapper.eval()

    onnx_path = output_dir / output_name
    dummy_wav = torch.randn(1, 16000, dtype=torch.float32)
    out_names = [f"layer_{i}" for i in layers]
    dynamic_axes: dict[str, dict[int, str]] = {"input_values": {0: "batch", 1: "samples"}}
    for name in out_names:
        dynamic_axes[name] = {0: "batch", 1: "frames"}

    print(f"Exporting ONNX (opset={opset}, layers={layers}) -> {onnx_path}")
    with torch.no_grad():
        torch_outs = wrapper(dummy_wav)
        torch.onnx.export(
            wrapper,
            (dummy_wav,),
            str(onnx_path),
            input_names=["input_values"],
            output_names=out_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    # Verify numerical parity & dynamic length (0.6 s and 1.8 s) on ONNX Runtime CPU.
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    ort_outs = sess.run(out_names, {"input_values": dummy_wav.numpy()})
    max_diffs: dict[str, float] = {}
    for name, t_out, o_out in zip(out_names, torch_outs, ort_outs, strict=True):
        diff = float(np.max(np.abs(t_out.numpy() - o_out)))
        max_diffs[name] = diff
        if diff > 1e-3:
            raise RuntimeError(f"ONNX parity check failed on {name}: max_abs_diff={diff:.6f}")

    # Verify variable-length audio shapes (0.6 s -> ~29 frames, 1.8 s -> ~89 frames).
    dyn_shapes: dict[str, list[int]] = {}
    for n_samples in (9600, 28800):
        probe = np.random.default_rng(0).normal(0, 0.2, (1, n_samples)).astype(np.float32)
        res = sess.run([out_names[0]], {"input_values": probe})[0]
        dyn_shapes[str(n_samples)] = list(res.shape)

    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    elapsed_s = time.perf_counter() - t0
    meta = {
        "repo_id": REPO_ID,
        "license": "cc-by-nc-sa-4.0",
        "revision": revision,
        "onnx_file": onnx_path.name,
        "onnx_size_mb": round(size_mb, 2),
        "onnx_sha256": _sha256_file(onnx_path),
        "layers": list(layers),
        "feature_dim": 768,
        "frame_rate_hz": 50.0,
        "opset": opset,
        "parity_max_abs_diff": max_diffs,
        "dynamic_shape_check": dyn_shapes,
        "export_elapsed_s": round(elapsed_s, 2),
    }
    meta_path = output_dir / f"{onnx_path.stem}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Export OK: {onnx_path.name} ({size_mb:.1f} MB) | "
        f"max_diff={max(max_diffs.values()):.2e} | dyn={dyn_shapes} | {elapsed_s:.1f}s"
    )
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export truncated mHuBERT-147 ONNX model (CPU).")
    parser.add_argument("--output-dir", default="models/mhubert147")
    parser.add_argument("--layers", nargs="+", type=int, default=list(DEFAULT_LAYERS))
    parser.add_argument("--output-name", default="mhubert147_layers.onnx")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        meta = export_mhubert_onnx(
            Path(args.output_dir),
            layers=tuple(sorted(set(args.layers))),
            revision=args.revision,
            opset=args.opset,
            output_name=args.output_name,
            force_download=args.force_download,
        )
        print(json.dumps(meta, indent=2))
        return 0
    except Exception as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
