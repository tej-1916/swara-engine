#!/usr/bin/env python3
"""Phase 02 dev-only layer ablation (6..10) & comparative benchmark (no paid API calls).

Compares on the cached Sarvam synthetic dataset (STRICTLY separated from human speech):
1. MFCC-DTW baseline (36-dim c1..c12 CMN, Phase 01R-FIX)
2. Neural Pooled-Prototype baseline (frozen mHuBERT-147, utterance pooling + pause split)
3. Neural Connected-Word DTW (frozen mHuBERT-147, optimal dev layer + centering + optional PCA)

Zero held-out ``split == "eval"`` clips touch layer selection, mean centering, or PCA fitting.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psutil

from swara.core.audio import TARGET_SAMPLE_RATE, detect_speech_segments, load_audio
from swara.core.baselines import PooledPrototypeEngine
from swara.core.calibration import FeatureCalibrator
from swara.core.decoder import DecoderConfig, _symmetric_dtw_similarity, _temporal_pyramid_pool
from swara.core.encoder_ssl import OnnxSSLExtractor
from swara.core.engine import RecognitionOutcome, SwaraEngine
from swara.core.features import FeatureExtractor, MFCCExtractor


def _extract_trimmed(audio_path: str) -> np.ndarray:
    audio = load_audio(audio_path)
    segs = detect_speech_segments(audio, sample_rate=TARGET_SAMPLE_RATE)
    if not segs:
        return audio
    return audio[segs[0][0] : segs[-1][1]]


def _grade(sample: dict[str, object], outcome: RecognitionOutcome) -> dict[str, object]:
    decoded = [t.label for t in outcome.tokens]
    exp_tok = sample["expected_tokens"]
    exp_act = sample["expected_actions"]
    exp_acc = bool(sample["expect_accepted"])

    if exp_tok is None:
        token_ok = (not outcome.accepted) and any(t.is_unknown for t in outcome.tokens)
    else:
        token_ok = decoded == exp_tok

    if exp_act is None:
        exec_ok = (not outcome.accepted) and outcome.actions == [] and outcome.execution is None
    else:
        exec_ok = outcome.accepted and outcome.actions == exp_act

    passed = token_ok and exec_ok and (outcome.accepted == exp_acc)
    return {
        "sample_id": sample["sample_id"],
        "language_code": sample["language_code"],
        "category": sample["category"],
        "expected_tokens": exp_tok,
        "decoded_tokens": decoded,
        "expected_actions": exp_act,
        "actual_actions": outcome.actions,
        "accepted": outcome.accepted,
        "expect_accepted": exp_acc,
        "reject_reason": outcome.reject_reason,
        "overall_confidence": outcome.overall_confidence,
        "latency_ms": outcome.total_latency_ms,
        "token_match": token_ok,
        "exec_match": exec_ok,
        "passed": passed,
        "min_margin": min((t.margin for t in outcome.tokens), default=0.0),
    }


def _aggregate(records: list[dict[str, object]]) -> dict[str, object]:
    total = len(records)
    known = [r for r in records if r["category"] in ("isolated_action", "isolated_modifier")]
    comp = [
        r
        for r in records
        if r["category"] in ("continuous_combo", "paused_combo", "reversed_combo")
    ]
    unk = [r for r in records if r["category"] in ("unknown_word", "hybrid_known_unknown")]
    lats = [float(r["latency_ms"]) for r in records]
    return {
        "n": total,
        "overall_accuracy": (sum(1 for r in records if r["passed"]) / total) if total else 0.0,
        "known_word_accuracy": (
            (sum(1 for r in known if r["token_match"]) / len(known)) if known else 0.0
        ),
        "composition_accuracy": (
            (sum(1 for r in comp if r["exec_match"]) / len(comp)) if comp else 0.0
        ),
        "unknown_rejection": (
            (sum(1 for r in unk if not r["accepted"]) / len(unk)) if unk else 0.0
        ),
        "mean_margin": float(np.mean([float(r["min_margin"]) for r in known])) if known else 0.0,
        "latency_ms_p50": float(np.percentile(lats, 50)) if lats else 0.0,
        "latency_ms_p95": float(np.percentile(lats, 95)) if lats else 0.0,
        "latency_ms_max": float(np.max(lats)) if lats else 0.0,
    }


def _dev_calibrate_thresholds(
    raw_by_sample: dict[str, np.ndarray],
    cal: FeatureCalibrator | None,
    non_eval: list[dict[str, object]],
    languages: list[str],
    base_cfg: DecoderConfig,
) -> tuple[DecoderConfig, dict[str, float]]:
    """Derive accept_threshold & unk_frame_score strictly from non-eval (enroll+dev) clips."""
    same_comb: list[float] = []
    diff_comb: list[float] = []
    unk_comb: list[float] = []
    unk_dtw: list[float] = []

    def _xform(sid: str) -> np.ndarray:
        seq = raw_by_sample[sid]
        if cal is not None:
            return cal.transform(seq)
        norms = np.linalg.norm(seq, axis=1, keepdims=True)
        return (seq / np.maximum(norms, 1e-8)).astype(np.float32)

    def _scores(s1: dict[str, object], s2: dict[str, object]) -> tuple[float, float]:
        a = _xform(str(s1["sample_id"]))
        b = _xform(str(s2["sample_id"]))
        d = _symmetric_dtw_similarity(np.clip(a @ b.T, -1.0, 1.0))
        p = float(np.dot(_temporal_pyramid_pool(a), _temporal_pyramid_pool(b)))
        return base_cfg.dtw_weight * d + (1.0 - base_cfg.dtw_weight) * p, d

    for lang in languages:
        ea = [
            s for s in non_eval if s["language_code"] == lang and s["category"] == "enroll_action"
        ]
        em = [
            s for s in non_eval if s["language_code"] == lang and s["category"] == "enroll_modifier"
        ]
        da = [s for s in non_eval if s["language_code"] == lang and s["category"] == "dev_action"]
        dm = [s for s in non_eval if s["language_code"] == lang and s["category"] == "dev_modifier"]
        du = [s for s in non_eval if s["language_code"] == lang and s["category"] == "dev_unknown"]
        for d in da:
            same_comb.append(max(_scores(d, e)[0] for e in ea))
            diff_comb.append(max(_scores(d, e)[0] for e in em))
        for d in dm:
            same_comb.append(max(_scores(d, e)[0] for e in em))
            diff_comb.append(max(_scores(d, e)[0] for e in ea))
        for d in du:
            pairs = [_scores(d, e) for e in (ea + em)]
            unk_comb.append(max(c for c, _ in pairs))
            unk_dtw.append(max(dt for _, dt in pairs))

    mean_same = float(np.mean(same_comb))
    mean_diff = float(np.mean(diff_comb))
    mean_unk_c = float(np.mean(unk_comb))
    mean_unk_d = float(np.mean(unk_dtw))
    # Principled midpoint between mean same-word and mean hard-negative / unknown score.
    accept_thr = round(0.5 * (mean_same + max(mean_diff, mean_unk_c)), 3)
    unk_thr = round(max(-0.99, min(0.99, mean_unk_d)), 3)
    cfg = base_cfg.model_copy(
        update={
            "accept_threshold": max(-0.99, min(0.99, accept_thr)),
            "unk_frame_score": unk_thr,
        }
    )
    stats = {
        "mean_same_comb": round(mean_same, 4),
        "mean_diff_comb": round(mean_diff, 4),
        "mean_unk_comb": round(mean_unk_c, 4),
        "mean_unk_dtw": round(mean_unk_d, 4),
        "separation_gap_comb": round(mean_same - max(mean_diff, mean_unk_c), 4),
        "accept_threshold": cfg.accept_threshold,
        "unk_frame_score": cfg.unk_frame_score,
    }
    return cfg, stats


def _measure_single_session_rss(onnx_path: Path, layer: int, threads: int) -> dict[str, float]:
    """Measure true single-session cold start & Linux peak RSS HWM in a clean subprocess."""
    probe_code = f"""
import json, resource, tempfile
from pathlib import Path
import psutil
from swara.core.encoder_ssl import OnnxSSLExtractor
from swara.core.engine import SwaraEngine
from swara.core.decoder import DecoderConfig

proc = psutil.Process()
rss_base = proc.memory_info().rss / (1024**2)
ext = OnnxSSLExtractor(
    {str(onnx_path)!r}, layer={layer}, calibrator=None, intra_op_threads={threads}
)
rss_load = proc.memory_info().rss / (1024**2)
manifest = json.loads(Path("data/sarvam_eval_v1/manifest.json").read_text())
enr = [
    s for s in manifest["samples"]
    if s["language_code"] == "en-IN"
    and s["split"] == "enroll"
    and s["category"] != "enroll_confusable"
]
ev = [
    s for s in manifest["samples"]
    if s["language_code"] == "en-IN"
    and s["split"] == "eval"
    and s["category"] != "confusable_query"
]
with tempfile.TemporaryDirectory() as td:
    eng = SwaraEngine(store_dir=td, extractor=ext, decoder_config=DecoderConfig())
    by_lbl = {{}}
    for s in enr:
        by_lbl.setdefault(s["label"], []).append(s)
    for lbl, grp in by_lbl.items():
        f = grp[0]
        eng.teach_files(
            label=lbl,
            semantic_role=f["semantic_role"],
            action=f["action"],
            repeat=f["repeat"],
            attachment=f["attachment"] or "nearest",
            wav_paths=[g["wav_path"] for g in grp[:3]],
        )
    for s in ev:
        eng.recognize_file(s["wav_path"], execute=True)
rss_after = proc.memory_info().rss / (1024**2)
hwm_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
out = {{
    "baseline_rss_mb": round(rss_base, 2),
    "after_load_rss_mb": round(rss_load, 2),
    "after_eval_rss_mb": round(rss_after, 2),
    "peak_hwm_mb": round(hwm_mb, 2),
    "cold_start_ms": round(ext.cold_start_ms, 2),
}}
print(json.dumps(out))
"""
    res = subprocess.run(
        [sys.executable, "-c", probe_code], capture_output=True, text=True, check=True
    )
    return json.loads(res.stdout.strip())


def run_dev_layer_ablation(
    ssl_extractor: OnnxSSLExtractor,
    samples: list[dict[str, object]],
    languages: list[str],
    layers: list[int],
) -> tuple[
    int,
    dict[str, dict[str, float]],
    dict[int, FeatureCalibrator],
    dict[int, dict[str, np.ndarray]],
]:
    """Select best layer strictly on non-eval (enroll + dev) splits via separation gap."""
    # IMPORTANT: Held-out split == "eval" is NEVER accessed here.
    non_eval = [s for s in samples if s["split"] in ("enroll", "dev")]
    raw_by_layer: dict[int, dict[str, np.ndarray]] = {layer: {} for layer in layers}
    for s in non_eval:
        wav = _extract_trimmed(str(s["wav_path"]))
        layer_map = ssl_extractor.extract_all_layers(wav)
        sid = str(s["sample_id"])
        for layer in layers:
            raw_by_layer[layer][sid] = layer_map[f"layer_{layer}"]

    metrics_by_layer: dict[str, dict[str, float]] = {}
    calibrators: dict[int, FeatureCalibrator] = {}
    best_layer = layers[0]
    best_gap = -1e9

    for layer in layers:
        # Fit background centering strictly on non-eval frames.
        seqs = list(raw_by_layer[layer].values())
        cal = FeatureCalibrator.fit(seqs, center=True, pca_dim=None, normalize_frames=True)
        calibrators[layer] = cal

        same_scores: list[float] = []
        diff_scores: list[float] = []
        unk_scores: list[float] = []

        for lang in languages:
            enr_act = [
                s
                for s in non_eval
                if s["language_code"] == lang and s["category"] == "enroll_action"
            ]
            enr_mod = [
                s
                for s in non_eval
                if s["language_code"] == lang and s["category"] == "enroll_modifier"
            ]
            dev_act = [
                s for s in non_eval if s["language_code"] == lang and s["category"] == "dev_action"
            ]
            dev_mod = [
                s
                for s in non_eval
                if s["language_code"] == lang and s["category"] == "dev_modifier"
            ]
            dev_unk = [
                s for s in non_eval if s["language_code"] == lang and s["category"] == "dev_unknown"
            ]

            def _sim(
                s1: dict[str, object],
                s2: dict[str, object],
                *,
                _cal: FeatureCalibrator = cal,
                _layer: int = layer,
            ) -> float:
                a = _cal.transform(raw_by_layer[_layer][str(s1["sample_id"])])
                b = _cal.transform(raw_by_layer[_layer][str(s2["sample_id"])])
                return _symmetric_dtw_similarity(np.clip(a @ b.T, -1.0, 1.0))

            for d in dev_act:
                same_scores.append(max(_sim(d, e) for e in enr_act))
                diff_scores.append(max(_sim(d, e) for e in enr_mod))
            for d in dev_mod:
                same_scores.append(max(_sim(d, e) for e in enr_mod))
                diff_scores.append(max(_sim(d, e) for e in enr_act))
            for d in dev_unk:
                unk_scores.append(max(_sim(d, e) for e in (enr_act + enr_mod)))

        mean_same = float(np.mean(same_scores))
        mean_diff = float(np.mean(diff_scores))
        mean_unk = float(np.mean(unk_scores))
        sep_gap = mean_same - max(mean_diff, mean_unk)
        metrics_by_layer[f"layer_{layer}"] = {
            "mean_same_word_dtw": round(mean_same, 4),
            "mean_diff_word_dtw": round(mean_diff, 4),
            "mean_unknown_dtw": round(mean_unk, 4),
            "separation_gap": round(sep_gap, 4),
        }
        if sep_gap > best_gap:
            best_gap = sep_gap
            best_layer = layer

    return best_layer, metrics_by_layer, calibrators, raw_by_layer


def _eval_system(
    *,
    system_name: str,
    extractor: FeatureExtractor,
    pooled_only: bool,
    samples: list[dict[str, object]],
    languages: list[str],
    cfg: DecoderConfig,
) -> dict[str, object]:
    conditions: dict[str, dict[str, object]] = {}
    for shots, include_conf, cond_name in [
        (1, False, "1shot_base"),
        (3, False, "3shot_base"),
        (3, True, "3shot_with_confusable"),
    ]:
        records: list[dict[str, object]] = []
        by_lang: dict[str, dict[str, object]] = {}
        for lang in languages:
            enr = [s for s in samples if s["language_code"] == lang and s["split"] == "enroll"]
            ev = [
                s
                for s in samples
                if s["language_code"] == lang
                and s["split"] == "eval"
                and (include_conf or s["category"] != "confusable_query")
            ]
            by_label: dict[str, list[dict[str, object]]] = {}
            for s in enr:
                if not include_conf and s["category"] == "enroll_confusable":
                    continue
                by_label.setdefault(str(s["label"]), []).append(s)

            with tempfile.TemporaryDirectory(prefix=f"swara_p2_{system_name}_") as td:
                engine: SwaraEngine | PooledPrototypeEngine = (
                    PooledPrototypeEngine(Path(td), extractor, decoder_config=cfg)
                    if pooled_only
                    else SwaraEngine(store_dir=Path(td), extractor=extractor, decoder_config=cfg)
                )
                for lbl, group in by_label.items():
                    first = group[0]
                    wavs = [str(g["wav_path"]) for g in group[:shots]]
                    engine.teach_files(
                        label=lbl,
                        semantic_role=str(first["semantic_role"]),  # type: ignore[arg-type]
                        action=first["action"],  # type: ignore[arg-type]
                        repeat=first["repeat"],  # type: ignore[arg-type]
                        attachment=str(first["attachment"] or "nearest"),  # type: ignore[arg-type]
                        wav_paths=wavs,
                    )
                lang_recs: list[dict[str, object]] = []
                for s in ev:
                    engine.executor.reset()
                    out = engine.recognize_file(str(s["wav_path"]), execute=True)
                    rec = _grade(s, out)
                    rec["condition"] = cond_name
                    lang_recs.append(rec)
                records.extend(lang_recs)
                by_lang[lang] = _aggregate(lang_recs)

        conditions[cond_name] = {
            "overall": _aggregate(records),
            "by_language": by_lang,
            "records": records,
        }

    base_ov = conditions["3shot_base"]["overall"]
    conf_ov = conditions["3shot_with_confusable"]["overall"]
    return {
        "system": system_name,
        "extractor_name": extractor.name,
        "conditions": conditions,
        "vocabulary_interference_3shot": {
            "known_word_accuracy_delta": (
                float(conf_ov["known_word_accuracy"]) - float(base_ov["known_word_accuracy"])
            ),
            "mean_margin_delta": float(conf_ov["mean_margin"]) - float(base_ov["mean_margin"]),
            "composition_accuracy_delta": (
                float(conf_ov["composition_accuracy"]) - float(base_ov["composition_accuracy"])
            ),
        },
    }


def _render_md(report: dict[str, object]) -> str:
    lines = [
        "# SWARA — Phase 02 Comparative Speech Benchmark (Synthetic Sarvam TTS)",
        "",
        f"> **Speech Type:** `{report['speech_type']}` — **NOT real human speech.**  ",
        f"> **Model:** `{report['onnx_model']}` (`{report['onnx_size_mb']} MB`, "
        f"cold start `{report['cold_start_ms']:.1f} ms`)  ",
        f"> **Selected Layer (dev-only):** `layer_{report['selected_layer']}` | "
        f"**Single-Session Peak RSS:** `{report['single_session_peak_rss_mb']:.1f} MB` "
        f"(benchmark proc RSS: `{report['benchmark_proc_rss_mb']:.1f} MB`)",
        "",
        "## Dev-Only Layer Ablation (Enroll + Dev Splits — Zero Eval Leakage)",
        "",
        "| Layer | Mean Same-Word DTW | Mean Diff-Word DTW | Mean Unknown DTW | Separation Gap |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for lk, lv in report["dev_layer_ablation"].items():  # type: ignore[union-attr]
        lines.append(
            f"| `{lk}` | {lv['mean_same_word_dtw']:.4f} | {lv['mean_diff_word_dtw']:.4f} | "
            f"{lv['mean_unknown_dtw']:.4f} | **{lv['separation_gap']:.4f}** |"
        )
    lines.extend(
        [
            "",
            "## System Comparison (Held-Out `eval` Split Only)",
            "",
            "| System | Cond | Overall | Known | Comp | Unk Rej | Margin | P50 / P95 (ms) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sys_data in report["systems"]:  # type: ignore[union-attr]
        sname = sys_data["system"]
        for cname in ("1shot_base", "3shot_base", "3shot_with_confusable"):
            ov = sys_data["conditions"][cname]["overall"]
            lines.append(
                f"| `{sname}` | `{cname}` | {ov['overall_accuracy'] * 100:.1f}% | "
                f"{ov['known_word_accuracy'] * 100:.1f}% | "
                f"{ov['composition_accuracy'] * 100:.1f}% | "
                f"{ov['unknown_rejection'] * 100:.1f}% | {ov['mean_margin']:.3f} | "
                f"{ov['latency_ms_p50']:.1f} / {ov['latency_ms_p95']:.1f} |"
            )
    lines.extend(["", "## Vocabulary Interference (3-shot base -> +confusable)", ""])
    for sys_data in report["systems"]:  # type: ignore[union-attr]
        inter = sys_data["vocabulary_interference_3shot"]
        lines.append(
            f"- `{sys_data['system']}`: known `{inter['known_word_accuracy_delta'] * 100:+.1f}%`, "
            f"comp `{inter['composition_accuracy_delta'] * 100:+.1f}%`, "
            f"margin `{inter['mean_margin_delta']:+.3f}`"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 02 comparative benchmark.")
    parser.add_argument("--manifest", default="data/sarvam_eval_v1/manifest.json")
    parser.add_argument("--onnx", default="models/mhubert147/mhubert147_layers.onnx")
    parser.add_argument("--layers", nargs="+", type=int, default=[6, 7, 8, 9, 10])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-json", default="benchmarks/results/phase02_comparison.json")
    parser.add_argument("--output-md", default="benchmarks/results/phase02_comparison.md")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    onnx_path = Path(args.onnx)
    if not manifest_path.is_file() or not onnx_path.is_file():
        print("Error: manifest or ONNX model missing.", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    languages = manifest["languages"]
    if set(manifest["enroll_speakers"]) & set(manifest["eval_speakers"]):
        raise ValueError("Data leakage: enroll and eval speakers overlap!")

    non_eval = [s for s in samples if s["split"] in ("enroll", "dev")]
    probe_ssl = OnnxSSLExtractor(
        onnx_path, layer=args.layers[0], normalize_frames=False, intra_op_threads=args.threads
    )
    best_layer, layer_metrics, calibrators, raw_by_layer = run_dev_layer_ablation(
        probe_ssl, samples, languages, args.layers
    )
    # Release multi-layer probe session before loading single-layer evaluation session.
    del probe_ssl
    gc.collect()

    cal_cent = calibrators[best_layer]
    cal_path = onnx_path.parent / f"cal_layer{best_layer}_dev.npz"
    cal_cent.save(cal_path)

    best_raw = raw_by_layer[best_layer]
    cal_pca = FeatureCalibrator.fit(
        list(best_raw.values()), center=True, pca_dim=128, normalize_frames=True
    )
    cal_pca_path = onnx_path.parent / f"cal_layer{best_layer}_pca128_dev.npz"
    cal_pca.save(cal_pca_path)

    default_cfg = DecoderConfig()
    devcal_raw_cfg, devcal_raw_stats = _dev_calibrate_thresholds(
        best_raw, None, non_eval, languages, default_cfg
    )
    devcal_cent_cfg, devcal_cent_stats = _dev_calibrate_thresholds(
        best_raw, cal_cent, non_eval, languages, default_cfg
    )
    devcal_pca_cfg, devcal_pca_stats = _dev_calibrate_thresholds(
        best_raw, cal_pca, non_eval, languages, default_cfg
    )

    # Evaluate systems with at most ONE live ONNX session loaded at a time.
    systems: list[dict[str, object]] = []
    mfcc_ext = MFCCExtractor()
    systems.append(
        _eval_system(
            system_name="mfcc_dtw",
            extractor=mfcc_ext,
            pooled_only=False,
            samples=samples,
            languages=languages,
            cfg=default_cfg,
        )
    )

    ssl_raw = OnnxSSLExtractor(
        onnx_path, layer=best_layer, calibrator=None, intra_op_threads=args.threads
    )
    systems.append(
        _eval_system(
            system_name="ssl_dtw_raw",
            extractor=ssl_raw,
            pooled_only=False,
            samples=samples,
            languages=languages,
            cfg=default_cfg,
        )
    )
    systems.append(
        _eval_system(
            system_name="ssl_dtw_raw_devcal",
            extractor=ssl_raw,
            pooled_only=False,
            samples=samples,
            languages=languages,
            cfg=devcal_raw_cfg,
        )
    )
    del ssl_raw
    gc.collect()

    ssl_centered = OnnxSSLExtractor(
        onnx_path, layer=best_layer, calibrator=cal_cent, intra_op_threads=args.threads
    )
    cold_start_ms = ssl_centered.cold_start_ms
    systems.append(
        _eval_system(
            system_name="ssl_pooled_proto",
            extractor=ssl_centered,
            pooled_only=True,
            samples=samples,
            languages=languages,
            cfg=default_cfg,
        )
    )
    systems.append(
        _eval_system(
            system_name="ssl_pooled_proto_devcal",
            extractor=ssl_centered,
            pooled_only=True,
            samples=samples,
            languages=languages,
            cfg=devcal_cent_cfg,
        )
    )
    systems.append(
        _eval_system(
            system_name="ssl_dtw_centered",
            extractor=ssl_centered,
            pooled_only=False,
            samples=samples,
            languages=languages,
            cfg=default_cfg,
        )
    )
    systems.append(
        _eval_system(
            system_name="ssl_dtw_centered_devcal",
            extractor=ssl_centered,
            pooled_only=False,
            samples=samples,
            languages=languages,
            cfg=devcal_cent_cfg,
        )
    )
    del ssl_centered
    gc.collect()

    ssl_pca = OnnxSSLExtractor(
        onnx_path, layer=best_layer, calibrator=cal_pca, intra_op_threads=args.threads
    )
    systems.append(
        _eval_system(
            system_name="ssl_dtw_pca128_devcal",
            extractor=ssl_pca,
            pooled_only=False,
            samples=samples,
            languages=languages,
            cfg=devcal_pca_cfg,
        )
    )
    del ssl_pca
    gc.collect()

    bench_rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    isolated_mem = _measure_single_session_rss(onnx_path, best_layer, args.threads)

    report: dict[str, object] = {
        "schema_version": "1.1",
        "phase": "02",
        "speech_type": "synthetic_sarvam_bulbul_v4_flash",
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "dev_split_limitation": (
            "Existing manifest dev split contains only 9 clips (3/lang) and shares speaker "
            "'simran_en_customer' with eval; layer selection, centering, PCA, and devcal "
            "thresholds used enroll+dev only (zero eval clips). Independent larger dev corpus "
            "recommended for Phase 03."
        ),
        "onnx_model": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
        "cold_start_ms": round(cold_start_ms, 2),
        "single_session_memory": isolated_mem,
        "single_session_peak_rss_mb": isolated_mem["peak_hwm_mb"],
        "benchmark_proc_rss_mb": round(bench_rss_mb, 2),
        "selected_layer": best_layer,
        "calibrator_path": str(cal_path),
        "calibrator_pca128_path": str(cal_pca_path),
        "decoder_config": default_cfg.model_dump(),
        "dev_calibration": {
            "raw": devcal_raw_stats,
            "centered": devcal_cent_stats,
            "pca128": devcal_pca_stats,
        },
        "dev_layer_ablation": layer_metrics,
        "systems": systems,
    }

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(_render_md(report), encoding="utf-8")
    print(_render_md(report))
    print(f"Saved: {out_json} | {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
