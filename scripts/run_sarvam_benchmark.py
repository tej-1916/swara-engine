#!/usr/bin/env python3
"""Reproducible automated SWARA benchmark runner over a Sarvam synthetic dataset manifest.

IMPORTANT:
- Evaluates held-out ``split == "eval"`` ONLY (never mixes ``dev`` into reported scores).
- Results are STRICTLY labeled ``speech_type: synthetic_sarvam_bulbul_v4_flash`` and
  MUST NEVER be merged with real human speech benchmarks.
- Thresholds stay frozen at default ``DecoderConfig()`` — never tuned on eval clips.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from swara.core.decoder import DecoderConfig
from swara.core.engine import RecognitionOutcome, SwaraEngine
from swara.core.features import MFCCExtractor


def _grade_eval_sample(sample: dict[str, object], outcome: RecognitionOutcome) -> dict[str, object]:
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
        "speaker": sample["speaker"],
        "pace": sample["pace"],
        "expected_tokens": exp_tok,
        "decoded_tokens": decoded,
        "expected_actions": exp_act,
        "actual_actions": outcome.actions,
        "accepted": outcome.accepted,
        "expect_accepted": exp_acc,
        "reject_reason": outcome.reject_reason,
        "overall_confidence": outcome.overall_confidence,
        "ast_repr": outcome.ast_repr,
        "latency_ms": outcome.total_latency_ms,
        "token_match": token_ok,
        "exec_match": exec_ok,
        "passed": passed,
        "min_margin": min((t.margin for t in outcome.tokens), default=0.0),
    }


def _enroll_language(
    engine: SwaraEngine,
    enroll_samples: list[dict[str, object]],
    *,
    shots: int,
    include_confusable: bool,
) -> None:
    by_label: dict[str, list[dict[str, object]]] = {}
    for s in enroll_samples:
        if not include_confusable and s["category"] == "enroll_confusable":
            continue
        by_label.setdefault(str(s["label"]), []).append(s)

    for label, group in by_label.items():
        first = group[0]
        k = min(shots, len(group))
        wavs = [str(g["wav_path"]) for g in group[:k]]
        engine.teach_files(
            label=label,
            semantic_role=str(first["semantic_role"]),  # type: ignore[arg-type]
            action=first["action"],  # type: ignore[arg-type]
            repeat=first["repeat"],  # type: ignore[arg-type]
            attachment=str(first["attachment"] or "nearest"),  # type: ignore[arg-type]
            wav_paths=wavs,
        )


def _aggregate_records(records: list[dict[str, object]]) -> dict[str, object]:
    total = len(records)
    known = [r for r in records if r["category"] in ("isolated_action", "isolated_modifier")]
    compositional = [
        r
        for r in records
        if r["category"] in ("continuous_combo", "paused_combo", "reversed_combo")
    ]
    unknown = [r for r in records if r["category"] in ("unknown_word", "hybrid_known_unknown")]
    lats = [float(r["latency_ms"]) for r in records]
    return {
        "n": total,
        "overall_accuracy": (sum(1 for r in records if r["passed"]) / total) if total else 0.0,
        "known_word_token_accuracy": (
            (sum(1 for r in known if r["token_match"]) / len(known)) if known else 0.0
        ),
        "compositional_exec_accuracy": (
            (sum(1 for r in compositional if r["exec_match"]) / len(compositional))
            if compositional
            else 0.0
        ),
        "unknown_rejection_rate": (
            (sum(1 for r in unknown if not r["accepted"]) / len(unknown)) if unknown else 0.0
        ),
        "mean_margin": float(np.mean([float(r["min_margin"]) for r in known])) if known else 0.0,
        "latency_ms_p50": float(np.percentile(lats, 50)) if lats else 0.0,
        "latency_ms_p95": float(np.percentile(lats, 95)) if lats else 0.0,
        "latency_ms_max": float(np.max(lats)) if lats else 0.0,
    }


def run_benchmark(manifest_path: Path, config: DecoderConfig | None = None) -> dict[str, object]:
    """Run frozen 1-shot, 3-shot, and vocabulary-interference evals on held-out eval split."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = config or DecoderConfig()
    samples: list[dict[str, object]] = manifest["samples"]
    languages: list[str] = manifest["languages"]

    enroll_spks = set(manifest["enroll_speakers"])
    eval_spks = set(manifest["eval_speakers"])
    if enroll_spks & eval_spks:
        raise ValueError("Data leakage detected: enroll and eval speakers overlap!")

    per_condition: dict[str, dict[str, object]] = {}
    all_runs: list[dict[str, object]] = []

    for shots, include_conf, cond_name in [
        (1, False, "1shot_base"),
        (3, False, "3shot_base"),
        (3, True, "3shot_with_confusable"),
    ]:
        cond_records: list[dict[str, object]] = []
        per_lang: dict[str, dict[str, object]] = {}

        for lang in languages:
            lang_enroll = [
                s for s in samples if s["language_code"] == lang and s["split"] == "enroll"
            ]
            lang_eval = [s for s in samples if s["language_code"] == lang and s["split"] == "eval"]
            active_eval = [
                s for s in lang_eval if include_conf or s["category"] != "confusable_query"
            ]
            with tempfile.TemporaryDirectory(prefix=f"swara_01a_{lang}_{cond_name}_") as td:
                engine = SwaraEngine(store_dir=Path(td), decoder_config=cfg)
                _enroll_language(engine, lang_enroll, shots=shots, include_confusable=include_conf)
                lang_records: list[dict[str, object]] = []
                for sample in active_eval:
                    engine.executor.reset()
                    outcome = engine.recognize_file(str(sample["wav_path"]), execute=True)
                    rec = _grade_eval_sample(sample, outcome)
                    rec["condition"] = cond_name
                    lang_records.append(rec)
                cond_records.extend(lang_records)
                per_lang[lang] = _aggregate_records(lang_records)

        per_condition[cond_name] = {
            "overall": _aggregate_records(cond_records),
            "by_language": per_lang,
        }
        all_runs.extend(cond_records)

    base_ov = per_condition["3shot_base"]["overall"]
    conf_ov = per_condition["3shot_with_confusable"]["overall"]
    interference = {
        "known_word_accuracy_delta": (
            float(conf_ov["known_word_token_accuracy"])
            - float(base_ov["known_word_token_accuracy"])
        ),
        "mean_margin_delta": float(conf_ov["mean_margin"]) - float(base_ov["mean_margin"]),
        "compositional_exec_delta": (
            float(conf_ov["compositional_exec_accuracy"])
            - float(base_ov["compositional_exec_accuracy"])
        ),
    }

    return {
        "schema_version": "1.1",
        "phase": "01A",
        "speech_type": "synthetic_sarvam_bulbul_v4_flash",
        "note": (
            "Synthetic TTS evaluation only (held-out eval split). "
            "Report strictly separately from real human speech."
        ),
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_path": str(manifest_path),
        "extractor_name": MFCCExtractor().name,
        "decoder_config": cfg.model_dump(),
        "speaker_disjoint_verified": True,
        "enroll_speakers": sorted(enroll_spks),
        "eval_speakers": sorted(eval_spks),
        "sarvam_usage": manifest.get("usage", {}),
        "conditions": per_condition,
        "vocabulary_interference_3shot": interference,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "trials": all_runs,
    }


def render_markdown_report(report: dict[str, object]) -> str:
    """Format benchmark JSON into a concise reproducible Markdown report."""
    lines = [
        "# SWARA — Phase 01A Synthetic Sarvam TTS Benchmark Report",
        "",
        f"> **Speech Type:** `{report['speech_type']}` — **NOT real human speech.**  ",
        f"> **Extractor:** `{report['extractor_name']}` "
        f"| **Evaluated:** `{report['evaluated_at_utc']}`  ",
        f"> **Enroll Speakers:** `{report['enroll_speakers']}` "
        f"| **Eval Speakers:** `{report['eval_speakers']}` (disjoint verified)",
        "",
        (
            "| Condition | N | Overall | Known Word | Compositional "
            "| Unknown Reject | Mean Margin | P50 / P95 (ms) |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cname, cdata in report["conditions"].items():  # type: ignore[union-attr]
        ov = cdata["overall"]
        lines.append(
            f"| `{cname}` | {ov['n']} | {ov['overall_accuracy'] * 100:.1f}% | "
            f"{ov['known_word_token_accuracy'] * 100:.1f}% | "
            f"{ov['compositional_exec_accuracy'] * 100:.1f}% | "
            f"{ov['unknown_rejection_rate'] * 100:.1f}% | "
            f"{ov['mean_margin']:.3f} | {ov['latency_ms_p50']:.1f} / {ov['latency_ms_p95']:.1f} |"
        )
    inter = report["vocabulary_interference_3shot"]
    lines.extend(
        [
            "",
            "## Vocabulary Interference Delta (3-shot base -> +confusable neighbor)",
            (
                "- Known-word token accuracy delta: "
                f"`{inter['known_word_accuracy_delta'] * 100:+.1f}%`"
            ),
            f"- Mean margin delta: `{inter['mean_margin_delta']:+.3f}`",
            f"- Compositional execution delta: `{inter['compositional_exec_delta'] * 100:+.1f}%`",
            "",
            "## Compute & API Usage",
            f"- Peak RSS: `{report['peak_rss_mb']:.1f} MB`",
            f"- Sarvam Usage: `{json.dumps(report['sarvam_usage'])}`",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run automated Phase 01A benchmark on Sarvam dataset."
    )
    parser.add_argument("--manifest", default="data/sarvam_eval_v1/manifest.json")
    parser.add_argument("--output", default="benchmarks/results/phase01a_sarvam_synthetic.json")
    parser.add_argument("--output-md", default="benchmarks/results/phase01a_sarvam_synthetic.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(
            f"Error: Manifest not found at {manifest_path}. Run generate_sarvam_dataset.py first.",
            file=sys.stderr,
        )
        return 1

    report = run_benchmark(manifest_path)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = Path(args.output_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    print(render_markdown_report(report))
    print(f"Saved JSON: {out_path} | Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
