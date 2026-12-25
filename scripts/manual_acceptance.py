#!/usr/bin/env python3
"""Interactive real-microphone acceptance test for SWARA Phase 01 (MFCC-DTW).

Rules enforced by this script:
- Saves ALL recordings under gitignored ``recordings/acceptance_<timestamp>/``.
- Saves ALL vocabulary DBs, NPZ caches, and JSON reports under gitignored
  ``var/acceptance_<timestamp>/``.
- Never fabricates audio or substitutes synthetic results.
- Never tunes DecoderConfig thresholds against held-out test recordings.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from swara.core.audio import (
    TARGET_SAMPLE_RATE,
    AudioValidationError,
    _frame_rms,
    _speech_band_signal,
    detect_speech_segments,
    load_audio,
    preprocess_audio,
)
from swara.core.decoder import DecoderConfig
from swara.core.engine import RecognitionOutcome, SwaraEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
RECORDINGS_BASE = REPO_ROOT / "recordings"
VAR_BASE = REPO_ROOT / "var"

RecorderBackend = Literal["rec", "ffmpeg", "arecord"]


@dataclass(frozen=True, slots=True)
class TestCase:
    case_id: str
    category: Literal["isolated_action", "isolated_modifier", "combo", "reversed", "unknown"]
    prompt: str
    duration_s: float
    expected_tokens: list[str] | None  # None means must reject as <UNKNOWN>.
    expected_actions: list[str] | None  # None means must NOT execute.
    expect_accepted: bool


def _ensure_under_gitignored_dir(path: Path, allowed_parent: Path) -> None:
    resolved = path.resolve()
    parent_resolved = allowed_parent.resolve()
    if resolved != parent_resolved and parent_resolved not in resolved.parents:
        raise ValueError(f"Refusing to write outside gitignored dir {parent_resolved}: {resolved}")


def _detect_backend(preferred: str = "auto") -> RecorderBackend:
    if preferred != "auto":
        if shutil.which(preferred) is None:
            raise RuntimeError(f"Requested recorder backend '{preferred}' is not installed")
        return preferred  # type: ignore[return-value]
    for candidate in ("rec", "ffmpeg", "arecord"):
        if shutil.which(candidate) is not None:
            return candidate
    raise RuntimeError(
        "No supported microphone recorder found (need 'rec', 'ffmpeg', or 'arecord')"
    )


def _record_wav(
    out_path: Path,
    duration_s: float,
    backend: RecorderBackend,
    *,
    warmup_trim_s: float = 0.45,
) -> None:
    """Capture 16 kHz mono 16-bit PCM WAV, stripping cold PipeWire AGC startup ramp."""
    _ensure_under_gitignored_dir(out_path, RECORDINGS_BASE)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    capture_s = duration_s + warmup_trim_s
    if backend == "rec":
        cmd = [
            "rec",
            "-q",
            "-r",
            str(TARGET_SAMPLE_RATE),
            "-c",
            "1",
            "-b",
            "16",
            str(out_path),
            "trim",
            "0",
            f"{capture_s:.2f}",
        ]
    elif backend == "ffmpeg":
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "pulse",
            "-i",
            "default",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            "-t",
            f"{capture_s:.2f}",
            str(out_path),
        ]
    else:
        int_secs = max(1, int(math.ceil(capture_s)))
        cmd = [
            "arecord",
            "-q",
            "-D",
            "pipewire",
            "-f",
            "S16_LE",
            "-r",
            str(TARGET_SAMPLE_RATE),
            "-c",
            "1",
            "-d",
            str(int_secs),
            str(out_path),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_path.is_file():
        stderr = (res.stderr or "").strip()
        raise RuntimeError(f"Microphone capture failed using '{backend}': {stderr or 'no file'}")

    # Strip the cold PipeWire/mic AGC warmup prefix so saved WAVs start cleanly.
    data, sr = sf.read(out_path, dtype="float32", always_2d=False)
    trim_samples = int(round(warmup_trim_s * sr))
    if data.ndim == 1 and len(data) > trim_samples + int(0.4 * sr):
        sf.write(out_path, data[trim_samples:], sr, subtype="PCM_16")


def inspect_recording_quality(path: Path) -> dict[str, object]:
    """Check speech-band SNR, active VAD segments, and end-clipping without tuning thresholds."""
    raw, sr = sf.read(path, dtype="float32", always_2d=False)
    if raw.ndim == 2:
        raw = np.mean(raw, axis=1)
    raw_peak = float(np.max(np.abs(raw))) if raw.size else 0.0
    duration_s = float(len(raw)) / float(sr) if sr > 0 else 0.0
    audio_16k = preprocess_audio(raw, sample_rate=int(sr)) if raw.size else load_audio(path)
    segs = detect_speech_segments(audio_16k)
    bp = _speech_band_signal(audio_16k, TARGET_SAMPLE_RATE)
    bp_rms = _frame_rms(bp, 400, 160)
    bp_peak = float(np.max(bp_rms)) if bp_rms.size else 0.0
    bp_p15 = float(np.percentile(bp_rms, 15)) if bp_rms.size else 0.0
    snr_ratio = bp_peak / max(bp_p15, 1e-8)
    tail_rms = float(np.max(bp_rms[-10:])) if len(bp_rms) >= 10 else bp_peak
    clipped_end = len(segs) > 0 and (tail_rms > max(0.35 * bp_peak, 0.04))
    voiced_s = sum((b - a) for a, b in segs) / float(TARGET_SAMPLE_RATE)
    return {
        "duration_s": duration_s,
        "raw_peak": raw_peak,
        "speech_snr_ratio": snr_ratio,
        "vad_segments": len(segs),
        "voiced_s": voiced_s,
        "clipped_amp": raw_peak >= 0.98,
        "clipped_end": clipped_end,
    }


def _prompt_take(
    label: str,
    prompt: str,
    out_path: Path,
    duration_s: float,
    backend: RecorderBackend,
) -> Path:
    while True:
        print(f"\n[{label}] {prompt} ({duration_s:.1f}s active window)")
        input("  Press ENTER, pause briefly while mic opens, then speak...")
        print("  Opening mic...", end="", flush=True)
        # Brief cue after subprocess spawn delay handled by 0.45s warmup trim.
        time.sleep(0.15)
        print("  SPEAK NOW!", flush=True)
        _record_wav(out_path, duration_s=duration_s, backend=backend)
        print("  Recorded.", flush=True)

        try:
            q = inspect_recording_quality(out_path)
            flags: list[str] = []
            if q["clipped_amp"]:
                flags.append("AMPLITUDE_CLIP")
            if q["vad_segments"] == 0:
                flags.append("NO_SPEECH_DETECTED")
            if q["clipped_end"]:
                flags.append("SPEECH_CUT_OFF_AT_END")
            flag_str = f" [{' | '.join(flags)}]" if flags else ""
            print(
                f"  Audio check: dur={q['duration_s']:.2f}s peak={q['raw_peak']:.3f} "
                f"speech_snr={q['speech_snr_ratio']:.1f}x voiced={q['voiced_s']:.2f}s "
                f"vad_segs={q['vad_segments']}{flag_str}"
            )
            if q["vad_segments"] == 0 or q["clipped_end"]:
                print("  Tip: retry ('r') if speech was missing or cut off at the end.")
        except AudioValidationError as exc:
            print(f"  Audio validation error: {exc}")

        choice = input("  Keep this take? [Y/r(etry)]: ").strip().lower()
        if choice not in ("r", "retry", "n", "no"):
            return out_path


def _prompt_word(prompt: str, forbidden: set[str]) -> str:
    while True:
        word = input(prompt).strip()
        if not word:
            print("  Word label cannot be empty.")
            continue
        if len(word) > 64:
            print("  Word label must be <= 64 characters.")
            continue
        if word.lower() in forbidden:
            print(f"  Word '{word}' is already used; choose a distinct word.")
            continue
        return word


def build_test_cases(action_word: str, modifier_word: str) -> list[TestCase]:
    """Construct independent held-out real-speech acceptance test cases."""
    return [
        TestCase(
            case_id="isolated_action",
            category="isolated_action",
            prompt=f"Say ONLY '{action_word}' once",
            duration_s=1.8,
            expected_tokens=[action_word],
            expected_actions=["move_right"],
            expect_accepted=True,
        ),
        TestCase(
            case_id="isolated_modifier",
            category="isolated_modifier",
            prompt=(
                f"Say ONLY '{modifier_word}' once (dangling modifier: expect token match, no exec)"
            ),
            duration_s=1.8,
            expected_tokens=[modifier_word],
            expected_actions=None,
            expect_accepted=False,
        ),
        TestCase(
            case_id="continuous_combo_no_pause",
            category="combo",
            prompt=f"Say '{modifier_word} {action_word}' CONTINUOUSLY with NO pause",
            duration_s=2.8,
            expected_tokens=[modifier_word, action_word],
            expected_actions=["move_right", "move_right"],
            expect_accepted=True,
        ),
        TestCase(
            case_id="paused_combo",
            category="combo",
            prompt=f"Say '{modifier_word}' ... (brief pause) ... '{action_word}'",
            duration_s=3.2,
            expected_tokens=[modifier_word, action_word],
            expected_actions=["move_right", "move_right"],
            expect_accepted=True,
        ),
        TestCase(
            case_id="reversed_modifier_order",
            category="reversed",
            prompt=f"Say REVERSED order: '{action_word} {modifier_word}'",
            duration_s=3.0,
            expected_tokens=[action_word, modifier_word],
            expected_actions=["move_right", "move_right"],
            expect_accepted=True,
        ),
        TestCase(
            case_id="unknown_word",
            category="unknown",
            prompt="Say a COMPLETELY UNTAUGHT word (different from both enrolled words)",
            duration_s=1.8,
            expected_tokens=None,
            expected_actions=None,
            expect_accepted=False,
        ),
        TestCase(
            case_id="hybrid_known_plus_unknown",
            category="unknown",
            prompt=f"Say '{modifier_word}' followed by an UNTAUGHT word (must reject wholly)",
            duration_s=2.8,
            expected_tokens=None,
            expected_actions=None,
            expect_accepted=False,
        ),
    ]


def evaluate_outcome(case: TestCase, outcome: RecognitionOutcome) -> dict[str, object]:
    """Grade one real-speech RecognitionOutcome honestly without mutating thresholds."""
    decoded_labels = [t.label for t in outcome.tokens]
    if case.expected_tokens is None:
        token_ok = (not outcome.accepted) and any(t.is_unknown for t in outcome.tokens)
    else:
        token_ok = [x.lower() for x in decoded_labels] == [x.lower() for x in case.expected_tokens]

    if case.expected_actions is None:
        exec_ok = (not outcome.accepted) and outcome.actions == [] and outcome.execution is None
    else:
        exec_ok = outcome.accepted and outcome.actions == case.expected_actions

    overall_pass = token_ok and exec_ok and (outcome.accepted == case.expect_accepted)
    return {
        "case_id": case.case_id,
        "category": case.category,
        "expected_tokens": case.expected_tokens,
        "decoded_tokens": decoded_labels,
        "expected_actions": case.expected_actions,
        "actual_actions": outcome.actions,
        "accepted": outcome.accepted,
        "expect_accepted": case.expect_accepted,
        "overall_confidence": outcome.overall_confidence,
        "ast_repr": outcome.ast_repr,
        "execution": outcome.execution.model_dump() if outcome.execution else None,
        "reject_reason": outcome.reject_reason,
        "latency_ms": outcome.total_latency_ms,
        "token_match": token_ok,
        "exec_match": exec_ok,
        "passed": overall_pass,
        "token_details": [t.model_dump() for t in outcome.tokens],
    }


def _print_case_result(case: TestCase, result: dict[str, object]) -> None:
    verdict = "PASS" if result["passed"] else "FAIL"
    print(f"\n  --- Result [{case.case_id}]: {verdict} ---")
    print(
        f"  accepted={result['accepted']} (expected {result['expect_accepted']}) "
        f"latency={result['latency_ms']:.1f}ms reason={result['reject_reason']}"
    )
    print(f"  decoded_tokens={result['decoded_tokens']} (expected {result['expected_tokens']})")
    print(
        f"  ast={result['ast_repr']} actions={result['actual_actions']} "
        f"(expected {result['expected_actions']})"
    )
    if result["execution"]:
        exe = result["execution"]
        print(
            f"  grid: {exe['start_position']} -> {exe['final_position']} "
            f"({len(exe['steps'])} steps)"
        )
    for tok in result["token_details"]:  # type: ignore[union-attr]
        print(
            f"    • {tok['label']:<14} role={str(tok['semantic_role']):<10} "
            f"frames=[{tok['start_frame']:>3},{tok['end_frame']:>3}) "
            f"dtw={tok['dtw_score']:.3f} pool={tok['pooled_score']:.3f} "
            f"score={tok['score']:.3f} margin={tok['margin']:.3f} "
            f"runner_up={tok['runner_up_label']} reject={tok['reject_reason']}"
        )


def summarize_results(results: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate exact accuracy counts and latency percentiles."""
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    token_hits = sum(1 for r in results if r["token_match"])
    exec_hits = sum(1 for r in results if r["exec_match"])
    unknown_cases = [r for r in results if r["category"] == "unknown"]
    unknown_rejected = sum(1 for r in unknown_cases if not r["accepted"])
    latencies = [float(r["latency_ms"]) for r in results]
    return {
        "total_cases": total,
        "overall_passed": passed,
        "overall_accuracy": (passed / total) if total else 0.0,
        "token_exact_matches": token_hits,
        "token_accuracy": (token_hits / total) if total else 0.0,
        "execution_matches": exec_hits,
        "execution_accuracy": (exec_hits / total) if total else 0.0,
        "unknown_rejected": unknown_rejected,
        "unknown_total": len(unknown_cases),
        "latency_ms_min": float(np.min(latencies)) if latencies else 0.0,
        "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "latency_ms_max": float(np.max(latencies)) if latencies else 0.0,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive real-microphone Phase 01R acceptance test (MFCC-DTW)."
    )
    parser.add_argument("--word1", default=None, help="First invented word (bound to move_right)")
    parser.add_argument("--word2", default=None, help="Second invented word (bound to repeat x2)")
    parser.add_argument(
        "--backend",
        choices=["auto", "rec", "ffmpeg", "arecord"],
        default="auto",
        help="Microphone capture backend (default: auto-detect)",
    )
    parser.add_argument(
        "--enroll-seconds",
        type=float,
        default=1.8,
        help="Active recording window for each enrollment take (seconds)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    backend = _detect_backend(args.backend)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    rec_dir = RECORDINGS_BASE / f"acceptance_{ts}"
    enroll_dir = rec_dir / "enroll"
    test_dir = rec_dir / "test"
    store_dir = VAR_BASE / f"acceptance_{ts}"
    _ensure_under_gitignored_dir(rec_dir, RECORDINGS_BASE)
    _ensure_under_gitignored_dir(store_dir, VAR_BASE)

    print("=" * 72)
    print("SWARA — Phase 01R Real-Microphone Acceptance Test (MFCC-DTW)")
    print("=" * 72)
    print(f"Recorder backend : {backend}")
    print(f"Recordings dir   : {rec_dir} (gitignored)")
    print(f"Runtime store    : {store_dir} (gitignored)")
    print("Policy           : Real human speech only. Default thresholds frozen.")
    print("                   No synthetic substitution. No post-hoc tuning.\n")

    word1 = (
        args.word1.strip()
        if args.word1
        else _prompt_word("Enter invented word #1 (bound to move_right): ", set())
    )
    word2 = (
        args.word2.strip()
        if args.word2
        else _prompt_word(
            "Enter invented word #2 (bound to repeat x2, nearest attachment): ", {word1.lower()}
        )
    )
    if not word1 or not word2 or word1.lower() == word2.lower():
        print("Error: Two distinct non-empty words are required.", file=sys.stderr)
        return 1

    # Frozen default decoder configuration — never tuned on held-out test clips.
    config = DecoderConfig()
    print(f"\nFrozen DecoderConfig: {config.model_dump_json()}")

    print(f"\n--- Step 1: Enroll '{word1}' -> action(move_right) (3 demonstrations) ---")
    w1_wavs: list[Path] = []
    for i in range(1, 4):
        p = _prompt_take(
            f"ENROLL {word1} {i}/3",
            f"Speak '{word1}' naturally",
            enroll_dir / f"word1_demo{i}.wav",
            args.enroll_seconds,
            backend,
        )
        w1_wavs.append(p)

    print(f"\n--- Step 2: Enroll '{word2}' -> multiplier(repeat=2, nearest) (3 demonstrations) ---")
    w2_wavs: list[Path] = []
    for i in range(1, 4):
        p = _prompt_take(
            f"ENROLL {word2} {i}/3",
            f"Speak '{word2}' naturally",
            enroll_dir / f"word2_demo{i}.wav",
            args.enroll_seconds,
            backend,
        )
        w2_wavs.append(p)

    engine = SwaraEngine(store_dir=store_dir, decoder_config=config)
    engine.teach_files(
        label=word1,
        semantic_role="action",
        action="move_right",
        wav_paths=w1_wavs,
    )
    engine.teach_files(
        label=word2,
        semantic_role="multiplier",
        repeat=2,
        attachment="nearest",
        wav_paths=w2_wavs,
    )
    print(f"\nEnrolled {len(engine.list_words())} words into {store_dir}.")

    print("\n--- Step 3: Independent Held-Out Test Utterances ---")
    cases = build_test_cases(word1, word2)
    results: list[dict[str, object]] = []
    for idx, case in enumerate(cases, start=1):
        wav_path = _prompt_take(
            f"TEST {idx}/{len(cases)} ({case.case_id})",
            case.prompt,
            test_dir / f"{idx:02d}_{case.case_id}.wav",
            case.duration_s,
            backend,
        )
        # Reset grid to center (2, 2) before every independent test utterance.
        engine.executor.reset()
        try:
            outcome = engine.recognize_file(wav_path, execute=True)
            graded = evaluate_outcome(case, outcome)
        except Exception as exc:
            graded = {
                "case_id": case.case_id,
                "category": case.category,
                "expected_tokens": case.expected_tokens,
                "decoded_tokens": [],
                "expected_actions": case.expected_actions,
                "actual_actions": [],
                "accepted": False,
                "expect_accepted": case.expect_accepted,
                "overall_confidence": 0.0,
                "ast_repr": None,
                "execution": None,
                "reject_reason": f"error: {exc}",
                "latency_ms": 0.0,
                "token_match": False,
                "exec_match": False,
                "passed": False,
                "token_details": [],
            }
        graded["wav_path"] = str(wav_path)
        _print_case_result(case, graded)
        results.append(graded)

    summary = summarize_results(results)
    report = {
        "timestamp_utc": ts,
        "phase": "01R",
        "speech_type": "real_human_microphone",
        "recorder_backend": backend,
        "extractor_name": engine.extractor.name,
        "decoder_config": config.model_dump(),
        "words": {
            "action_word": {"label": word1, "role": "action", "action": "move_right"},
            "modifier_word": {
                "label": word2,
                "role": "multiplier",
                "repeat": 2,
                "attachment": "nearest",
            },
        },
        "summary": summary,
        "results": results,
    }
    report_path = store_dir / "report.json"
    _ensure_under_gitignored_dir(report_path, VAR_BASE)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("PHASE 01R REAL-SPEECH SUMMARY")
    print("=" * 72)
    print(
        f"Overall passed        : {summary['overall_passed']}/{summary['total_cases']} "
        f"({summary['overall_accuracy'] * 100:.1f}%)"
    )
    print(
        f"Token exact accuracy  : {summary['token_exact_matches']}/{summary['total_cases']} "
        f"({summary['token_accuracy'] * 100:.1f}%)"
    )
    print(
        f"Execution accuracy    : {summary['execution_matches']}/{summary['total_cases']} "
        f"({summary['execution_accuracy'] * 100:.1f}%)"
    )
    print(f"Unknown rejected      : {summary['unknown_rejected']}/{summary['unknown_total']}")
    print(
        f"Latency (ms)          : min={summary['latency_ms_min']:.1f} "
        f"p50={summary['latency_ms_p50']:.1f} p95={summary['latency_ms_p95']:.1f} "
        f"max={summary['latency_ms_max']:.1f}"
    )
    print(f"Peak RSS              : {summary['peak_rss_mb']:.1f} MB")
    print(f"Saved JSON report     : {report_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
