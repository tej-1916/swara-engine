"""Unit tests for Phase 01R manual_acceptance grading, cases, and path guards."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from swara.core.decoder import DecodedToken
from swara.core.engine import RecognitionOutcome
from swara.core.executor import ExecutionResult, ExecutionStep

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "manual_acceptance.py"
_SPEC = importlib.util.spec_from_file_location("manual_acceptance", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
ma = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ma
_SPEC.loader.exec_module(ma)


def _tok(label: str, role: str | None = "action", is_unknown: bool = False) -> DecodedToken:
    return DecodedToken(
        word_id=None if is_unknown else "id1",
        label="<UNKNOWN>" if is_unknown else label,
        semantic_role=None if is_unknown else role,
        start_frame=0,
        end_frame=20,
        dtw_score=0.2 if is_unknown else 0.85,
        pooled_score=0.2 if is_unknown else 0.82,
        score=0.2 if is_unknown else 0.84,
        margin=0.0 if is_unknown else 0.30,
        runner_up_label=None,
        is_unknown=is_unknown,
    )


def test_build_test_cases_covers_required_categories():
    cases = ma.build_test_cases("WordA", "WordB")
    ids = {c.case_id for c in cases}
    assert {
        "isolated_action",
        "isolated_modifier",
        "continuous_combo_no_pause",
        "paused_combo",
        "reversed_modifier_order",
        "unknown_word",
        "hybrid_known_plus_unknown",
    }.issubset(ids)


def test_evaluate_outcome_grades_combo_reversed_modifier_and_rejects():
    cases = {c.case_id: c for c in ma.build_test_cases("WordA", "WordB")}

    exe = ExecutionResult(
        start_position=(2, 2),
        final_position=(4, 2),
        steps=[
            ExecutionStep(action="move_right", before=(2, 2), after=(3, 2), clamped=False),
            ExecutionStep(action="move_right", before=(3, 2), after=(4, 2), clamped=False),
        ],
    )
    out_rev = RecognitionOutcome(
        accepted=True,
        tokens=[_tok("WordA", "action"), _tok("WordB", "multiplier")],
        ast_repr="repeat(2, action(move_right))",
        actions=["move_right", "move_right"],
        execution=exe,
        overall_confidence=0.84,
        total_latency_ms=42.0,
        extractor_name="mfcc-39-cmvn",
    )
    graded_rev = ma.evaluate_outcome(cases["reversed_modifier_order"], out_rev)
    assert graded_rev["passed"] is True

    # Isolated modifier: recognized token cleanly, rejected execution cleanly -> PASS.
    out_mod = RecognitionOutcome(
        accepted=False,
        tokens=[_tok("WordB", "multiplier")],
        actions=[],
        execution=None,
        reject_reason="parse_error: Dangling modifier",
        total_latency_ms=19.0,
        extractor_name="mfcc-39-cmvn",
    )
    graded_mod = ma.evaluate_outcome(cases["isolated_modifier"], out_mod)
    assert graded_mod["passed"] is True

    # Hybrid unknown that falsely executes -> FAIL.
    out_bad_hyb = RecognitionOutcome(
        accepted=True,
        tokens=[_tok("WordB", "multiplier"), _tok("WordA", "action")],
        actions=["move_right", "move_right"],
        execution=exe,
        total_latency_ms=30.0,
        extractor_name="mfcc-39-cmvn",
    )
    assert ma.evaluate_outcome(cases["hybrid_known_plus_unknown"], out_bad_hyb)["passed"] is False


def test_path_guard_blocks_writes_outside_gitignored_dirs(tmp_path):
    with pytest.raises(ValueError):
        ma._ensure_under_gitignored_dir(tmp_path / "escape.wav", ma.RECORDINGS_BASE)
    ma._ensure_under_gitignored_dir(
        ma.RECORDINGS_BASE / "acceptance_test" / "a.wav", ma.RECORDINGS_BASE
    )


def test_summarize_results_computes_exact_counts():
    summary = ma.summarize_results(
        [
            {
                "passed": True,
                "token_match": True,
                "exec_match": True,
                "category": "combo",
                "accepted": True,
                "latency_ms": 20.0,
            },
            {
                "passed": True,
                "token_match": True,
                "exec_match": True,
                "category": "unknown",
                "accepted": False,
                "latency_ms": 10.0,
            },
            {
                "passed": False,
                "token_match": False,
                "exec_match": False,
                "category": "reversed",
                "accepted": False,
                "latency_ms": 40.0,
            },
        ]
    )
    assert summary["overall_passed"] == 2
    assert summary["total_cases"] == 3
    assert summary["unknown_rejected"] == 1
    assert summary["latency_ms_min"] == 10.0
    assert summary["latency_ms_max"] == 40.0


def test_quality_gate_flags_flat_noise_and_clipped_end(tmp_path):
    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(1)
    t = np.arange(24000, dtype=np.float32) / 16000.0
    hum_wav = tmp_path / "hum.wav"
    hum = (0.05 * np.sin(2.0 * np.pi * 80.0 * t) + rng.normal(0.0, 0.005, len(t))).astype(
        np.float32
    )
    sf.write(hum_wav, hum, 16000)
    q_hum = ma.inspect_recording_quality(hum_wav)
    assert q_hum["vad_segments"] == 0

    clip_wav = tmp_path / "clip.wav"
    sig = rng.normal(0.0, 0.002, 24000).astype(np.float32)
    sig[-2400:] += (0.35 * np.sin(2.0 * np.pi * 600.0 * t[-2400:])).astype(np.float32)
    sf.write(clip_wav, sig, 16000)
    q_clip = ma.inspect_recording_quality(clip_wav)
    assert q_clip["vad_segments"] >= 1
    assert q_clip["clipped_end"] is True
