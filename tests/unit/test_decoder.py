"""Unit tests for connected-word DTW decoder, <UNK> rejection, and margin checks."""

from __future__ import annotations

import numpy as np
import pytest

from swara.core.decoder import (
    ConnectedWordDecoder,
    DecoderConfig,
    _symmetric_dtw_similarity,
)
from swara.core.features import MFCCExtractor
from swara.core.memory import VocabularyMemory


def _build_memory(
    tmp_path, synth_word, profiles: list[tuple[str, str, str, str | None, int | None]]
):
    extractor = MFCCExtractor()
    mem = VocabularyMemory(tmp_path / "store")
    for label, profile, role, action, repeat in profiles:
        templates = [extractor.extract(synth) for synth in _make_variants(synth_word, profile)]
        mem.enroll(
            label=label,
            semantic_role=role,
            action=action,
            repeat=repeat,
            templates=templates,
            extractor_name=extractor.name,
        )
    return mem, extractor


def _make_variants(synth_word, profile: str) -> list[np.ndarray]:
    return [
        synth_word(profile, f0_hz=135.0, speed=0.97, seed=1),
        synth_word(profile, f0_hz=150.0, speed=1.03, seed=2),
    ]


def test_dtw_self_similarity_is_exactly_one(synth_word):
    extractor = MFCCExtractor()
    feats = extractor.extract(synth_word("alpha", seed=1))
    assert _symmetric_dtw_similarity(feats @ feats.T) == pytest.approx(1.0, abs=1e-5)


def test_recognizes_single_word_and_rejects_empty_vocab(tmp_path, synth_word):
    extractor = MFCCExtractor()
    mem = VocabularyMemory(tmp_path / "empty")
    decoder = ConnectedWordDecoder()

    empty_res = decoder.decode(extractor.extract(synth_word("alpha", seed=10)), mem)
    assert empty_res.accepted is False
    assert empty_res.tokens == []

    mem, extractor = _build_memory(
        tmp_path,
        synth_word,
        [("W1", "alpha", "action", "move_right", None), ("W2", "beta", "multiplier", None, 2)],
    )
    query = extractor.extract(synth_word("alpha", f0_hz=145.0, speed=1.08, seed=20))
    res = decoder.decode(query, mem)
    assert res.accepted is True
    assert [t.label for t in res.tokens] == ["W1"]
    assert res.tokens[0].margin > 0.05


def test_decodes_zero_pause_continuous_two_word_command(tmp_path, synth_word):
    mem, extractor = _build_memory(
        tmp_path,
        synth_word,
        [("W1", "alpha", "action", "move_right", None), ("W2", "beta", "multiplier", None, 2)],
    )
    # Concatenate W2 followed immediately by W1 with ZERO silence gap.
    continuous = np.concatenate(
        [
            synth_word("beta", f0_hz=142.0, speed=1.02, seed=31),
            synth_word("alpha", f0_hz=148.0, speed=0.96, seed=32),
        ]
    )
    res = ConnectedWordDecoder().decode(extractor.extract(continuous), mem)
    assert res.accepted is True
    assert [t.label for t in res.tokens] == ["W2", "W1"]


def test_rejects_unknown_word_and_hybrid_known_unknown(tmp_path, synth_word):
    mem, extractor = _build_memory(
        tmp_path,
        synth_word,
        [("W1", "alpha", "action", "move_right", None), ("W2", "beta", "multiplier", None, 2)],
    )
    decoder = ConnectedWordDecoder()

    # Pure unknown word.
    unk_res = decoder.decode(extractor.extract(synth_word("unknown_x", seed=41)), mem)
    assert unk_res.accepted is False
    assert any(t.is_unknown for t in unk_res.tokens)

    # Hybrid known + unknown concatenated with zero pause — MUST NOT partially accept!
    hybrid = np.concatenate(
        [
            synth_word("beta", f0_hz=140.0, seed=42),
            synth_word("unknown_x", f0_hz=140.0, seed=43),
        ]
    )
    hyb_res = decoder.decode(extractor.extract(hybrid), mem)
    assert hyb_res.accepted is False
    assert any(t.is_unknown for t in hyb_res.tokens)


def test_margin_gate_flags_confusable_vocabulary_interference(tmp_path, synth_word):
    mem, extractor = _build_memory(
        tmp_path,
        synth_word,
        [("W1", "alpha", "action", "move_right", None), ("W2", "beta", "multiplier", None, 2)],
    )
    query = extractor.extract(synth_word("alpha", f0_hz=144.0, seed=55))
    strict_cfg = DecoderConfig(margin_threshold=0.10)
    decoder = ConnectedWordDecoder(strict_cfg)

    before = decoder.decode(query, mem)
    assert before.accepted is True
    margin_before = before.tokens[0].margin

    # Add a phonetically close confusable neighbor to measure interference.
    mem.enroll(
        label="W1_near",
        semantic_role="action",
        action="move_left",
        templates=[extractor.extract(w) for w in _make_variants(synth_word, "alpha_near")],
        extractor_name=extractor.name,
    )
    after = decoder.decode(query, mem)
    margin_after = after.tokens[0].margin
    assert margin_after < margin_before
    # With a strict margin threshold, close confusable neighbor triggers ambiguity rejection.
    assert after.tokens[0].runner_up_label == "W1_near"
    assert after.accepted is False or margin_after < 0.10
