"""Unit tests for FeatureExtractor protocol and 39-dim MFCC+CMVN extractor."""

from __future__ import annotations

import numpy as np
import pytest

from swara.core.features import FeatureExtractor, MFCCExtractor


def test_mfcc_implements_protocol_and_shape(synth_word):
    extractor = MFCCExtractor()
    assert isinstance(extractor, FeatureExtractor)
    assert extractor.feature_dim == 36
    assert extractor.frame_rate_hz == 100.0

    audio = synth_word("alpha", seed=1)
    feats = extractor.extract(audio)

    assert feats.dtype == np.float32
    assert feats.ndim == 2
    assert feats.shape[1] == 36
    assert feats.shape[0] >= 40
    assert np.all(np.isfinite(feats))


def test_mfcc_frames_are_l2_normalized(synth_word):
    extractor = MFCCExtractor()
    feats = extractor.extract(synth_word("beta", seed=2))
    norms = np.linalg.norm(feats, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_mfcc_is_deterministic_and_discriminative(synth_word):
    extractor = MFCCExtractor()
    a1 = extractor.extract(synth_word("alpha", seed=1))
    a2 = extractor.extract(synth_word("alpha", seed=1))
    b1 = extractor.extract(synth_word("beta", seed=2))

    assert np.allclose(a1, a2)
    min_len = min(len(a1), len(b1))
    sim_same = float(np.mean(np.sum(a1[:min_len] * a2[:min_len], axis=1)))
    sim_diff = float(np.mean(np.sum(a1[:min_len] * b1[:min_len], axis=1)))
    assert sim_same > 0.99
    assert sim_diff < 0.75


def test_mfcc_rejects_too_short_or_invalid_audio():
    extractor = MFCCExtractor()
    with pytest.raises(ValueError):
        extractor.extract(np.zeros(50, dtype=np.float32))
    with pytest.raises(ValueError):
        extractor.extract(np.array([np.nan] * 800, dtype=np.float32))


def test_mfcc_handles_short_valid_utterance():
    extractor = MFCCExtractor()
    t = np.arange(800, dtype=np.float32) / 16000.0
    short = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    feats = extractor.extract(short)
    assert feats.shape[1] == 36
    assert feats.shape[0] >= 1
    assert np.all(np.isfinite(feats))
