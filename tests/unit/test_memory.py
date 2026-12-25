"""Unit tests for persistent SQLite + NPZ VocabularyMemory and corruption guards."""

from __future__ import annotations

import numpy as np
import pytest

from swara.core.memory import VocabularyCorruptionError, VocabularyMemory


def _dummy_templates(
    n: int = 1, frames: int = 30, dim: int = 39, seed: int = 0
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    mats = []
    for _ in range(n):
        m = rng.normal(size=(frames, dim)).astype(np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        mats.append(m)
    return mats


def test_enroll_persist_reload_and_remove(tmp_path):
    mem = VocabularyMemory(tmp_path / "store")
    t1 = _dummy_templates(2, seed=1)
    entry = mem.enroll(
        label="TokenA",
        semantic_role="action",
        action="move_right",
        templates=t1,
        extractor_name="mfcc-39-cmvn",
    )
    assert entry.example_count == 2
    assert entry.feature_dim == 39

    # Reload in a brand-new instance simulating process restart.
    reloaded = VocabularyMemory(tmp_path / "store")
    words = reloaded.list_words()
    assert len(words) == 1
    assert words[0].label == "TokenA"
    loaded_templates = reloaded.get_templates(words[0].word_id)
    assert len(loaded_templates) == 2
    assert np.allclose(loaded_templates[0], t1[0], atol=1e-3)

    # Remove word and verify persistence.
    assert reloaded.remove("TokenA") is True
    assert VocabularyMemory(tmp_path / "store").list_words() == []


def test_enforces_one_to_five_demonstrations(tmp_path):
    mem = VocabularyMemory(tmp_path / "store")
    with pytest.raises(ValueError):
        mem.enroll(
            label="Empty",
            semantic_role="action",
            action="move_up",
            templates=[],
            extractor_name="mfcc-39",
        )

    with pytest.raises(ValueError):
        mem.enroll(
            label="TooMany",
            semantic_role="action",
            action="move_up",
            templates=_dummy_templates(6),
            extractor_name="mfcc-39",
        )

    mem.enroll(
        label="Grow",
        semantic_role="action",
        action="move_left",
        templates=_dummy_templates(4),
        extractor_name="mfcc-39",
    )
    updated = mem.add_example("Grow", _dummy_templates(1, seed=9)[0], extractor_name="mfcc-39")
    assert updated.example_count == 5

    with pytest.raises(ValueError):
        mem.add_example("Grow", _dummy_templates(1, seed=10)[0], extractor_name="mfcc-39")


def test_detects_corrupted_sqlite_and_missing_npz(tmp_path):
    store = tmp_path / "bad_sqlite"
    store.mkdir()
    (store / "vocab.sqlite3").write_bytes(b"corrupted database bytes")
    with pytest.raises(VocabularyCorruptionError):
        VocabularyMemory(store)

    store2 = tmp_path / "missing_npz"
    mem = VocabularyMemory(store2)
    mem.enroll(
        label="Orphan",
        semantic_role="action",
        action="move_down",
        templates=_dummy_templates(1),
        extractor_name="mfcc-39",
    )
    (store2 / "templates.npz").unlink()
    with pytest.raises(VocabularyCorruptionError):
        VocabularyMemory(store2).check_integrity()


def test_rejects_mismatched_extractor_dimension_or_nan(tmp_path):
    mem = VocabularyMemory(tmp_path / "store")
    mem.enroll(
        label="Base",
        semantic_role="action",
        action="move_right",
        templates=_dummy_templates(1, dim=39),
        extractor_name="mfcc-39",
    )
    with pytest.raises(ValueError):
        mem.add_example("Base", _dummy_templates(1, dim=768)[0], extractor_name="mhubert-768")

    bad = _dummy_templates(1, dim=39)[0]
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        mem.enroll(
            label="NaN",
            semantic_role="action",
            action="move_up",
            templates=[bad],
            extractor_name="mfcc-39",
        )
