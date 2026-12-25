"""Persistent VocabularyMemory backed by SQLite metadata and atomic NPZ templates."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

SemanticRole = Literal["action", "multiplier", "invert", "combinator"]
AttachmentBias = Literal["prefix", "postfix", "nearest"]

MIN_EXAMPLES = 1
MAX_EXAMPLES = 5
VALID_ACTIONS = frozenset(
    {
        "move_right",
        "move_left",
        "move_up",
        "move_down",
        "reset",
        "stay",
    }
)


class VocabularyCorruptionError(RuntimeError):
    """Raised when SQLite metadata or NPZ template storage is corrupted or inconsistent."""


class WordEntry(BaseModel):
    """Metadata record for an enrolled spoken word."""

    word_id: str
    label: str = Field(min_length=1, max_length=64)
    semantic_role: SemanticRole
    action: str | None = None
    repeat: int | None = Field(default=None, ge=1, le=16)
    attachment: AttachmentBias = "nearest"
    extractor_name: str
    feature_dim: int = Field(gt=0)
    example_count: int = Field(ge=MIN_EXAMPLES, le=MAX_EXAMPLES)
    created_at: str


def _validate_template(template: np.ndarray, expected_dim: int | None = None) -> np.ndarray:
    arr = np.asarray(template, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Template must be non-empty 2D [T, D] array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Template contains NaN or Inf values")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(
            f"Template feature dim mismatch: got {arr.shape[1]}, expected {expected_dim}"
        )
    return arr


def _validate_binding(
    semantic_role: SemanticRole,
    action: str | None,
    repeat: int | None,
) -> None:
    if semantic_role == "action":
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action '{action}'; expected one of {sorted(VALID_ACTIONS)}")
    elif semantic_role == "multiplier" and (repeat is None or repeat < 1 or repeat > 16):
        raise ValueError(f"Multiplier role requires repeat in [1, 16], got {repeat!r}")


class VocabularyMemory:
    """Stores learned words (1-5 templates each) with SQLite + atomic NPZ persistence."""

    def __init__(self, store_dir: Path | str, *, max_examples: int = MAX_EXAMPLES) -> None:
        self.store_dir = Path(store_dir)
        self.max_examples = max_examples
        self.db_path = self.store_dir / "vocab.sqlite3"
        self.npz_path = self.store_dir / "templates.npz"
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.DatabaseError as exc:
            raise VocabularyCorruptionError(
                f"Failed to open SQLite store '{self.db_path}': {exc}"
            ) from exc

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS words (
                        word_id TEXT PRIMARY KEY,
                        label TEXT NOT NULL UNIQUE,
                        semantic_role TEXT NOT NULL,
                        binding_json TEXT NOT NULL,
                        extractor_name TEXT NOT NULL,
                        feature_dim INTEGER NOT NULL,
                        example_count INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                # Touch schema to catch non-SQLite garbage files eagerly.
                conn.execute("SELECT COUNT(*) FROM words").fetchone()
        except sqlite3.DatabaseError as exc:
            raise VocabularyCorruptionError(
                f"Corrupted vocabulary database '{self.db_path}': {exc}"
            ) from exc

    def _load_all_arrays(self) -> dict[str, np.ndarray]:
        if not self.npz_path.exists():
            return {}
        try:
            with np.load(self.npz_path, allow_pickle=False) as archive:
                return {key: archive[key].astype(np.float32) for key in archive.files}
        except Exception as exc:
            raise VocabularyCorruptionError(
                f"Corrupted template archive '{self.npz_path}': {exc}"
            ) from exc

    def _save_all_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix="templates_", suffix=".npz", dir=self.store_dir)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("wb") as fh:
                np.savez(fh, **arrays)
            os.replace(tmp_path, self.npz_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> WordEntry:
        try:
            binding = json.loads(row["binding_json"])
            return WordEntry(
                word_id=row["word_id"],
                label=row["label"],
                semantic_role=row["semantic_role"],
                action=binding.get("action"),
                repeat=binding.get("repeat"),
                attachment=binding.get("attachment", "nearest"),
                extractor_name=row["extractor_name"],
                feature_dim=row["feature_dim"],
                example_count=row["example_count"],
                created_at=row["created_at"],
            )
        except (KeyError, TypeError, json.JSONDecodeError, ValidationError) as exc:
            raise VocabularyCorruptionError(f"Malformed word row in SQLite: {exc}") from exc

    def list_words(self) -> list[WordEntry]:
        try:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM words ORDER BY created_at, label").fetchall()
        except sqlite3.DatabaseError as exc:
            raise VocabularyCorruptionError(f"Database read error: {exc}") from exc
        return [self._row_to_entry(row) for row in rows]

    def get(self, identifier: str) -> WordEntry | None:
        """Look up a word by either word_id or case-insensitive label."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM words WHERE word_id = ? OR LOWER(label) = LOWER(?)",
                    (identifier, identifier),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise VocabularyCorruptionError(f"Database read error: {exc}") from exc
        return self._row_to_entry(row) if row is not None else None

    def get_templates(self, identifier: str) -> list[np.ndarray]:
        entry = self.get(identifier)
        if entry is None:
            raise KeyError(f"Word not found: {identifier}")
        arrays = self._load_all_arrays()
        templates: list[np.ndarray] = []
        for idx in range(entry.example_count):
            key = f"{entry.word_id}__{idx}"
            if key not in arrays:
                raise VocabularyCorruptionError(
                    f"Missing template '{key}' for word '{entry.label}' in {self.npz_path}"
                )
            arr = arrays[key]
            if arr.ndim != 2 or arr.shape[1] != entry.feature_dim or not np.all(np.isfinite(arr)):
                raise VocabularyCorruptionError(f"Corrupted template tensor '{key}'")
            templates.append(arr)
        return templates

    def get_all_templates(
        self, *, extractor_name: str | None = None
    ) -> dict[str, list[np.ndarray]]:
        """Load templates for all enrolled words (validating extractor compatibility)."""
        entries = self.list_words()
        if not entries:
            return {}
        arrays = self._load_all_arrays()
        result: dict[str, list[np.ndarray]] = {}
        for entry in entries:
            if extractor_name is not None and entry.extractor_name != extractor_name:
                raise ValueError(
                    f"Word '{entry.label}' uses extractor '{entry.extractor_name}', "
                    f"incompatible with active '{extractor_name}'"
                )
            word_templates: list[np.ndarray] = []
            for idx in range(entry.example_count):
                key = f"{entry.word_id}__{idx}"
                if key not in arrays:
                    raise VocabularyCorruptionError(f"Missing template '{key}' for '{entry.label}'")
                arr = arrays[key]
                if (
                    arr.ndim != 2
                    or arr.shape[1] != entry.feature_dim
                    or not np.all(np.isfinite(arr))
                ):
                    raise VocabularyCorruptionError(f"Corrupted template tensor '{key}'")
                word_templates.append(arr)
            result[entry.word_id] = word_templates
        return result

    def check_integrity(self) -> None:
        """Verify SQLite metadata and NPZ template arrays are consistent and finite."""
        entries = self.list_words()
        arrays = self._load_all_arrays()
        expected_keys: set[str] = set()
        for entry in entries:
            for idx in range(entry.example_count):
                key = f"{entry.word_id}__{idx}"
                expected_keys.add(key)
                if key not in arrays:
                    raise VocabularyCorruptionError(
                        f"Missing template '{key}' for word '{entry.label}'"
                    )
                arr = arrays[key]
                if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != entry.feature_dim:
                    raise VocabularyCorruptionError(
                        f"Shape mismatch '{key}': {arr.shape} vs dim {entry.feature_dim}"
                    )
                if not np.all(np.isfinite(arr)):
                    raise VocabularyCorruptionError(f"Template '{key}' contains NaN/Inf")
        orphans = set(arrays.keys()) - expected_keys
        if orphans:
            raise VocabularyCorruptionError(f"Orphan template keys in NPZ: {sorted(orphans)}")

    def enroll(
        self,
        *,
        label: str,
        semantic_role: SemanticRole,
        templates: list[np.ndarray],
        extractor_name: str,
        action: str | None = None,
        repeat: int | None = None,
        attachment: AttachmentBias = "nearest",
    ) -> WordEntry:
        """Enroll a new word with 1-5 template sequences."""
        clean_label = label.strip()
        if not clean_label:
            raise ValueError("Word label cannot be empty")
        if len(templates) < MIN_EXAMPLES or len(templates) > self.max_examples:
            raise ValueError(
                f"Expected {MIN_EXAMPLES}-{self.max_examples} examples, got {len(templates)}"
            )
        _validate_binding(semantic_role, action, repeat)
        if self.get(clean_label) is not None:
            raise ValueError(
                f"Word '{clean_label}' already exists; use add_example or remove first"
            )

        first = _validate_template(templates[0])
        dim = int(first.shape[1])
        validated = [first] + [_validate_template(t, expected_dim=dim) for t in templates[1:]]

        word_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(UTC).isoformat()
        binding = {"action": action, "repeat": repeat, "attachment": attachment}

        arrays = self._load_all_arrays()
        for idx, mat in enumerate(validated):
            arrays[f"{word_id}__{idx}"] = mat.astype(np.float32)
        self._save_all_arrays(arrays)

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO words (
                        word_id, label, semantic_role, binding_json,
                        extractor_name, feature_dim, example_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        word_id,
                        clean_label,
                        semantic_role,
                        json.dumps(binding),
                        extractor_name,
                        dim,
                        len(validated),
                        created_at,
                    ),
                )
        except Exception:
            # Roll back NPZ keys on SQLite write failure.
            for idx in range(len(validated)):
                arrays.pop(f"{word_id}__{idx}", None)
            self._save_all_arrays(arrays)
            raise

        return WordEntry(
            word_id=word_id,
            label=clean_label,
            semantic_role=semantic_role,
            action=action,
            repeat=repeat,
            attachment=attachment,
            extractor_name=extractor_name,
            feature_dim=dim,
            example_count=len(validated),
            created_at=created_at,
        )

    def add_example(
        self, identifier: str, template: np.ndarray, *, extractor_name: str
    ) -> WordEntry:
        """Append one additional demonstration (up to max_examples=5) to an existing word."""
        entry = self.get(identifier)
        if entry is None:
            raise KeyError(f"Word not found: {identifier}")
        if entry.extractor_name != extractor_name:
            raise ValueError(
                f"Extractor mismatch for '{entry.label}': got '{extractor_name}', "
                f"expected '{entry.extractor_name}'"
            )
        if entry.example_count >= self.max_examples:
            raise ValueError(
                f"Word '{entry.label}' already has the maximum of {self.max_examples} examples"
            )

        mat = _validate_template(template, expected_dim=entry.feature_dim)
        new_count = entry.example_count + 1
        key = f"{entry.word_id}__{entry.example_count}"

        arrays = self._load_all_arrays()
        arrays[key] = mat.astype(np.float32)
        self._save_all_arrays(arrays)

        try:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE words SET example_count = ? WHERE word_id = ?",
                    (new_count, entry.word_id),
                )
        except Exception:
            arrays.pop(key, None)
            self._save_all_arrays(arrays)
            raise

        return entry.model_copy(update={"example_count": new_count})

    def remove(self, identifier: str) -> bool:
        """Remove a word and all of its stored templates. Returns True if deleted."""
        entry = self.get(identifier)
        if entry is None:
            return False

        arrays = self._load_all_arrays()
        for idx in range(entry.example_count):
            arrays.pop(f"{entry.word_id}__{idx}", None)
        self._save_all_arrays(arrays)

        with self._connect() as conn:
            conn.execute("DELETE FROM words WHERE word_id = ?", (entry.word_id,))
        return True
