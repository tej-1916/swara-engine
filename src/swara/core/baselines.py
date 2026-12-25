"""Neural pooled-prototype baseline (utterance pooling + pause split, no connected DTW)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from swara.core.audio import (
    TARGET_SAMPLE_RATE,
    detect_speech_segments,
    load_audio,
    preprocess_audio,
)
from swara.core.decoder import DecodedToken, DecoderConfig
from swara.core.engine import RecognitionOutcome
from swara.core.executor import VirtualGridExecutor
from swara.core.features import FeatureExtractor
from swara.core.grammar import CompositionalParser, ParseError, flatten_ast, format_ast
from swara.core.memory import AttachmentBias, SemanticRole, VocabularyMemory, WordEntry


def _pool_unit(seq: np.ndarray) -> np.ndarray:
    vec = np.mean(seq, axis=0, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    return (vec / max(norm, 1e-8)).astype(np.float32)


class PooledPrototypeEngine:
    """Baseline comparing utterance mean-pooling against connected-word DTW decoding."""

    def __init__(
        self,
        store_dir: Path | str,
        extractor: FeatureExtractor,
        *,
        decoder_config: DecoderConfig | None = None,
    ) -> None:
        self.extractor = extractor
        self.memory = VocabularyMemory(store_dir)
        self.config = decoder_config or DecoderConfig()
        self.parser = CompositionalParser()
        self.executor = VirtualGridExecutor()

    def teach_files(
        self,
        *,
        label: str,
        semantic_role: SemanticRole,
        wav_paths: list[Path | str],
        action: str | None = None,
        repeat: int | None = None,
        attachment: AttachmentBias = "nearest",
    ) -> WordEntry:
        templates: list[np.ndarray] = []
        for p in wav_paths:
            audio = load_audio(p)
            segs = detect_speech_segments(audio, sample_rate=TARGET_SAMPLE_RATE)
            if not segs:
                raise ValueError(f"No speech detected in '{p}'")
            trimmed = audio[segs[0][0] : segs[-1][1]]
            templates.append(self.extractor.extract(trimmed))
        return self.memory.enroll(
            label=label,
            semantic_role=semantic_role,
            action=action,
            repeat=repeat,
            attachment=attachment,
            templates=templates,
            extractor_name=self.extractor.name,
        )

    def _classify_segment(
        self,
        feats: np.ndarray,
        entries: list[WordEntry],
        templates_by_word: dict[str, list[np.ndarray]],
        start_frame: int,
    ) -> DecodedToken:
        q_vec = _pool_unit(feats)
        scored: list[tuple[float, WordEntry]] = []
        for entry in entries:
            tmpls = templates_by_word[entry.word_id]
            centroid = _pool_unit(np.stack([_pool_unit(t) for t in tmpls], axis=0))
            sim = float(np.dot(q_vec, centroid))
            scored.append((sim, entry))
        scored.sort(key=lambda item: item[0], reverse=True)

        best_sim, best_entry = scored[0]
        runner_label = scored[1][1].label if len(scored) > 1 else None
        margin = (best_sim - scored[1][0]) if len(scored) > 1 else best_sim

        reject_reason: str | None = None
        if best_sim < self.config.accept_threshold:
            reject_reason = "below_accept_threshold"
        elif len(scored) > 1 and margin < self.config.margin_threshold:
            reject_reason = "ambiguous_runner_up_margin"

        is_unk = reject_reason is not None
        return DecodedToken(
            word_id=None if is_unk else best_entry.word_id,
            label="<UNKNOWN>" if is_unk else best_entry.label,
            semantic_role=None if is_unk else best_entry.semantic_role,
            start_frame=start_frame,
            end_frame=start_frame + feats.shape[0],
            dtw_score=best_sim,
            pooled_score=best_sim,
            score=best_sim,
            margin=margin,
            runner_up_label=runner_label,
            is_unknown=is_unk,
            reject_reason=reject_reason,
        )

    def recognize_file(self, wav_path: Path | str, *, execute: bool = False) -> RecognitionOutcome:
        t0 = time.perf_counter()
        audio = preprocess_audio(load_audio(wav_path), sample_rate=TARGET_SAMPLE_RATE)
        segs = detect_speech_segments(audio, sample_rate=TARGET_SAMPLE_RATE)
        if not segs:
            return RecognitionOutcome(
                accepted=False,
                tokens=[],
                reject_reason="no_speech_detected",
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                extractor_name=self.extractor.name,
            )

        entries = self.memory.list_words()
        if not entries:
            return RecognitionOutcome(
                accepted=False,
                tokens=[],
                reject_reason="vocabulary_empty",
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                extractor_name=self.extractor.name,
            )

        templates_by_word = self.memory.get_all_templates(extractor_name=self.extractor.name)
        tokens: list[DecodedToken] = []
        offset = 0
        for s, e in segs:
            feats = self.extractor.extract(audio[s:e])
            tokens.append(self._classify_segment(feats, entries, templates_by_word, offset))
            offset += feats.shape[0]

        if any(t.is_unknown for t in tokens):
            first_unk = next(t for t in tokens if t.is_unknown)
            return RecognitionOutcome(
                accepted=False,
                tokens=tokens,
                overall_confidence=0.0,
                reject_reason=first_unk.reject_reason or "unknown_word_detected",
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                extractor_name=self.extractor.name,
            )

        try:
            ast_node = self.parser.parse(tokens, self.memory)
            actions = flatten_ast(ast_node)
            ast_repr = format_ast(ast_node)
        except ParseError as exc:
            return RecognitionOutcome(
                accepted=False,
                tokens=tokens,
                overall_confidence=0.0,
                reject_reason=f"parse_error: {exc}",
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                extractor_name=self.extractor.name,
            )

        exe = self.executor.execute(actions) if execute else None
        conf = min(t.score for t in tokens)
        return RecognitionOutcome(
            accepted=True,
            tokens=tokens,
            ast_repr=ast_repr,
            actions=actions,
            execution=exe,
            overall_confidence=float(max(0.0, min(1.0, conf))),
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            extractor_name=self.extractor.name,
        )
