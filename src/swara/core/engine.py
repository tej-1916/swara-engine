"""Independent offline facade wiring preprocessing, features, memory, DTW, parser, and grid."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from swara.core.audio import (
    TARGET_SAMPLE_RATE,
    detect_speech_segments,
    load_audio,
    preprocess_audio,
    trim_silence_vad,
)
from swara.core.decoder import ConnectedWordDecoder, DecodedToken, DecoderConfig
from swara.core.executor import ExecutionResult, VirtualGridExecutor
from swara.core.features import FeatureExtractor, MFCCExtractor
from swara.core.grammar import CompositionalParser, ParseError, flatten_ast, format_ast
from swara.core.memory import AttachmentBias, SemanticRole, VocabularyMemory, WordEntry


class RecognitionOutcome(BaseModel):
    """End-to-end recognition, parse, and optional execution result."""

    accepted: bool
    tokens: list[DecodedToken]
    ast_repr: str | None = None
    actions: list[str] = []
    execution: ExecutionResult | None = None
    overall_confidence: float = 0.0
    reject_reason: str | None = None
    total_latency_ms: float = 0.0
    extractor_name: str


class SwaraEngine:
    """Pure offline speech learning engine with interchangeable FeatureExtractor."""

    def __init__(
        self,
        store_dir: Path | str = "var/swara_store",
        *,
        extractor: FeatureExtractor | None = None,
        decoder_config: DecoderConfig | None = None,
        grid_size: tuple[int, int] = (5, 5),
        grid_start: tuple[int, int] = (2, 2),
    ) -> None:
        self.extractor: FeatureExtractor = extractor or MFCCExtractor()
        self.memory = VocabularyMemory(store_dir)
        self.decoder = ConnectedWordDecoder(decoder_config)
        self.parser = CompositionalParser()
        self.executor = VirtualGridExecutor(
            width=grid_size[0], height=grid_size[1], start=grid_start
        )

    def _extract_enrollment_template(self, audio_16k: np.ndarray) -> np.ndarray:
        processed = preprocess_audio(audio_16k, sample_rate=TARGET_SAMPLE_RATE)
        trimmed = trim_silence_vad(processed, sample_rate=TARGET_SAMPLE_RATE)
        if trimmed.size == 0:
            raise ValueError("No speech detected in enrollment demonstration")
        return self.extractor.extract(trimmed)

    def teach_arrays(
        self,
        *,
        label: str,
        semantic_role: SemanticRole,
        audios_16k: list[np.ndarray],
        action: str | None = None,
        repeat: int | None = None,
        attachment: AttachmentBias = "nearest",
    ) -> WordEntry:
        templates = [self._extract_enrollment_template(a) for a in audios_16k]
        return self.memory.enroll(
            label=label,
            semantic_role=semantic_role,
            action=action,
            repeat=repeat,
            attachment=attachment,
            templates=templates,
            extractor_name=self.extractor.name,
        )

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
        audios = [load_audio(p) for p in wav_paths]
        return self.teach_arrays(
            label=label,
            semantic_role=semantic_role,
            audios_16k=audios,
            action=action,
            repeat=repeat,
            attachment=attachment,
        )

    def add_example_array(self, identifier: str, audio_16k: np.ndarray) -> WordEntry:
        template = self._extract_enrollment_template(audio_16k)
        return self.memory.add_example(identifier, template, extractor_name=self.extractor.name)

    def add_example_file(self, identifier: str, wav_path: Path | str) -> WordEntry:
        return self.add_example_array(identifier, load_audio(wav_path))

    def remove_word(self, identifier: str) -> bool:
        return self.memory.remove(identifier)

    def list_words(self) -> list[WordEntry]:
        return self.memory.list_words()

    def recognize_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        *,
        execute: bool = False,
    ) -> RecognitionOutcome:
        t0 = time.perf_counter()
        processed = preprocess_audio(audio, sample_rate=sample_rate)
        segments = detect_speech_segments(processed, sample_rate=TARGET_SAMPLE_RATE)
        if not segments:
            return RecognitionOutcome(
                accepted=False,
                tokens=[],
                reject_reason="no_speech_detected",
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                extractor_name=self.extractor.name,
            )

        all_tokens: list[DecodedToken] = []
        frame_offset = 0
        first_reject_reason: str | None = None
        any_rejected = False

        for start_s, end_s in segments:
            seg_audio = processed[start_s:end_s]
            feats = self.extractor.extract(seg_audio)
            res = self.decoder.decode(feats, self.memory, extractor_name=self.extractor.name)
            if not res.accepted:
                any_rejected = True
                if first_reject_reason is None:
                    first_reject_reason = res.reject_reason or "segment_rejected"
            for tok in res.tokens:
                all_tokens.append(
                    tok.model_copy(
                        update={
                            "start_frame": tok.start_frame + frame_offset,
                            "end_frame": tok.end_frame + frame_offset,
                        }
                    )
                )
            frame_offset += feats.shape[0]

        if any_rejected or not all_tokens or any(t.is_unknown for t in all_tokens):
            return RecognitionOutcome(
                accepted=False,
                tokens=all_tokens,
                overall_confidence=0.0,
                reject_reason=first_reject_reason or "unknown_word_detected",
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                extractor_name=self.extractor.name,
            )

        try:
            ast_node = self.parser.parse(all_tokens, self.memory)
            actions = flatten_ast(ast_node)
            ast_repr = format_ast(ast_node)
        except ParseError as exc:
            return RecognitionOutcome(
                accepted=False,
                tokens=all_tokens,
                overall_confidence=0.0,
                reject_reason=f"parse_error: {exc}",
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                extractor_name=self.extractor.name,
            )

        execution = self.executor.execute(actions) if execute else None
        conf = min(tok.score for tok in all_tokens)
        return RecognitionOutcome(
            accepted=True,
            tokens=all_tokens,
            ast_repr=ast_repr,
            actions=actions,
            execution=execution,
            overall_confidence=float(max(0.0, min(1.0, conf))),
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            extractor_name=self.extractor.name,
        )

    def recognize_file(
        self,
        wav_path: Path | str,
        *,
        execute: bool = False,
    ) -> RecognitionOutcome:
        return self.recognize_audio(
            load_audio(wav_path), sample_rate=TARGET_SAMPLE_RATE, execute=execute
        )
