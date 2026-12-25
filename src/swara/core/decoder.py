"""One-pass connected-word subsequence DTW decoder with <UNK> and margin gates."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from swara.core.memory import SemanticRole, VocabularyMemory, WordEntry


class DecoderConfig(BaseModel):
    """Tunable thresholds for connected-word DTW decoding and open-set rejection."""

    accept_threshold: float = Field(default=0.55, ge=-1.0, le=1.0)
    margin_threshold: float = Field(default=0.05, ge=0.0, le=2.0)
    unk_frame_score: float = Field(default=0.45, ge=-1.0, le=1.0)
    transition_penalty: float = Field(default=0.45, ge=0.0)
    stay_penalty: float = Field(default=0.05, ge=0.0)
    skip_penalty: float = Field(default=0.10, ge=0.0)
    dtw_weight: float = Field(default=0.75, ge=0.0, le=1.0)
    min_warp_ratio: float = Field(default=0.45, gt=0.0)
    max_warp_ratio: float = Field(default=2.25, gt=0.0)
    # 10 frames (100 ms at 100 Hz) filters edge fade blips while keeping real words (>150 ms).
    min_segment_frames: int = Field(default=10, ge=1)


class DecodedToken(BaseModel):
    """Single decoded word span or <UNKNOWN> rejection token."""

    word_id: str | None
    label: str
    semantic_role: SemanticRole | None
    start_frame: int
    end_frame: int
    dtw_score: float
    pooled_score: float
    score: float
    margin: float
    runner_up_label: str | None
    is_unknown: bool
    reject_reason: str | None = None


class DecodeResult(BaseModel):
    """Full utterance decoding result."""

    tokens: list[DecodedToken]
    accepted: bool
    overall_confidence: float
    reject_reason: str | None = None
    latency_ms: float = 0.0


@dataclass(slots=True)
class _TemplateSlot:
    word_id: str
    template_idx: int
    sim: np.ndarray  # [T, S]


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def _temporal_pyramid_pool(seq: np.ndarray, bins: int = 3) -> np.ndarray:
    """Pool frames into L2-normalized temporal thirds to keep order & survive CMVN zero-mean."""
    t_len, dim = seq.shape
    if t_len == 0:
        return np.zeros(dim * bins, dtype=np.float32)
    edges = np.linspace(0, t_len, bins + 1, dtype=int)
    parts: list[np.ndarray] = []
    for i in range(bins):
        start, end = int(edges[i]), int(edges[i + 1])
        chunk = (
            seq[start:end]
            if end > start
            else seq[min(start, t_len - 1) : min(start, t_len - 1) + 1]
        )
        parts.append(np.mean(chunk, axis=0))
    return _l2_normalize_vec(np.concatenate(parts, axis=0)).astype(np.float32)


def _symmetric_dtw_similarity(
    sim: np.ndarray,
    stay_penalty: float = 0.05,
    skip_penalty: float = 0.10,
) -> float:
    """Compute 1 - normalized min-cost DTW distance along (0,0)->(T-1,S-1)."""
    t_len, s_len = sim.shape
    if t_len == 0 or s_len == 0:
        return -1.0
    # Minimize nonnegative cosine cost (1 - sim) so extra warp steps never inflate similarity.
    cost = 1.0 - np.clip(sim, -1.0, 1.0)
    pos_inf = 1e12
    dp = np.full((t_len, s_len), pos_inf, dtype=np.float64)
    steps = np.zeros((t_len, s_len), dtype=np.int32)
    dp[0, 0] = float(cost[0, 0])
    steps[0, 0] = 1

    for t in range(t_len):
        for s in range(s_len):
            if t == 0 and s == 0:
                continue
            best_val = pos_inf
            best_step = 1
            if t > 0 and s > 0:
                v = dp[t - 1, s - 1]
                if v < best_val:
                    best_val = v
                    best_step = steps[t - 1, s - 1] + 1
            if t > 0:
                v = dp[t - 1, s] + stay_penalty
                if v < best_val:
                    best_val = v
                    best_step = steps[t - 1, s] + 1
            if s > 0:
                v = dp[t, s - 1] + skip_penalty
                if v < best_val:
                    best_val = v
                    best_step = steps[t, s - 1] + 1
            dp[t, s] = best_val + float(cost[t, s])
            steps[t, s] = best_step

    mean_cost = float(dp[t_len - 1, s_len - 1] / max(1, int(steps[t_len - 1, s_len - 1])))
    return float(1.0 - mean_cost)


class ConnectedWordDecoder:
    """Decodes isolated or continuous multi-word commands via connected-word DTW."""

    def __init__(self, config: DecoderConfig | None = None) -> None:
        self.config = config or DecoderConfig()

    def _score_word_on_span(
        self,
        span_feats: np.ndarray,
        word_templates: list[np.ndarray],
    ) -> tuple[float, float, float, float]:
        """Return (combined_score, best_dtw, best_pooled, best_warp_ratio) for a word."""
        cfg = self.config
        span_pool = _temporal_pyramid_pool(span_feats)
        best_combined = -1.0
        best_dtw = -1.0
        best_pooled = -1.0
        best_ratio = 1.0

        for tmpl in word_templates:
            ratio = span_feats.shape[0] / float(tmpl.shape[0])
            sim = span_feats @ tmpl.T
            dtw_s = _symmetric_dtw_similarity(sim, cfg.stay_penalty, cfg.skip_penalty)
            tmpl_pool = _temporal_pyramid_pool(tmpl)
            pooled_s = float(np.dot(span_pool, tmpl_pool))
            combined = cfg.dtw_weight * dtw_s + (1.0 - cfg.dtw_weight) * pooled_s
            if ratio < cfg.min_warp_ratio or ratio > cfg.max_warp_ratio:
                combined -= 0.5
            if combined > best_combined:
                best_combined = combined
                best_dtw = dtw_s
                best_pooled = pooled_s
                best_ratio = ratio

        return best_combined, best_dtw, best_pooled, best_ratio

    def _connected_dp_segment(
        self,
        features: np.ndarray,
        templates_by_word: dict[str, list[np.ndarray]],
    ) -> list[tuple[str | None, int, int]]:
        """Run one-pass min-cost level-building DP returning [(word_id_or_None, start, end)]."""
        cfg = self.config
        t_len = features.shape[0]
        slots: list[_TemplateSlot] = []
        for word_id, tmpls in templates_by_word.items():
            for idx, tmpl in enumerate(tmpls):
                sim_mat = np.clip(features @ tmpl.T, -1.0, 1.0)
                cost_mat = (1.0 - sim_mat).astype(np.float64)
                slots.append(_TemplateSlot(word_id=word_id, template_idx=idx, sim=cost_mat))

        n_slots = len(slots)
        pos_inf = 1e12
        unk_cost = 1.0 - float(cfg.unk_frame_score)

        # Per-slot DP state over template frames s (minimizing cumulative cosine cost).
        dp_prev: list[np.ndarray] = [
            np.full(s.sim.shape[1], pos_inf, dtype=np.float64) for s in slots
        ]
        bp_slot_entry_t: list[np.ndarray] = [
            np.full(s.sim.shape[1], -1, dtype=np.int32) for s in slots
        ]

        best_end_cost = np.full(t_len, pos_inf, dtype=np.float64)
        best_end_kind = np.full(t_len, -1, dtype=np.int32)  # -1 = <UNK>, >=0 = slot index
        best_end_start = np.zeros(t_len, dtype=np.int32)

        for t in range(t_len):
            # Candidate 1: stay in / enter <UNK> garbage state.
            c_unk = unk_cost if t == 0 else best_end_cost[t - 1] + unk_cost
            best_end_cost[t] = c_unk
            best_end_kind[t] = -1
            best_end_start[t] = t

            # Candidate 2: advance all word template slots.
            for k in range(n_slots):
                cost_row = slots[k].sim[t]
                s_len = cost_row.shape[0]
                curr = np.full(s_len, pos_inf, dtype=np.float64)
                curr_entry = np.full(s_len, -1, dtype=np.int32)
                prev = dp_prev[k]
                prev_entry = bp_slot_entry_t[k]

                # s == 0: start new word occurrence or stay on frame 0.
                if t == 0:
                    curr[0] = float(cost_row[0])
                    curr_entry[0] = 0
                else:
                    enter_val = best_end_cost[t - 1] + cfg.transition_penalty
                    stay_val = prev[0] + cfg.stay_penalty
                    if stay_val <= enter_val:
                        curr[0] = stay_val + float(cost_row[0])
                        curr_entry[0] = prev_entry[0]
                    else:
                        curr[0] = enter_val + float(cost_row[0])
                        curr_entry[0] = t

                # s >= 1: vectorized within-word transitions (diag, stay, skip-1).
                if t > 0 and s_len > 1:
                    diag = prev[:-1]
                    stay = prev[1:] + cfg.stay_penalty
                    best_trans = np.minimum(diag, stay)
                    entry_s = np.where(diag <= stay, prev_entry[:-1], prev_entry[1:])

                    if s_len > 2:
                        skip = prev[:-2] + cfg.skip_penalty
                        use_skip = skip < best_trans[1:]
                        best_trans[1:] = np.where(use_skip, skip, best_trans[1:])
                        entry_s[1:] = np.where(use_skip, prev_entry[:-2], entry_s[1:])

                    curr[1:] = best_trans + cost_row[1:]
                    curr_entry[1:] = entry_s

                dp_prev[k] = curr
                bp_slot_entry_t[k] = curr_entry

                end_val = float(curr[s_len - 1])
                if end_val < best_end_cost[t]:
                    best_end_cost[t] = end_val
                    best_end_kind[t] = k
                    best_end_start[t] = int(curr_entry[s_len - 1])

        # Backtrack word/UNK segmentations from t_len - 1 down to 0.
        raw_spans: list[tuple[str | None, int, int]] = []
        t = t_len - 1
        while t >= 0:
            kind = int(best_end_kind[t])
            start_t = int(best_end_start[t])
            word_id = None if kind == -1 else slots[kind].word_id
            raw_spans.append((word_id, start_t, t + 1))
            t = start_t - 1
        raw_spans.reverse()

        # Merge contiguous <UNK> frames into unified spans.
        merged: list[tuple[str | None, int, int]] = []
        for wid, s, e in raw_spans:
            if wid is None and merged and merged[-1][0] is None:
                merged[-1] = (None, merged[-1][1], e)
            else:
                merged.append((wid, s, e))
        return merged

    def decode(
        self,
        features: np.ndarray,
        memory: VocabularyMemory,
        *,
        extractor_name: str | None = None,
    ) -> DecodeResult:
        """Decode [T, D] L2-normalized features into verified tokens or reject cleanly."""
        t0 = time.perf_counter()
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("Decoder expects a non-empty finite 2D [T, D] feature matrix")

        entries = memory.list_words()
        if not entries:
            return DecodeResult(
                tokens=[],
                accepted=False,
                overall_confidence=0.0,
                reject_reason="vocabulary_empty",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        entries_by_id: dict[str, WordEntry] = {e.word_id: e for e in entries}
        templates_by_word = memory.get_all_templates(extractor_name=extractor_name)
        spans = self._connected_dp_segment(arr, templates_by_word)

        tokens: list[DecodedToken] = []
        cfg = self.config
        for wid, start_f, end_f in spans:
            span_len = end_f - start_f
            # Ignore tiny 1-3 frame <UNK> edge blips inside otherwise clean word boundaries.
            if wid is None and span_len < cfg.min_segment_frames and len(spans) > 1:
                continue

            span_feats = arr[start_f:end_f]
            if wid is None:
                tokens.append(
                    DecodedToken(
                        word_id=None,
                        label="<UNKNOWN>",
                        semantic_role=None,
                        start_frame=start_f,
                        end_frame=end_f,
                        dtw_score=0.0,
                        pooled_score=0.0,
                        score=0.0,
                        margin=0.0,
                        runner_up_label=None,
                        is_unknown=True,
                        reject_reason="unmatched_garbage_span",
                    )
                )
                continue

            # Score ALL enrolled words on this span to compute runner-up margin honestly.
            scored: list[tuple[float, float, float, float, WordEntry]] = []
            for cand_id, cand_tmpls in templates_by_word.items():
                comb, dtw_s, pool_s, ratio = self._score_word_on_span(span_feats, cand_tmpls)
                scored.append((comb, dtw_s, pool_s, ratio, entries_by_id[cand_id]))
            scored.sort(key=lambda item: item[0], reverse=True)

            best_comb, best_dtw, best_pool, best_ratio, best_entry = scored[0]
            runner_up_label = scored[1][4].label if len(scored) > 1 else None
            margin = (best_comb - scored[1][0]) if len(scored) > 1 else best_comb

            reject_reason: str | None = None
            if span_len < cfg.min_segment_frames:
                reject_reason = "segment_too_short"
            elif best_ratio < cfg.min_warp_ratio or best_ratio > cfg.max_warp_ratio:
                reject_reason = "duration_warp_out_of_bounds"
            elif best_comb < cfg.accept_threshold:
                reject_reason = "below_accept_threshold"
            elif len(scored) > 1 and margin < cfg.margin_threshold:
                reject_reason = "ambiguous_runner_up_margin"

            is_unk = reject_reason is not None
            tokens.append(
                DecodedToken(
                    word_id=None if is_unk else best_entry.word_id,
                    label="<UNKNOWN>" if is_unk else best_entry.label,
                    semantic_role=None if is_unk else best_entry.semantic_role,
                    start_frame=start_f,
                    end_frame=end_f,
                    dtw_score=float(best_dtw),
                    pooled_score=float(best_pool),
                    score=float(best_comb),
                    margin=float(margin),
                    runner_up_label=runner_up_label,
                    is_unknown=is_unk,
                    reject_reason=reject_reason,
                )
            )

        if not tokens:
            return DecodeResult(
                tokens=[],
                accepted=False,
                overall_confidence=0.0,
                reject_reason="no_valid_segments",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        unknown_tokens = [tok for tok in tokens if tok.is_unknown]
        accepted = len(unknown_tokens) == 0
        overall_conf = min(tok.score for tok in tokens) if accepted else 0.0
        reason = None if accepted else (unknown_tokens[0].reject_reason or "unknown_word_detected")

        return DecodeResult(
            tokens=tokens,
            accepted=accepted,
            overall_confidence=float(max(0.0, min(1.0, overall_conf))),
            reject_reason=reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
