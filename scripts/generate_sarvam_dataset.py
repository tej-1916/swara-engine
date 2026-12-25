#!/usr/bin/env python3
"""Generate a budgeted (<=60 API calls) multi-language Sarvam TTS evaluation dataset.

Covers English (en-IN), Hindi (hi-IN), and Telugu (te-IN) with:
- Separate ``enroll``, ``dev``, and held-out ``eval`` splits.
- Strictly disjoint enrollment and evaluation speakers.
- All required categories: custom invented words, actions, modifiers, continuous
  combinations, paused combinations (stitched locally from eval WAVs with zero
  extra API cost), reversed modifier order, unknown words, mixed known+unknown,
  and acoustically confusable words.

Budget: 19 live API samples/lang * 3 langs = 57 + 1 smoke check = 58 <= 60 cap.
NOTE: Synthetic TTS audio is strictly separated from real human speech benchmarks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from swara.core.audio import TARGET_SAMPLE_RATE
from swara.sarvam.tts import (
    DEFAULT_TTS_MODEL,
    SarvamAPIError,
    SarvamAuthError,
    SarvamQuotaError,
    SarvamTTSClient,
    SarvamTTSConfig,
)

MAX_BUDGET_SAMPLES = 60

# Verified persona IDs from docs.sarvam.ai (bulbul:v4-flash).
DEFAULT_ENROLL_SPEAKERS = ("shubh_enhi_ads", "kavya_hi_conversational")
DEFAULT_EVAL_SPEAKERS = ("simran_en_customer", "ishita_hi_devotional")


@dataclass(frozen=True, slots=True)
class LanguagePack:
    language_code: str
    action_label: str
    action_text: str
    modifier_label: str
    modifier_text: str
    confusable_label: str
    confusable_text: str
    unknown_text: str
    dev_unknown_text: str


# Dataset-only words (never hardcoded inside src/swara/).
LANGUAGE_PACKS: dict[str, LanguagePack] = {
    "en-IN": LanguagePack(
        language_code="en-IN",
        action_label="act_en",
        action_text="zaro",
        modifier_label="mod_en",
        modifier_text="tavi",
        confusable_label="conf_en",
        confusable_text="zara",
        unknown_text="plinth",
        dev_unknown_text="brack",
    ),
    "hi-IN": LanguagePack(
        language_code="hi-IN",
        action_label="act_hi",
        action_text="ज़ारो",
        modifier_label="mod_hi",
        modifier_text="तावी",
        confusable_label="conf_hi",
        confusable_text="ज़ारा",
        unknown_text="कम्पन",
        dev_unknown_text="डगर",
    ),
    "te-IN": LanguagePack(
        language_code="te-IN",
        action_label="act_te",
        action_text="జారో",
        modifier_label="mod_te",
        modifier_text="తావీ",
        confusable_label="conf_te",
        confusable_text="జారా",
        unknown_text="కంపన",
        dev_unknown_text="పదం",
    ),
}


def build_dataset_plan(
    languages: list[str],
    enroll_speakers: tuple[str, ...] = DEFAULT_ENROLL_SPEAKERS,
    eval_speakers: tuple[str, ...] = DEFAULT_EVAL_SPEAKERS,
) -> list[dict[str, object]]:
    """Build deterministic API plan: (7 enroll + 3 dev + 9 eval) = 19 calls/lang."""
    overlap = set(enroll_speakers) & set(eval_speakers)
    if overlap:
        raise ValueError(f"Enroll and eval speakers MUST be disjoint; overlap={sorted(overlap)}")
    if not enroll_speakers or not eval_speakers:
        raise ValueError("Both enroll_speakers and eval_speakers must be non-empty")

    items: list[dict[str, object]] = []
    for lang in languages:
        if lang not in LANGUAGE_PACKS:
            raise ValueError(f"Unsupported language '{lang}'; choose from {sorted(LANGUAGE_PACKS)}")
        pack = LANGUAGE_PACKS[lang]
        e0 = enroll_speakers[0]
        e1 = enroll_speakers[1] if len(enroll_speakers) > 1 else e0
        v0 = eval_speakers[0]
        v1 = eval_speakers[1] if len(eval_speakers) > 1 else v0

        # Enrollment split: 7 API calls.
        enroll_specs = [
            (
                "enroll_action",
                pack.action_label,
                "action",
                "move_right",
                None,
                pack.action_text,
                e0,
                0.92,
            ),
            (
                "enroll_action",
                pack.action_label,
                "action",
                "move_right",
                None,
                pack.action_text,
                e0,
                1.00,
            ),
            (
                "enroll_action",
                pack.action_label,
                "action",
                "move_right",
                None,
                pack.action_text,
                e1,
                1.08,
            ),
            (
                "enroll_modifier",
                pack.modifier_label,
                "multiplier",
                None,
                2,
                pack.modifier_text,
                e0,
                0.92,
            ),
            (
                "enroll_modifier",
                pack.modifier_label,
                "multiplier",
                None,
                2,
                pack.modifier_text,
                e0,
                1.00,
            ),
            (
                "enroll_modifier",
                pack.modifier_label,
                "multiplier",
                None,
                2,
                pack.modifier_text,
                e1,
                1.08,
            ),
            (
                "enroll_confusable",
                pack.confusable_label,
                "action",
                "move_left",
                None,
                pack.confusable_text,
                e0,
                1.00,
            ),
        ]
        for idx, (cat, lbl, role, act, rep, text, spk, pace) in enumerate(enroll_specs, start=1):
            items.append(
                {
                    "sample_id": f"{lang}_{cat}_{idx}",
                    "split": "enroll",
                    "category": cat,
                    "language_code": lang,
                    "label": lbl,
                    "semantic_role": role,
                    "action": act,
                    "repeat": rep,
                    "attachment": "nearest",
                    "text": text,
                    "speaker": spk,
                    "pace": pace,
                    "api_generated": True,
                    "expected_tokens": [lbl],
                    "expected_actions": [act] if act else None,
                    "expect_accepted": role == "action",
                }
            )

        # Development sanity split (separate from held-out eval): 3 API calls.
        dev_specs = [
            ("dev_action", pack.action_text, v0, 0.92, [pack.action_label], ["move_right"], True),
            ("dev_modifier", pack.modifier_text, v0, 1.08, [pack.modifier_label], None, False),
            ("dev_unknown", pack.dev_unknown_text, v0, 1.00, None, None, False),
        ]
        for idx, (cat, text, spk, pace, exp_tok, exp_act, exp_acc) in enumerate(dev_specs, start=1):
            items.append(
                {
                    "sample_id": f"{lang}_{cat}_{idx}",
                    "split": "dev",
                    "category": cat,
                    "language_code": lang,
                    "label": None,
                    "semantic_role": None,
                    "action": None,
                    "repeat": None,
                    "attachment": None,
                    "text": text,
                    "speaker": spk,
                    "pace": pace,
                    "api_generated": True,
                    "expected_tokens": exp_tok,
                    "expected_actions": exp_act,
                    "expect_accepted": exp_acc,
                }
            )

        # Held-out evaluation split (DISJOINT speakers from enroll): 9 API calls.
        eval_specs = [
            (
                "isolated_action",
                pack.action_text,
                v1,
                1.00,
                [pack.action_label],
                ["move_right"],
                True,
            ),
            ("isolated_modifier", pack.modifier_text, v1, 1.00, [pack.modifier_label], None, False),
            (
                "continuous_combo",
                f"{pack.modifier_text} {pack.action_text}",
                v1,
                1.00,
                [pack.modifier_label, pack.action_label],
                ["move_right", "move_right"],
                True,
            ),
            (
                "continuous_combo",
                f"{pack.modifier_text} {pack.action_text}",
                v0,
                1.08,
                [pack.modifier_label, pack.action_label],
                ["move_right", "move_right"],
                True,
            ),
            (
                "reversed_combo",
                f"{pack.action_text} {pack.modifier_text}",
                v1,
                1.00,
                [pack.action_label, pack.modifier_label],
                ["move_right", "move_right"],
                True,
            ),
            (
                "reversed_combo",
                f"{pack.action_text} {pack.modifier_text}",
                v0,
                0.95,
                [pack.action_label, pack.modifier_label],
                ["move_right", "move_right"],
                True,
            ),
            ("unknown_word", pack.unknown_text, v1, 1.00, None, None, False),
            (
                "hybrid_known_unknown",
                f"{pack.modifier_text} {pack.unknown_text}",
                v0,
                1.00,
                None,
                None,
                False,
            ),
            (
                "confusable_query",
                pack.confusable_text,
                v1,
                1.00,
                [pack.confusable_label],
                ["move_left"],
                True,
            ),
        ]
        for idx, (cat, text, spk, pace, exp_tok, exp_act, exp_acc) in enumerate(
            eval_specs, start=1
        ):
            items.append(
                {
                    "sample_id": f"{lang}_{cat}_{idx}",
                    "split": "eval",
                    "category": cat,
                    "language_code": lang,
                    "label": None,
                    "semantic_role": None,
                    "action": None,
                    "repeat": None,
                    "attachment": None,
                    "text": text,
                    "speaker": spk,
                    "pace": pace,
                    "api_generated": True,
                    "expected_tokens": exp_tok,
                    "expected_actions": exp_act,
                    "expect_accepted": exp_acc,
                }
            )

    if len(items) > MAX_BUDGET_SAMPLES:
        raise ValueError(f"Plan exceeds hard cap of {MAX_BUDGET_SAMPLES} API samples: {len(items)}")
    return items


def _build_paused_eval_sample(
    output_dir: Path,
    lang: str,
    pack: LanguagePack,
    mod_record: dict[str, object],
    act_record: dict[str, object],
    pause_s: float = 0.35,
) -> dict[str, object]:
    """Deterministically concatenate cached eval modifier + silence + action (0 API calls)."""
    a_mod, sr_mod = sf.read(str(mod_record["wav_path"]), dtype="float32")
    a_act, sr_act = sf.read(str(act_record["wav_path"]), dtype="float32")
    if sr_mod != TARGET_SAMPLE_RATE or sr_act != TARGET_SAMPLE_RATE:
        raise ValueError("Expected 16 kHz mono eval WAVs for paused_combo derivation")
    pause = np.zeros(int(round(pause_s * TARGET_SAMPLE_RATE)), dtype=np.float32)
    combined = np.concatenate([a_mod, pause, a_act])

    dest_dir = output_dir / lang / "eval"
    dest_dir.mkdir(parents=True, exist_ok=True)
    sid = f"{lang}_paused_combo_1"
    dest = dest_dir / f"{sid}.wav"
    sf.write(dest, combined, TARGET_SAMPLE_RATE, subtype="PCM_16")
    return {
        "sample_id": sid,
        "split": "eval",
        "category": "paused_combo",
        "language_code": lang,
        "label": None,
        "semantic_role": None,
        "action": None,
        "repeat": None,
        "attachment": None,
        "text": f"{pack.modifier_text} [pause {pause_s:.2f}s] {pack.action_text}",
        "speaker": str(mod_record["speaker"]),
        "pace": float(mod_record["pace"]),
        "api_generated": False,
        "derived_from": [str(mod_record["sample_id"]), str(act_record["sample_id"])],
        "expected_tokens": [pack.modifier_label, pack.action_label],
        "expected_actions": ["move_right", "move_right"],
        "expect_accepted": True,
        "wav_path": str(dest),
        "duration_s": float(len(combined)) / float(TARGET_SAMPLE_RATE),
        "sample_rate": TARGET_SAMPLE_RATE,
        "from_cache": True,
        "text_chars": 0,
        "estimated_cost_inr": 0.0,
        "generation_latency_ms": 0.0,
    }


def generate_dataset(
    output_dir: Path,
    client: SarvamTTSClient,
    languages: list[str],
    enroll_speakers: tuple[str, ...] = DEFAULT_ENROLL_SPEAKERS,
    eval_speakers: tuple[str, ...] = DEFAULT_EVAL_SPEAKERS,
    *,
    run_smoke_check: bool = True,
) -> dict[str, object]:
    """Optionally run 1 minimal smoke check, then synthesize/cache dataset WAVs."""
    plan = build_dataset_plan(
        languages, enroll_speakers=enroll_speakers, eval_speakers=eval_speakers
    )
    total_api = len(plan) + (1 if run_smoke_check else 0)
    if total_api > MAX_BUDGET_SAMPLES:
        raise ValueError(
            f"Total API calls including smoke check ({total_api}) exceeds cap {MAX_BUDGET_SAMPLES}"
        )

    smoke_meta: dict[str, object] | None = None
    if run_smoke_check:
        smoke_res = client.verify_minimal_tts(language_code=languages[0], text="ok")
        smoke_meta = {
            "model": smoke_res.model,
            "language_code": smoke_res.language_code,
            "duration_s": smoke_res.duration_s,
            "sample_rate": smoke_res.sample_rate,
            "generation_latency_ms": smoke_res.generation_latency_ms,
            "estimated_cost_inr": smoke_res.estimated_cost_inr,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, object]] = []
    by_lang_cat: dict[tuple[str, str], dict[str, object]] = {}

    for item in plan:
        res = client.synthesize(
            text=str(item["text"]),
            language_code=str(item["language_code"]),
            speaker=str(item["speaker"]),
            pace=float(item["pace"]),
            use_cache=True,
        )
        lang_dir = output_dir / str(item["language_code"]) / str(item["split"])
        lang_dir.mkdir(parents=True, exist_ok=True)
        dest = lang_dir / f"{item['sample_id']}.wav"
        shutil.copy2(res.wav_path, dest)
        record = dict(item)
        record.update(
            {
                "wav_path": str(dest),
                "duration_s": res.duration_s,
                "sample_rate": res.sample_rate,
                "from_cache": res.from_cache,
                "text_chars": res.text_chars,
                "estimated_cost_inr": res.estimated_cost_inr,
                "generation_latency_ms": res.generation_latency_ms,
            }
        )
        samples.append(record)
        by_lang_cat[(str(item["language_code"]), str(item["category"]))] = record

    # Derive paused_combo locally per language from eval modifier + 0.35s silence + eval action.
    for lang in languages:
        mod_rec = by_lang_cat[(lang, "isolated_modifier")]
        act_rec = by_lang_cat[(lang, "isolated_action")]
        samples.append(
            _build_paused_eval_sample(output_dir, lang, LANGUAGE_PACKS[lang], mod_rec, act_rec)
        )

    manifest = {
        "schema_version": "1.1",
        "speech_type": "synthetic_sarvam_bulbul_v4_flash",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model": client.config.model,
        "languages": languages,
        "enroll_speakers": list(enroll_speakers),
        "eval_speakers": list(eval_speakers),
        "api_sample_count": len(plan),
        "derived_sample_count": len(languages),
        "sample_count": len(samples),
        "budget_cap": MAX_BUDGET_SAMPLES,
        "smoke_check": smoke_meta,
        "usage": client.usage.model_dump(),
        "samples": samples,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate budgeted Sarvam TTS eval dataset.")
    parser.add_argument("--output-dir", default="data/sarvam_eval_v1")
    parser.add_argument("--cache-dir", default="benchmarks/cache/sarvam_tts")
    parser.add_argument("--model", default=DEFAULT_TTS_MODEL)
    parser.add_argument("--languages", nargs="+", default=["en-IN", "hi-IN", "te-IN"])
    parser.add_argument("--enroll-speakers", nargs="+", default=list(DEFAULT_ENROLL_SPEAKERS))
    parser.add_argument("--eval-speakers", nargs="+", default=list(DEFAULT_EVAL_SPEAKERS))
    parser.add_argument("--dry-run", action="store_true", help="Print plan & cost estimate only")
    parser.add_argument(
        "--smoke-only", action="store_true", help="Run 1 minimal TTS check and stop"
    )
    parser.add_argument("--skip-smoke", action="store_true", help="Skip 1-call smoke check")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_dataset_plan(
        args.languages,
        enroll_speakers=tuple(args.enroll_speakers),
        eval_speakers=tuple(args.eval_speakers),
    )
    total_chars = sum(len(str(x["text"])) for x in plan)
    est_inr = (total_chars / 1000.0) * (2.0 if args.model == "bulbul:v4-flash" else 3.0)
    print(
        f"Plan: {len(plan)} API samples + {len(args.languages)} derived paused_combo "
        f"(cap {MAX_BUDGET_SAMPLES} API calls incl. smoke), "
        f"~{total_chars} chars, est. ₹{est_inr:.2f}"
    )
    if args.dry_run:
        return 0

    cfg = SarvamTTSConfig(
        model=args.model,
        cache_dir=Path(args.cache_dir),
        max_samples_budget=MAX_BUDGET_SAMPLES,
    )
    client = SarvamTTSClient(config=cfg)
    if not client.has_api_key:
        print(
            "Error: SARVAM_API_KEY is not exported in this environment. Stopping.",
            file=sys.stderr,
        )
        return 2

    try:
        if args.smoke_only:
            res = client.verify_minimal_tts(language_code=args.languages[0], text="ok")
            print(json.dumps(res.model_dump(), indent=2))
            return 0
        manifest = generate_dataset(
            Path(args.output_dir),
            client,
            args.languages,
            enroll_speakers=tuple(args.enroll_speakers),
            eval_speakers=tuple(args.eval_speakers),
            run_smoke_check=not args.skip_smoke,
        )
    except (SarvamAuthError, SarvamQuotaError, SarvamAPIError) as exc:
        print(f"Sarvam generation stopped cleanly: {exc}", file=sys.stderr)
        return 1

    print(f"Saved manifest: {Path(args.output_dir) / 'manifest.json'}")
    print(f"Usage: {json.dumps(manifest['usage'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
