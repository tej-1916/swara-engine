"""Headless CLI for SWARA Phase 01 offline speech learning engine."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from swara.core.engine import SwaraEngine


def _synth_demo_token(
    segments: list[tuple[float, float, float, float]],
    *,
    f0_hz: float = 140.0,
    speed: float = 1.0,
    seed: int = 0,
    sr: int = 16000,
) -> np.ndarray:
    """Internal procedural signal generator for smoke-demo mode only (NOT real speech)."""
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    for f1, f2, dur_s, noise_mix in segments:
        n = max(64, int(round(dur_s * sr / speed)))
        t = np.arange(n, dtype=np.float64) / sr
        f0 = f0_hz * (1.0 + 0.015 * np.sin(2.0 * np.pi * 4.5 * t))
        phase = 2.0 * np.pi * np.cumsum(f0) / sr
        src = sum(np.sin(h * phase) / h for h in range(1, 14))
        sos1 = butter(
            2,
            [max(80.0, f1 - 90.0), min(sr * 0.45, f1 + 90.0)],
            btype="bandpass",
            fs=sr,
            output="sos",
        )
        sos2 = butter(
            2,
            [max(120.0, f2 - 140.0), min(sr * 0.45, f2 + 140.0)],
            btype="bandpass",
            fs=sr,
            output="sos",
        )
        sig = 0.65 * sosfilt(sos1, src) + 0.35 * sosfilt(sos2, src)
        if noise_mix > 0:
            sos_hi = butter(2, [2200.0, 6200.0], btype="bandpass", fs=sr, output="sos")
            sig = (1.0 - noise_mix) * sig + noise_mix * sosfilt(sos_hi, rng.normal(0.0, 1.0, n))
        fade = min(int(0.015 * sr), n // 4)
        env = np.ones(n, dtype=np.float64)
        if fade > 0:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
        chunks.append(sig * env)
    audio = np.concatenate(chunks)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * 0.8
    audio = audio + rng.normal(0.0, 0.005, audio.shape)
    return audio.astype(np.float32)


def _cmd_demo(args: argparse.Namespace) -> int:
    print("SWARA Phase 01 Smoke Demo (SYNTHETIC ACOUSTIC FIXTURES — NOT REAL HUMAN SPEECH)")
    act_profile = [
        (320.0, 950.0, 0.20, 0.03),
        (480.0, 2200.0, 0.22, 0.02),
        (650.0, 1250.0, 0.18, 0.02),
    ]
    mod_profile = [
        (720.0, 1850.0, 0.18, 0.08),
        (420.0, 1050.0, 0.22, 0.02),
        (310.0, 2400.0, 0.20, 0.03),
    ]
    unk_profile = [
        (520.0, 1620.0, 0.15, 0.45),
        (300.0, 2700.0, 0.20, 0.35),
        (760.0, 900.0, 0.18, 0.40),
    ]

    with tempfile.TemporaryDirectory(prefix="swara_demo_") as td:
        engine = SwaraEngine(store_dir=Path(td))
        engine.teach_arrays(
            label=args.action_label,
            semantic_role="action",
            action="move_right",
            audios_16k=[
                _synth_demo_token(act_profile, f0_hz=135.0, speed=0.97, seed=1),
                _synth_demo_token(act_profile, f0_hz=150.0, speed=1.03, seed=2),
            ],
        )
        engine.teach_arrays(
            label=args.modifier_label,
            semantic_role="multiplier",
            repeat=2,
            attachment="prefix",
            audios_16k=[
                _synth_demo_token(mod_profile, f0_hz=135.0, speed=0.97, seed=3),
                _synth_demo_token(mod_profile, f0_hz=150.0, speed=1.03, seed=4),
            ],
        )

        single = engine.recognize_audio(
            _synth_demo_token(act_profile, f0_hz=143.0, speed=1.04, seed=11), execute=True
        )
        combo_audio = np.concatenate(
            [
                _synth_demo_token(mod_profile, f0_hz=142.0, speed=1.02, seed=21),
                _synth_demo_token(act_profile, f0_hz=148.0, speed=0.97, seed=22),
            ]
        )
        combo = engine.recognize_audio(combo_audio, execute=True)
        unknown = engine.recognize_audio(_synth_demo_token(unk_profile, seed=31), execute=True)

        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(
            f"  [1] Single ({args.action_label}): accepted={single.accepted} "
            f"ast={single.ast_repr} actions={single.actions} "
            f"latency={single.total_latency_ms:.1f}ms"
        )
        pos = combo.execution.final_position if combo.execution else None
        print(
            f"  [2] Zero-pause ({args.modifier_label}+{args.action_label}): "
            f"accepted={combo.accepted} ast={combo.ast_repr} actions={combo.actions} "
            f"pos={pos} latency={combo.total_latency_ms:.1f}ms"
        )
        print(
            f"  [3] Unknown reject: accepted={unknown.accepted} "
            f"reason={unknown.reject_reason} latency={unknown.total_latency_ms:.1f}ms"
        )
        print(f"  Peak RSS: {rss_mb:.1f} MB | Extractor: {engine.extractor.name}")

        ok = (
            single.accepted
            and single.actions == ["move_right"]
            and combo.accepted
            and combo.actions == ["move_right", "move_right"]
            and not unknown.accepted
        )
        print("Result: PASS" if ok else "Result: FAIL")
        return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="swara", description="SWARA offline speech learning CLI")
    parser.add_argument("--store", default="var/swara_store", help="Vocabulary store directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p_teach = sub.add_parser("teach", help="Enroll a new spoken word from 1-5 WAV files")
    p_teach.add_argument("--label", required=True)
    p_teach.add_argument(
        "--role", required=True, choices=["action", "multiplier", "invert", "combinator"]
    )
    p_teach.add_argument("--action", default=None)
    p_teach.add_argument("--repeat", type=int, default=None)
    p_teach.add_argument(
        "--attachment", default="nearest", choices=["prefix", "postfix", "nearest"]
    )
    p_teach.add_argument("--wav", nargs="+", required=True)

    p_add = sub.add_parser("add-example", help="Add one demonstration WAV to an existing word")
    p_add.add_argument("--label", required=True)
    p_add.add_argument("--wav", required=True)

    p_rec = sub.add_parser("recognize", help="Recognize and optionally execute a command WAV")
    p_rec.add_argument("--wav", required=True)
    p_rec.add_argument("--execute", action="store_true")
    p_rec.add_argument("--json", action="store_true")

    p_list = sub.add_parser("list", help="List enrolled words")
    p_list.add_argument("--json", action="store_true")

    p_rm = sub.add_parser("remove", help="Remove an enrolled word")
    p_rm.add_argument("--label", required=True)

    p_demo = sub.add_parser("demo", help="Run synthetic-fixture smoke demo (NOT human speech)")
    p_demo.add_argument("--action-label", default="TOK_ACT")
    p_demo.add_argument("--modifier-label", default="TOK_MOD")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(args)

    engine = SwaraEngine(store_dir=args.store)
    try:
        if args.command == "teach":
            entry = engine.teach_files(
                label=args.label,
                semantic_role=args.role,
                wav_paths=args.wav,
                action=args.action,
                repeat=args.repeat,
                attachment=args.attachment,
            )
            print(json.dumps(entry.model_dump(), indent=2))
            return 0
        if args.command == "add-example":
            entry = engine.add_example_file(args.label, args.wav)
            print(json.dumps(entry.model_dump(), indent=2))
            return 0
        if args.command == "recognize":
            out = engine.recognize_file(args.wav, execute=args.execute)
            if args.json:
                print(json.dumps(out.model_dump(), indent=2))
            else:
                tokens_s = " ".join(t.label for t in out.tokens) or "<NONE>"
                print(
                    f"accepted={out.accepted} tokens=[{tokens_s}] ast={out.ast_repr} "
                    f"actions={out.actions} conf={out.overall_confidence:.3f} "
                    f"latency={out.total_latency_ms:.1f}ms reason={out.reject_reason}"
                )
            return 0 if out.accepted else 2
        if args.command == "list":
            entries = [e.model_dump() for e in engine.list_words()]
            if args.json:
                print(json.dumps(entries, indent=2))
            elif not entries:
                print("Vocabulary is empty.")
            else:
                for e in entries:
                    detail = e["action"] or (
                        f"repeat={e['repeat']}" if e["repeat"] else e["semantic_role"]
                    )
                    print(
                        f"{e['label']} ({e['semantic_role']}: {detail}, "
                        f"{e['example_count']}x, {e['extractor_name']})"
                    )
            return 0
        if args.command == "remove":
            deleted = engine.remove_word(args.label)
            if not deleted:
                print(f"Word not found: {args.label}", file=sys.stderr)
                return 1
            print(f"Removed: {args.label}")
            return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
