"""Integration tests for SwaraEngine end-to-end flow, persistence, and headless CLI."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import soundfile as sf

from swara.core.engine import SwaraEngine


def test_engine_end_to_end_teach_compose_reject_and_persist(tmp_path, synth_word):
    store = tmp_path / "vocab_store"
    engine = SwaraEngine(store_dir=store)

    # Enroll two completely arbitrary unfamiliar tokens (zero hardcoded names).
    engine.teach_arrays(
        label="MoveTok",
        semantic_role="action",
        action="move_right",
        audios_16k=[
            synth_word("alpha", f0_hz=135.0, speed=0.97, seed=1),
            synth_word("alpha", f0_hz=150.0, speed=1.03, seed=2),
        ],
    )
    engine.teach_arrays(
        label="MultTok",
        semantic_role="multiplier",
        repeat=2,
        attachment="prefix",
        audios_16k=[
            synth_word("beta", f0_hz=135.0, speed=0.97, seed=3),
            synth_word("beta", f0_hz=150.0, speed=1.03, seed=4),
        ],
    )

    # Simulate process restart with brand-new SwaraEngine pointing at same store.
    restarted = SwaraEngine(store_dir=store)
    assert len(restarted.list_words()) == 2

    # 1. Single word wrapped in silence -> executes once.
    single = np.concatenate(
        [
            np.zeros(4000, dtype=np.float32),
            synth_word("alpha", f0_hz=143.0, speed=1.05, seed=11),
            np.zeros(4000, dtype=np.float32),
        ]
    )
    out_single = restarted.recognize_audio(single, execute=True)
    assert out_single.accepted is True
    assert out_single.actions == ["move_right"]
    assert out_single.execution is not None
    assert out_single.execution.final_position == (3, 2)

    # 2. Unseen two-word continuous command (zero pause).
    continuous = np.concatenate(
        [
            synth_word("beta", f0_hz=142.0, speed=1.02, seed=21),
            synth_word("alpha", f0_hz=146.0, speed=0.98, seed=22),
        ]
    )
    out_cont = restarted.recognize_audio(continuous, execute=True)
    assert out_cont.accepted is True
    assert out_cont.actions == ["move_right", "move_right"]
    assert out_cont.execution is not None
    assert out_cont.execution.final_position == (4, 2)

    # 3. Unseen two-word command WITH a 0.3 s pause.
    paused = np.concatenate(
        [
            synth_word("beta", f0_hz=142.0, seed=31),
            np.zeros(4800, dtype=np.float32),
            synth_word("alpha", f0_hz=146.0, seed=32),
        ]
    )
    out_paused = restarted.recognize_audio(paused, execute=True)
    assert out_paused.accepted is True
    assert out_paused.actions == ["move_right", "move_right"]

    # 4. Unknown word -> rejected cleanly, grid position unchanged.
    pos_before = restarted.executor.position
    out_unk = restarted.recognize_audio(synth_word("unknown_x", seed=41), execute=True)
    assert out_unk.accepted is False
    assert out_unk.actions == []
    assert out_unk.execution is None
    assert restarted.executor.position == pos_before

    # 5. Silence -> rejected cleanly.
    out_sil = restarted.recognize_audio(np.zeros(8000, dtype=np.float32), execute=True)
    assert out_sil.accepted is False
    assert out_sil.reject_reason == "no_speech_detected"


def test_engine_hybrid_unknown_never_partially_executes(tmp_path, synth_word):
    engine = SwaraEngine(store_dir=tmp_path / "store")
    engine.teach_arrays(
        label="ActA",
        semantic_role="action",
        action="move_up",
        audios_16k=[synth_word("alpha", f0_hz=140.0, seed=1)],
    )
    engine.teach_arrays(
        label="ModB",
        semantic_role="multiplier",
        repeat=2,
        attachment="prefix",
        audios_16k=[synth_word("beta", f0_hz=140.0, seed=2)],
    )
    # Pause-separated known + unknown -> MUST block execution completely!
    hybrid_paused = np.concatenate(
        [
            synth_word("alpha", f0_hz=140.0, seed=3),
            np.zeros(4800, dtype=np.float32),
            synth_word("unknown_x", seed=4),
        ]
    )
    out = engine.recognize_audio(hybrid_paused, execute=True)
    assert out.accepted is False
    assert out.actions == []
    assert out.execution is None
    assert engine.executor.position == (2, 2)


def test_cli_teach_list_recognize_remove_and_demo(tmp_path, synth_word):
    store = tmp_path / "cli_store"
    w1 = tmp_path / "w1.wav"
    w2 = tmp_path / "w2.wav"
    q_ok = tmp_path / "q_ok.wav"
    sf.write(w1, synth_word("alpha", f0_hz=138.0, seed=1), 16000)
    sf.write(w2, synth_word("alpha", f0_hz=148.0, seed=2), 16000)
    sf.write(q_ok, synth_word("alpha", f0_hz=143.0, seed=3), 16000)

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "swara.cli", "--store", str(store), *args],
            capture_output=True,
            text=True,
            check=True,
        )

    run_cli(
        "teach",
        "--label",
        "CmdA",
        "--role",
        "action",
        "--action",
        "move_up",
        "--wav",
        str(w1),
        str(w2),
    )
    listed = json.loads(run_cli("list", "--json").stdout)
    assert len(listed) == 1
    assert listed[0]["label"] == "CmdA"

    rec = json.loads(run_cli("recognize", "--wav", str(q_ok), "--execute", "--json").stdout)
    assert rec["accepted"] is True
    assert rec["actions"] == ["move_up"]
    assert rec["execution"]["final_position"] == [2, 3]

    run_cli("remove", "--label", "CmdA")
    assert json.loads(run_cli("list", "--json").stdout) == []

    demo = run_cli("demo")
    assert "synthetic" in demo.stdout.lower()
    assert "PASS" in demo.stdout
