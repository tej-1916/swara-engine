"""Offline mocked integration test for Phase 01A dataset generation & benchmark runner."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from swara.sarvam.tts import SarvamTTSClient, SarvamTTSConfig

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gen_mod = _load_script("generate_sarvam_dataset")
bench_mod = _load_script("run_sarvam_benchmark")


def test_dataset_plan_respects_budget_and_disjoint_speakers():
    plan = gen_mod.build_dataset_plan(["en-IN", "hi-IN", "te-IN"])
    assert len(plan) == 57
    assert len(plan) + 1 <= 60  # includes 1 minimal smoke check
    splits = {p["split"] for p in plan}
    assert splits == {"enroll", "dev", "eval"}
    enroll_spks = {p["speaker"] for p in plan if p["split"] == "enroll"}
    eval_spks = {p["speaker"] for p in plan if p["split"] == "eval"}
    assert enroll_spks.isdisjoint(eval_spks)

    with pytest.raises(ValueError):
        gen_mod.build_dataset_plan(
            ["en-IN"],
            enroll_speakers=("same_spk",),
            eval_speakers=("same_spk",),
        )


def test_mocked_generate_and_benchmark_pipeline_schema(tmp_path, synth_word):
    # Offline mocked transport returning valid 16 kHz WAVs (NOT real Sarvam outputs).
    def fake_transport(url, headers, body, timeout_s):
        req = json.loads(body.decode("utf-8"))
        text = req["text"]
        if " " in text:
            wav = np.concatenate([synth_word("beta", seed=1), synth_word("alpha", seed=2)])
        elif text in ("zaro", "ज़ारो", "జారో"):
            wav = synth_word("alpha", seed=3)
        elif text in ("tavi", "तावी", "తావీ"):
            wav = synth_word("beta", seed=4)
        elif text in ("zara", "ज़ारा", "జారా"):
            wav = synth_word("alpha_near", seed=5)
        else:
            wav = synth_word("unknown_x", seed=6)
        buf = io.BytesIO()
        sf.write(buf, wav, 16000, format="WAV", subtype="PCM_16")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return 200, {}, json.dumps({"audios": [b64], "request_id": "mock"}).encode()

    client = SarvamTTSClient(
        SarvamTTSConfig(cache_dir=tmp_path / "cache", max_samples_budget=60),
        api_key="mock-key",
        transport=fake_transport,
    )
    out_dir = tmp_path / "dataset"
    manifest = gen_mod.generate_dataset(
        out_dir,
        client,
        ["en-IN", "hi-IN", "te-IN"],
        run_smoke_check=True,
    )
    assert manifest["api_sample_count"] == 57
    assert manifest["derived_sample_count"] == 3
    assert manifest["sample_count"] == 60
    assert manifest["speech_type"] == "synthetic_sarvam_bulbul_v4_flash"
    assert (out_dir / "manifest.json").is_file()

    report = bench_mod.run_benchmark(out_dir / "manifest.json")
    assert report["speech_type"] == "synthetic_sarvam_bulbul_v4_flash"
    assert report["speaker_disjoint_verified"] is True
    assert set(report["conditions"].keys()) == {
        "1shot_base",
        "3shot_base",
        "3shot_with_confusable",
    }
    assert "known_word_accuracy_delta" in report["vocabulary_interference_3shot"]
    # Verify dev samples never leak into eval trials, and paused_combo IS evaluated.
    trial_cats = {t["category"] for t in report["trials"]}
    assert "paused_combo" in trial_cats
    assert "dev_action" not in trial_cats
    assert "dev_unknown" not in trial_cats

    md = bench_mod.render_markdown_report(report)
    assert "NOT real human speech" in md
    assert "3shot_with_confusable" in md
