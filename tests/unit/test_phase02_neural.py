"""Unit tests for Phase 02 calibration, ONNX SSL wrapper, and pooled-prototype baseline."""

from __future__ import annotations

import numpy as np
import pytest

from swara.core.baselines import PooledPrototypeEngine
from swara.core.calibration import FeatureCalibrator
from swara.core.encoder_ssl import OnnxSSLExtractor
from swara.core.features import FeatureExtractor, MFCCExtractor
from swara.core.memory import VocabularyMemory


def test_calibrator_fit_center_pca_whiten_save_load(tmp_path):
    rng = np.random.default_rng(42)
    # Construct anisotropic data shifted by a constant background mean.
    bg = np.array([10.0, -5.0, 2.0, 0.0, 3.0, -1.0], dtype=np.float32)
    seqs = [bg + rng.normal(0.0, 1.0, (20, 6)).astype(np.float32) for _ in range(3)]

    cal = FeatureCalibrator.fit(seqs, center=True, pca_dim=3, whiten=True, normalize_frames=True)
    assert cal.output_dim == 3
    out = cal.transform(seqs[0])
    assert out.shape == (20, 3)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-4)

    cal_path = tmp_path / "cal.npz"
    cal.save(cal_path)
    loaded = FeatureCalibrator.load(cal_path)
    assert loaded.tag == cal.tag
    assert np.allclose(loaded.transform(seqs[0]), out, atol=1e-5)

    with pytest.raises(ValueError):
        loaded.transform(np.ones((5, 8), dtype=np.float32))


def test_onnx_ssl_extractor_dynamic_length_and_vocab_isolation(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    # Build a tiny dynamic-length ONNX graph (input: [B, S] -> reshaped conv-like [B, T, 4]).
    # Computes frame slices cleanly via Reshape+ReduceMean for deterministic runtime testing.
    x = helper.make_tensor_value_info("input_values", TensorProto.FLOAT, ["batch", "samples"])
    y = helper.make_tensor_value_info("layer_8", TensorProto.FLOAT, ["batch", "frames", 4])
    shape_const = helper.make_tensor(
        "shape_c", TensorProto.INT64, [3], np.array([1, -1, 4], dtype=np.int64).tobytes(), raw=True
    )
    node = helper.make_node("Reshape", inputs=["input_values", "shape_c"], outputs=["layer_8"])
    graph = helper.make_graph([node], "tiny_ssl", [x], [y], initializer=[shape_const])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx_file = tmp_path / "tiny.onnx"
    onnx.save(model, str(onnx_file))

    ext = OnnxSSLExtractor(onnx_file, layer=8, model_tag="tiny", intra_op_threads=1)
    assert isinstance(ext, FeatureExtractor)
    assert ext.feature_dim == 4
    assert ext.frame_rate_hz == 50.0
    assert ext.name == "tiny-l8-raw-4"

    # Dynamic lengths: 800 -> 200 frames, 1600 -> 400 frames.
    f1 = ext.extract(np.random.default_rng(1).normal(0, 0.2, 800).astype(np.float32))
    f2 = ext.extract(np.random.default_rng(2).normal(0, 0.2, 1600).astype(np.float32))
    assert f1.shape == (200, 4)
    assert f2.shape == (400, 4)
    assert np.allclose(np.linalg.norm(f1, axis=1), 1.0, atol=1e-4)

    # Confirm VocabularyMemory strictly rejects mixing MFCC (36-D) and SSL (4-D) templates!
    mem = VocabularyMemory(tmp_path / "store")
    mfcc = MFCCExtractor()
    mem.enroll(
        label="WordA",
        semantic_role="action",
        action="move_right",
        templates=[mfcc.extract(np.random.default_rng(3).normal(0, 0.2, 4800).astype(np.float32))],
        extractor_name=mfcc.name,
    )
    with pytest.raises(ValueError):
        mem.get_all_templates(extractor_name=ext.name)
    with pytest.raises(ValueError):
        mem.add_example("WordA", f1, extractor_name=ext.name)


def test_pooled_prototype_engine_end_to_end(tmp_path, synth_word):
    import soundfile as sf

    w1 = tmp_path / "w1.wav"
    w2 = tmp_path / "w2.wav"
    q_ok = tmp_path / "q_ok.wav"
    q_unk = tmp_path / "q_unk.wav"
    sf.write(w1, synth_word("alpha", f0_hz=138, seed=1), 16000)
    sf.write(w2, synth_word("beta", f0_hz=138, seed=2), 16000)
    sf.write(q_ok, synth_word("alpha", f0_hz=144, seed=3), 16000)
    sf.write(q_unk, synth_word("unknown_x", seed=4), 16000)

    ext = MFCCExtractor()
    eng = PooledPrototypeEngine(tmp_path / "pool_store", ext)
    eng.teach_files(label="A", semantic_role="action", action="move_right", wav_paths=[w1])
    eng.teach_files(label="B", semantic_role="multiplier", repeat=2, wav_paths=[w2])

    ok = eng.recognize_file(q_ok, execute=True)
    assert isinstance(ok.accepted, bool)
    assert len(ok.tokens) == 1
    unk = eng.recognize_file(q_unk, execute=True)
    assert unk.accepted is False


def test_silero_vad_adapter_with_dummy_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    from swara.core.vad_silero import SileroVADAdapter

    # Tiny graph matching Silero v5 I/O: output prob = mean(|input|), passthrough state.
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 576])
    st = helper.make_tensor_value_info("state", TensorProto.FLOAT, [2, 1, 128])
    sr = helper.make_tensor_value_info("sr", TensorProto.INT64, [])
    prob = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1])
    st_out = helper.make_tensor_value_info("stateN", TensorProto.FLOAT, [2, 1, 128])
    abs_n = helper.make_node("Abs", ["input"], ["abs_x"])
    mean_n = helper.make_node("ReduceMean", ["abs_x"], ["output"], axes=[1], keepdims=1)
    id_n = helper.make_node("Identity", ["state"], ["stateN"])
    graph = helper.make_graph([abs_n, mean_n, id_n], "tiny_vad", [x, st, sr], [prob, st_out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    vad_path = tmp_path / "silero_dummy.onnx"
    onnx.save(model, str(vad_path))

    vad = SileroVADAdapter(vad_path, threshold=0.2, min_speech_ms=64.0, pad_ms=0.0)
    # 0.25 s silence, 0.25 s loud burst, 0.25 s silence -> should detect middle burst only.
    audio = np.concatenate(
        [
            np.zeros(4000, dtype=np.float32),
            np.full(4000, 0.6, dtype=np.float32),
            np.zeros(4000, dtype=np.float32),
        ]
    )
    segs = vad.detect_speech_segments(audio)
    assert len(segs) == 1
    assert 3000 <= segs[0][0] <= 4608
    assert 7500 <= segs[0][1] <= 8704
    assert vad.detect_speech_segments(np.zeros(4000, dtype=np.float32)) == []
