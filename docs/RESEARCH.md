# Phase 00 — Literature Review, Model Verification & Trade-off Analysis

> **Integrity Statement:** All citations below were verified directly against primary arXiv/conference records (`2026-12-26`). No SWARA empirical benchmarks have been run yet; all target metrics are unverified engineering targets.

## 1. Research Synthesis Across Core Topics

### 1.1 Few-Shot Keyword Spotting (FS-KWS)
- **Snell, Swersky, Zemel (2017)**, *Prototypical Networks for Few-shot Learning*, [`arXiv:1703.05175`](https://arxiv.org/abs/1703.05175): Non-parametric class centroids in metric space; enables $O(1)$ enrollment without gradient steps, but assumes single-item inputs.
- **Parnami & Lee (2020/2022)**, *Few-Shot Keyword Spotting With Prototypical Networks*, [`arXiv:2007.14463`](https://arxiv.org/abs/2007.14463): Adapted Prototypical Networks with temporal/dilated convolutions to few-shot Speech Commands. Limitation: operates on fixed 1 s isolated audio windows, not variable-length connected commands.
- **Mazumder, Banbury, Meyer, Warden, Janapa Reddi (Interspeech 2021)**, *Few-Shot Keyword Spotting in Any Language*, [`arXiv:2104.01454`](https://arxiv.org/abs/2104.01454): Introduced the **Multilingual Spoken Words Corpus (MSWC)** (50 languages, >340,000 keywords, 23.4M 1 s clips, CC-BY 4.0, including Hindi and Tamil). Achieved `0.75` $F_1$ on seen languages and `0.65` $F_1$ on 13 unseen languages with 5 shots (`87.4%` streaming accuracy at `4.3%` FAR across 440 keywords). Limitation: relies on 5-shot per-head fine-tuning and targets single-keyword detection rather than compositional syntax.

### 1.2 Pretrained Speech Embeddings & Layer Geometry
- **Chen et al. (2021/2022)**, *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*, [`arXiv:2110.13900`](https://arxiv.org/abs/2110.13900): Adds masked speech denoising and utterance mixing, yielding strong background noise robustness. Limitation: `WavLM-Base+` is trained predominantly on English speech (`94k` hours).
- **Boito, Iyer, Lagos, Besacier, Calapodescu (Interspeech 2024)**, *mHuBERT-147: A Compact Multilingual HuBERT Model*, [`arXiv:2406.06371`](https://arxiv.org/abs/2406.06371): Compact `~95M` HuBERT-base encoder trained on `90k` hours across **147 languages** (including Hindi, Tamil, Kannada, Malayalam, Telugu, Marathi, Bengali, Gujarati, Punjabi, Urdu) using Faiss IVF units; competitive with larger `300M–1B` models on ML-SUPERB.
- **Javed et al. (2021)**, *Towards Building ASR Systems for the Next Billion Users*, [`arXiv:2111.03945`](https://arxiv.org/abs/2111.03945): **IndicWav2Vec** (`~95M` base / `~317M` large) trained on `~17k` hours across 40 Indian languages; fine-tuned CTC checkpoints carry `Apache-2.0`/`MIT` licenses, though base SSL weights are `fairseq` `.pt` requiring offline conversion.
- **Javed, Bhogale, Raman, Kunchukuttan, Kumar, Khapra (AAAI 2023)**, *IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian languages*, [`arXiv:2208.11761`](https://arxiv.org/abs/2208.11761): Establishes the **Kathbath** dataset (`1,684` hours across 12 Indian languages, `1,218` speakers) covering KWS, QbE, ASR, LID, and speaker verification.
- **Lin, Kilgour, Roblek, Sharifi (ICASSP 2020)**, *Training Keyword Spotters with Limited and Synthesized Speech Data*, [`arXiv:2002.01322`](https://arxiv.org/abs/2002.01322): Demonstrated pretrained embeddings allow TTS-generated audio to bridge low-data regimes—motivating separate cross-modal evaluation with Sarvam `bulbul:v4-flash`.
- **Li et al. (ICASSP 2020)**, *Universal Phone Recognition with a Multilingual Allophone System*, [`arXiv:2002.11800`](https://arxiv.org/abs/2002.11800) (**Allosaurus**): Language-independent IPA phone transcription; excluded as runtime dependency due to legacy pre-3.12 PyTorch constraints.

**Speaker Invariance Insight:** Intermediate-to-upper transformer layers (typically layers 6–9 in 12-layer HuBERT/WavLM models) suppress speaker F0/timbre while preserving phonetic content, whereas early layers retain speaker identity.

### 1.3 Dynamic Time Warping, Metric Learning & Open-Set Calibration
- **Wilkinghoff & Cornaggia-Urrigshardt (2024)**, *Multi-Sample Dynamic Time Warping for Few-Shot Keyword Spotting*, [`arXiv:2404.14903`](https://arxiv.org/abs/2404.14903): Preserves multi-shot intra-class variability via class cost-tensors compressed into DTW cost matrices, achieving multi-template accuracy near single-template latency.
- **Rusci & Tuytelaars (Interspeech 2023)**, *Few-Shot Open-Set Learning for On-Device Customization of KeyWord Spotting Systems*, [`arXiv:2306.02161`](https://arxiv.org/abs/2306.02161): Showed L2-normalized features with triplet metric learning outperform vanilla ProtoNets on open-set rejection (`76%` 10-shot accuracy at `5%` FAR on Speech Commands).
- **Gök, Büyüksolak, Okman, Saraçlar (2025)**, *Enhancing Few-shot Keyword Spotting Performance through Pre-Trained Self-supervised Speech Models*, [`arXiv:2506.17686`](https://arxiv.org/abs/2506.17686): Pairs SSL features with Sub-center ArcFace and attention-based distillation for low-FAR edge KWS.
- **Wilkinghoff, Cornaggia-Urrigshardt, Tan (2025)**, *Quantization-Based Score Calibration for Few-Shot Keyword Spotting with Dynamic Time Warping in Noisy Environments*, [`arXiv:2510.15432`](https://arxiv.org/abs/2510.15432): Quantization-error score normalization stabilizes DTW open-set detection thresholds under varying noise levels.

### 1.4 Compositional Command Parsing & Vocabulary Interference
- **Lake & Baroni (2017/ICML 2018)**, *Generalization without systematicity: On the compositional skills of sequence-to-sequence recurrent networks*, [`arXiv:1711.00350`](https://arxiv.org/abs/1711.00350) (**SCAN**); **Russin, Jo, O'Reilly, Bengio (2019)**, [`arXiv:1904.09708`](https://arxiv.org/abs/1904.09708); **Chen, Liang, Song, et al. (2020)** (**NeSS**), [`arXiv:2008.06662`](https://arxiv.org/abs/2008.06662); **Klinger, Liu, Dan, Crouse, Ram, Gray (2023)** (*Compositional Program Generation*), [`arXiv:2309.16467`](https://arxiv.org/abs/2309.16467): Standard seq2seq neural nets fail systematic recombination (`jump` + `twice`), whereas decoupling lexical grounding from symbolic syntax achieves systematic generalization.
- **Peng & Xiao (ICASSP 2025)**, *Dark Experience for Incremental Keyword Spotting*, [`arXiv:2409.08153`](https://arxiv.org/abs/2409.08153): Mitigates catastrophic forgetting during incremental classifier updates via rehearsal and logit distillation. Non-parametric prototype banks avoid gradient forgetting, **but remain vulnerable to vocabulary interference** (shrinking inter-class margins and false segmentation splits as phonetically close words are added), which SWARA will measure directly.

## 2. Verified Model Checkpoints, Licenses, Download Sizes & ONNX Compatibility

| Candidate Model | Exact Checkpoint ID | Params & Download Size | Verified License | ONNX & Python 3.12 Status | Role in SWARA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MFCC + CMVN** | N/A (NumPy/SciPy DSP) | `0` params; `0 MB` | Pure project code | Native Python `3.12` | **MVP Baseline (Phase 01)** |
| **Silero VAD** | `snakers4/silero-vad` | `~1–2 MB` official `.onnx` | **`MIT`** | Official ONNX + Python `3.12+` | **MVP VAD Trimmer** |
| **mHuBERT-147** | `utter-project/mHuBERT-147` | `~94.4M–95M` params; `model.safetensors = 378 MB` *(skip `4.74 GB` Faiss index!)* | **`CC-BY-NC-SA-4.0`** | `HubertModel`; exportable via `optimum-cli export onnx --task feature-extraction` or `torch.onnx` | **Primary SSL Backbone (Phase 02)** |
| **WavLM-Base+** | `microsoft/wavlm-base-plus` | `~94.7M` params; `pytorch_model.bin = ~378 MB` | **Microsoft UniSpeech License** *(custom terms)* | `WavLMModel`; ONNX-exportable (`torch.onnx` / `optimum`) | **Noise Robustness Ablation** |
| **HuBERT-Base** | `facebook/hubert-base-ls960` | `~95M–96M` params; `pytorch_model.bin = ~378 MB` | **`Apache-2.0`** | `HubertModel`; ONNX-exportable | **Permissive English Backup** |
| **IndicWav2Vec** | `ai4bharat/indicwav2vec-*` (e.g. `-hindi` / `_v1_telugu`) | `~95M` base (fairseq `.pt` base; HF CTC checkpoints) | **`Apache-2.0`** / **`MIT`** (varies by checkpoint) | Requires offline `fairseq -> HF -> ONNX` conversion for pure base | **Permissive Indic Backup** |
| **Whisper-Tiny** | `Systran/faster-whisper-tiny` | `~39M` total; `model.bin = 75.5 MB` (`78.2 MB` repo) | **`MIT`** | CTranslate2 (`faster-whisper`) or ONNX; `30 s` (`1500` frame) fixed encoder pad | **Baseline B3 (Local ASR) Only** |

**Important Download Guardrail:** When pulling `utter-project/mHuBERT-147`, download **only** `config.json`, `preprocessor_config.json`, and `model.safetensors` (`378 MB`). Do **not** pull `mhubert147_faiss.index` (`4.74 GB`).
