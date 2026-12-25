# Phase 00 — Research, Feasibility & Architecture Charter

**Project:** SWARA — *Don't learn the AI's language. Let AI learn yours.*  
**Track:** Sarvam AI Year-End Hackathon 2026 — Beta Testers Track  
**Start Date:** 2026-12-26 | **Hackathon Deadline:** 2026-12-30  
**Status:** Phase 00 Approved Conditionally — Ready for Phase 01 Gate

## 1. Mission & Core Demonstration

SWARA is an entirely software-based, CPU-first adaptive speech engine designed to learn unfamiliar spoken words from 1–5 human demonstrations and execute previously unseen compositional commands without retraining the underlying neural network.

**Canonical Demonstration (Zero Hardcoding):**
- Teach spoken word `Lumo` $\rightarrow$ `PrimitiveAction(move_right)`
- Teach spoken word `Veko` $\rightarrow$ `MultiplierModifier(repeat=2)`
- Speak unseen combination `Veko Lumo` $\rightarrow$ parsed AST `Repeat(2, MoveRight)` $\rightarrow$ executes `[move_right, move_right]`
- Speak unseen out-of-vocabulary word `Blorp` $\rightarrow$ rejected as `<UNKNOWN>` below calibrated confidence/margin thresholds.

## 2. Engineering Constraints (Verified Locally)

| Constraint | Verified Local Baseline | Architectural Impact |
| :--- | :--- | :--- |
| Python runtime | Python `3.12.13` (`uv` `.venv`) | Exclude legacy pre-3.12 dependencies (`allosaurus`, `fairseq`, `webrtcvad`). |
| OS & CPU | Arch Linux, Intel Core Ultra 5 125H (`14` cores / `18` threads, `AVX2`, `AVX-VNNI`) | CPU-first execution (`onnxruntime`, tuned intra-op threads); no CUDA required. |
| GPU | No dedicated NVIDIA GPU | Zero GPU assumptions; optional OpenVINO EP evaluated only after MVP works. |
| Host RAM | `15 Gi` installed (`~3.2 Gi` free under desktop load) | Target compact ~95M-param models; build simple MFCC-DTW MVP first before SSL. |
| Privacy & Infra | Local workstation | Offline-first audio processing; zero Docker/K8s/vector DB/Node build bloat. |

## 3. MVP-First Execution Strategy (Compressed 4-Day Schedule)

1. **MVP-first before optimization:** Deliver a working end-to-end pipeline (`Audio -> Feature Extractor -> VocabularyMemory -> Subsequence/Connected DTW -> Typed AST Parser -> Executor -> CLI/Web Studio`) using a **simple MFCC-DTW baseline first** (Phase 01), then swap in the frozen **SSL (`mHuBERT-147` ONNX) encoder** (Phase 02).
2. **Targets are hypotheses, not claims:** Every accuracy, latency, and RAM target across Phase 00 documents is an `[UNVERIFIED TARGET]` until measured locally on real hardware.
3. **Real human speech leads:** Evaluation prioritizes real human speech across English and Indian languages; `bulbul:v4-flash` synthetic speech results are tracked and reported separately.
4. **Incremental vocabulary interference:** Rather than assuming zero forgetting, explicitly test recognition degradation and margin collapse as confusable words are added ($N=2 \dots 20$).

## 4. Target Repository Layout

```text
SWARA/
├── .gitignore
├── AGENTS.md
├── PROJECT_STATUS.md
├── pyproject.toml
├── uv.lock
├── README.md
├── assets/
│   └── swara-poster.png
├── docs/
│   ├── PHASE_00.md
│   ├── RESEARCH.md
│   ├── ARCHITECTURE.md
│   ├── BENCHMARK_PROTOCOL.md
│   ├── SARVAM_INTEGRATION.md
│   ├── RISK_REGISTER.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── ACCEPTANCE_CRITERIA.md
│   ├── DEFECT_TRACKER.md
│   └── GATE_DECISIONS.md
├── scripts/
│   ├── export_backbone_onnx.py      # Offline HF -> ONNX export (FP32 first)
│   ├── calibrate_background.py      # Optional post-MVP centering + PCA matrix
│   └── run_benchmarks.py            # Reproducible benchmark CLI
├── src/
│   └── swara/
│       ├── __init__.py
│       ├── core/                    # Pure offline ML + parser (zero web/cloud deps)
│       │   ├── audio.py             # 16 kHz PCM normalization + VAD
│       │   ├── features.py          # FeatureExtractor protocol + MFCC baseline
│       │   ├── encoder_ssl.py       # Frozen ONNX SSL wrapper (mHuBERT-147 / WavLM)
│       │   ├── memory.py            # VocabularyMemory (SQLite + NPZ templates)
│       │   ├── decoder.py           # Subsequence & Connected-Word DTW + <UNK> gate
│       │   ├── grammar.py           # Typed compositional AST parser
│       │   ├── executor.py          # Virtual 2D grid command simulator
│       │   └── engine.py            # Independent core facade
│       ├── sarvam/                  # Opt-in cloud adapter (verified separately)
│       │   ├── client.py
│       │   └── assistant.py
│       ├── eval/                    # Leakage-guarded benchmarks & bootstrap CIs
│       │   ├── datasets.py
│       │   ├── baselines.py
│       │   ├── metrics.py
│       │   └── runner.py
│       ├── api/                     # Thin FastAPI gateway
│       │   ├── app.py
│       │   └── schemas.py
│       └── cli.py
├── web/                             # Minimal static Voice Studio (HTML/CSS/ESM)
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── tests/
    ├── unit/
    ├── integration/
    └── eval/
```
