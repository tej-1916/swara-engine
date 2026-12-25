# Phase 00 — System Architecture

> **Engineering Targets Disclaimer:** All latency, memory, and accuracy targets cited below are unverified design targets to be measured empirically in Phases 01–03.

## 1. Architectural Principles

1. **MVP-First Progression:** Build and verify the full end-to-end pipeline first with a deterministic **MFCC-DTW** feature extractor (Phase 01), then plug in the frozen **ONNX SSL backbone (`mHuBERT-147`)** via the `SpeechEncoder` protocol (Phase 02). Defer optional optimizations (INT8 quantization, PCA whitening, OpenVINO EP) until the FP32 MVP passes functional checks.
2. **Core Engine Independence:** `src/swara/core/` has zero imports from `fastapi`, `web/`, or `sarvamai`. It runs identically from unit tests, CLI, and API server.
3. **Continuous Phrase Support:** Multi-word commands (`Veko Lumo`) may be spoken with or without pauses; frame-level subsequence/connected-word DTW decodes continuous frames rather than collapsing utterances into one pooled vector.
4. **Zero Hardcoding:** Words (`Lumo`, `Veko`) are runtime data bound to typed semantic roles in `VocabularyMemory`, never code constants.

## 2. System Component Diagram

```mermaid
flowchart LR
    subgraph UI["web/ Static Studio & CLI"]
        MIC["16kHz Mono WAV / Browser Mic"]
        TEACH["Teach Word + Semantic Role"]
        GRID["Live 2D Virtual Agent"]
    end

    subgraph API["swara.api (Thin FastAPI Adapter)"]
        REST["REST / JSON Endpoints"]
    end

    subgraph CORE["swara.core (100% Offline Engine)"]
        AUD["AudioPreprocessor (16kHz + Silero VAD)"]
        FEAT["FeatureExtractor Protocol\n(Phase 01: MFCC | Phase 02: mHuBERT-147 ONNX)"]
        MEM["VocabularyMemory (SQLite + NPZ Templates)"]
        DEC["Connected-Word DTW Decoder + <UNK> Gate"]
        PAR["Typed Compositional AST Parser"]
        EXE["VirtualGridExecutor"]
    end

    subgraph SARVAM["swara.sarvam (Opt-In Only)"]
        API_S["Saaras v4 / Bulbul v4-flash / Sarvam-105B"]
    end

    MIC --> REST --> AUD --> FEAT --> DEC
    TEACH --> REST --> MEM
    FEAT --> MEM
    MEM <--> DEC
    DEC --> PAR --> EXE --> GRID
    REST -. "Gated by SARVAM_API_KEY + Toggle" .-> API_S
```

## 3. Recognition & Compositional Execution Flow

```mermaid
sequenceDiagram
    participant U as Spoken Audio ("Veko Lumo")
    participant A as AudioPreprocessor + VAD
    participant F as FeatureExtractor (MFCC -> mHuBERT ONNX)
    participant D as Connected-Word DTW Decoder
    participant G as Open-Set Gate (<UNK> + Margin)
    participant P as Typed AST Parser + Executor

    U->>A: 16kHz Mono Float32 Audio
    A->>F: Voiced Segment Frames
    F->>D: Normalized Frame Features X [T x D]
    D->>D: Cosine/Euclidean Frame Matrix vs Enrolled Templates + <UNK> State
    D->>G: Candidate Spans [(w1, score, margin), (w2, score, margin)]
    alt Any span fails score >= tau_accept OR margin >= tau_margin
        G-->>U: Reject / Emit <UNKNOWN> (No Execution)
    else All spans pass
        G->>P: [Token(Veko, MOD:repeat=2), Token(Lumo, ACT:move_right)]
        P-->>U: AST Repeat(2, MoveRight) -> [move_right, move_right]
    end
```

## 4. Module Interfaces

### 4.1 `swara.core.features` (`FeatureExtractor` Protocol)
```python
class FeatureExtractor(Protocol):
    name: str
    frame_rate_hz: float
    feature_dim: int
    def extract(self, audio_16k: np.ndarray) -> np.ndarray:
        """Return L2-normalized frame sequence [T, D] (float32)."""
```
- **Phase 01 Implementation (`MFCCExtractor`):** Pure NumPy/SciPy `39`-dim log-Mel/MFCC + $\Delta$ + $\Delta\Delta$ with utterance CMVN (`100 Hz`, zero ML weight download).
- **Phase 02 Implementation (`OnnxSSLExtractor`):** Frozen `utter-project/mHuBERT-147` exported to ONNX (`FP32` first), extracting intermediate transformer hidden layer `L=8` (`50 Hz`, `D=768`), L2-normalized per frame. *(Post-MVP option: background mean centering + `768 -> 128` PCA projection fitted strictly on unlabeled dev speech).*

### 4.2 `swara.core.memory` (`VocabularyMemory`)
- Stores per learned entry: `word_id`, `label`, `semantic_role` (`PrimitiveAction | MultiplierModifier | DirectionModifier | SequenceCombinator`), `binding` JSON, pooled prototype vector, and up to `K=5` exemplar frame sequences (`float32`/`float16` `.npz` + SQLite metadata).
- Supports `enroll()`, `add_example()`, `remove_word()`, and `list_words()`.

### 4.3 `swara.core.decoder` (`ConnectedWordDecoder`)
- Computes frame similarity matrices against all enrolled word templates ($K \le 5$ per word).
- Runs **one-pass connected-word dynamic programming (Level-Building / Subsequence DTW)** with:
  - Local warp bounds (`1–3` input frames per template step / max skip `1`) preventing collapsed 1-frame matches;
  - Inter-word transition penalty $\lambda_{\text{trans}}$ preventing spurious splitting of single words;
  - Explicit `<UNK>` filler/garbage path scored at baseline threshold $\tau_{\text{unk}}$.
- Applies dual **open-set verification** on each decoded span: combined alignment/pooled score $\ge \tau_{\text{accept}}$ AND runner-up margin $\ge \tau_{\text{margin}}$ (when $|V| \ge 2$).

### 4.4 `swara.core.grammar` (`CompositionalParser`)
- Typed AST nodes: `ActionNode`, `RepeatNode(count, child)`, `InvertNode(child)`, `SequenceNode(children)`.
- Supports `prefix` (`Veko Lumo`), `postfix` (`Lumo Veko`), and unambiguous `nearest` modifier binding without hardcoded vocabulary strings.
- Emits structured diagnostic trace even when rejecting `<UNKNOWN>`.

## 5. Dependency Profile (`uv` + Python 3.12)

- **Phase 01 Core MVP:** `numpy`, `scipy`, `soundfile`, `onnxruntime`, `fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart`
- **Phase 02–03 Export & Benchmarks (`[eval]`):** `torch` (CPU wheel), `transformers`, `optimum[onnxruntime]`, `datasets`, `faster-whisper`, `psutil`, `scikit-learn`
- **Phase 03–04 Optional Cloud (`[sarvam]`):** `sarvamai>=0.1.50`
- **Dev & Test (`[dev]`):** `pytest`, `httpx`, `ruff`, `playwright`
