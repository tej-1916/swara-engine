# Phase 01–05 — Compressed Hackathon Implementation Plan (Dec 26 – Dec 30, 2026)

> **Core Strategy:** Functional end-to-end MVP first (using simple MFCC-DTW on Day 1), then SSL upgrade (Day 2), real-human evaluation & Sarvam verification (Day 3), Web Studio & polish (Day 4), demo freeze (Dec 30).

## Global Constraints
- Python `3.12.13` (`uv` `.venv`), Arch Linux, Intel Core Ultra 5 125H CPU-only (`15 Gi` RAM).
- Zero hardcoded example words (`Lumo`, `Veko`) anywhere in `src/`.
- Core ML package (`src/swara/core/`) independent of `fastapi`, `web/`, and `sarvamai`.
- All accuracy, latency, and RAM figures remain unverified targets until measured locally.

## Review Focus (5 Edge Cases Pinned by Tests)
1. **Zero-pause co-articulated command** (`VekoLumo`) decodes `[Veko, Lumo]` without merging.
2. **Single word in trailing/leading silence** executes once without double-triggering.
3. **Unknown word (`Blorp`) & hybrid (`Veko Blorp`)** reject via `<UNK>` gate rather than partial hallucinated execution.
4. **Cross-lingual word order** (`Veko Lumo` prefix vs `Lumo Veko` postfix) parses deterministically via typed AST.
5. **Vocabulary interference on incremental enrollment** tracks margin and accuracy before/after adding confusable neighbors (`Lumo` + `Luma`).

---

## Compressed 4-Day Schedule

### Phase 01 — End-to-End MVP with MFCC-DTW Baseline (Dec 26)
- **Deliverables:** `pyproject.toml`, `uv.lock`, `src/swara/core/{audio,features,memory,decoder,grammar,executor,engine}.py`, `src/swara/cli.py`, unit + integration tests.
- **Tasks:**
  1. Lock minimal runtime dependencies via `uv` (`numpy`, `scipy`, `soundfile`, `onnxruntime`, `fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `pytest`, `httpx`, `ruff`).
  2. Implement `AudioPreprocessor` (16 kHz mono norm + energy VAD, Silero VAD ONNX hook) and `MFCCExtractor` (39-dim MFCC+$\Delta$+$\Delta\Delta$ + CMVN).
  3. Implement `VocabularyMemory` (SQLite + `.npz`), `ConnectedWordDecoder` (subsequence/connected DTW + `<UNK>` threshold), `CompositionalParser` (typed AST), `VirtualGridExecutor`, and `SwaraEngine`.
  4. Prove full end-to-end CLI flow (`teach Lumo`, `teach Veko`, `recognize "Veko Lumo"`, `reject "Blorp"`) on deterministic fixtures and real mic/WAV samples.
- **Exit Gate:** All 5 Review Focus unit tests + CLI end-to-end MVP test pass (`pytest`).

### Phase 02 — Frozen SSL Backbone (`mHuBERT-147` ONNX) & Interference Check (Dec 27)
- **Deliverables:** `scripts/export_backbone_onnx.py`, `src/swara/core/encoder_ssl.py`, CPU latency/RSS baseline, vocabulary interference test.
- **Tasks:**
  1. Export `utter-project/mHuBERT-147` (fetching **only** `model.safetensors` `378 MB` + configs, never the `4.74 GB` Faiss index; `CC-BY-NC-SA-4.0`) to FP32 ONNX (layer 8 output) and integrate `OnnxSSLExtractor` behind `FeatureExtractor`.
  2. Plug `silero-vad` (`MIT`, `~1–2 MB` ONNX) into `AudioPreprocessor`.
  3. Measure actual CPU latency (P50/P95) and Peak RSS (`psutil`) on Core Ultra 5 125H; run vocabulary interference test ($N=2 \to 5 \to 10$ words incl. confusable pairs).
  4. *Conditional Optimization (ONLY after SSL MVP works):* Test dev-only background centering + PCA compression and/or INT8 ONNX only if latency/accuracy requires it.
- **Exit Gate:** SSL end-to-end CLI passes all Phase 01 tests + measured latency/RSS logged.

### Phase 03 — Real Human Evaluation, Baselines & Sarvam Verification (Dec 28)
- **Deliverables:** `src/swara/eval/{datasets,baselines,metrics,runner}.py`, `src/swara/sarvam/{client,assistant}.py`, `benchmarks/results/summary.json`.
- **Tasks:**
  1. Run real-human episodic benchmarks ($K \in \{1, 3, 5\}$, 95% bootstrap CIs) on Speech Commands v2, MSWC Hindi/Tamil / Kathbath slices, MUSAN SNR splits, and local multi-speaker human Coined-Command Corpus.
  2. Compare SSL-DTW vs B1 (`MFCC-DTW`), B2 (`Pooled SSL Cosine`), and B3 (`faster-whisper` `tiny`).
  3. **Verify live Sarvam API key & Beta Testers access:** if available, run B4 (`saaras:v4` vanilla & `keyterms`) + separate `bulbul:v4-flash` synthetic evaluation table; if unavailable, record blocker in `DEFECT_TRACKER.md` and validate offline mocks.
- **Exit Gate:** Leakage checks pass; human vs synthetic reports strictly separated; real numbers recorded.

### Phase 04 — Minimal Web Voice Studio & End-to-End Verification (Dec 29)
- **Deliverables:** `src/swara/api/{app,schemas}.py`, `web/{index.html,styles.css,app.js}`, Playwright E2E test.
- **Tasks:**
  1. Expose thin FastAPI routes (`/api/teach`, `/api/recognize`, `/api/vocab`, `/api/benchmarks`, opt-in `/api/sarvam`).
  2. Build minimal alabaster Voice Studio matching `assets/swara-poster.png`: WebAudio 16 kHz mic capture, word teaching flow, vocabulary memory editor, confidence/margin + AST breakdown, live 2D grid playground, and benchmark dashboard (human vs synthetic tabs).
  3. Verify desktop (`1440x900`) and mobile (`390x844`) UI + WAV upload round-trip via Playwright.
- **Exit Gate:** Full Web Studio + Core Engine runs under measured `< 750 MB` RSS.

### Phase 05 — Demo Freeze, Regression Audit & Submission (Dec 30)
- **Tasks:** Final clean `pytest` + `ruff` check, `.gitignore` leak audit (`git status` / `git diff`), update `README.md` & `PROJECT_STATUS.md` with verified numbers only, final live demo rehearsal before hackathon submission.
