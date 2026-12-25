# SWARA — Acceptance Criteria (Phase 01–05)

> **Important:** Numerical thresholds in Section 2 are **unverified engineering targets** until benchmarked locally on real hardware and real human speech.

## 1. Functional MVP Acceptance Criteria (Mandatory Before Submission)

1. **Standalone Core Engine:** `swara.core` executes teaching, recognition, rejection, and virtual execution via CLI and unit tests with **zero** FastAPI/web/cloud imports.
2. **MFCC-DTW End-to-End Baseline (Phase 01):**
   - Enroll arbitrary non-hardcoded words with `1–5` audio demos.
   - Recognize isolated single words and 2-word combinations (`[MOD] [ACT]`) via connected/subsequence DTW.
   - Reject out-of-vocabulary inputs cleanly as `<UNKNOWN>`.
3. **Frozen SSL Upgrade (Phase 02):**
   - Swap `FeatureExtractor` to `mHuBERT-147` ONNX (`FP32` verified first) without altering parser or API contracts.
   - Measure and record real CPU P50/P95 latency, Peak RSS (`psutil`), and vocabulary interference across $N \in \{2, 5, 10, 20\}$ words.
4. **Compositional Generalization (Zero Hardcoding):**
   - Held-out combinations of independently taught `Modifier` + `Action` words execute exact primitive sequences without hardcoded word lists (`Lumo`, `Veko`).
   - Both prefix (`Veko Lumo`) and postfix (`Lumo Veko`) attachments work per binding configuration.
5. **Product Web Studio (Phase 04):**
   - Minimal interface matching `assets/swara-poster.png` supporting: voice recording (`16 kHz`), teaching new words, viewing/editing vocabulary memory, inspecting per-segment confidence/margin + AST trace, live 2D grid execution, and viewing benchmark JSON outputs.
   - Passes Playwright verification at desktop (`1440x900`) and mobile (`390x844`).
6. **Repository Hygiene & Security:**
   - `.gitignore` blocks `.env`, API keys, private recordings, datasets, and downloaded/exported model weights (`*.onnx`, `*.safetensors`, `*.bin`, `*.pt`, `*.wav`, etc.).
   - `pytest` and `ruff check` pass cleanly at freeze.

## 2. Quantitative Engineering Targets (`[UNVERIFIED — TO BE MEASURED]`)

| Evaluation Metric (Real Human Speech Primary) | MVP Go/No-Go Target | Stretch Target | Measurement Gate |
| :--- | :--- | :--- | :--- |
| 3-shot isolated real-human accuracy (10-way) | `>= 75%` *(unverified)* | `>= 88%` | Phase 03 |
| Unseen 2-word real-human composition accuracy | `>= 70%` *(unverified)* | `>= 85%` | Phase 03 |
| Open-set unknown rejection (`AUROC` / `FAR@10%FRR`) | `>= 0.85` / `<= 12%` *(unverified)* | `>= 0.92` / `<= 6%` | Phase 03 |
| Vocabulary interference (`N=2 -> N=20` accuracy delta) | Measured & reported honestly | `<= 10%` drop | Phase 02–03 |
| End-to-end CPU latency (`2 s` audio, Core Ultra 5 125H) | `<= 500 ms` P95 *(unverified)* | `<= 250 ms` P95 | Phase 02 |
| Live inference server Peak RSS | `<= 750 MB` *(unverified)* | `<= 450 MB` | Phase 02 / 04 |
| Synthetic `bulbul:v4-flash` cross-modal accuracy | Reported separately *(unverified)* | `>= 80%` | Phase 03 (if API verified) |
