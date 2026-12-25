# SWARA — Project Status

**Last Updated:** 2026-12-26  
**Hackathon Deadline:** 2026-12-30  
**Current Gate:** Phase 00 Approved Conditionally — **STOPPED at Phase 01 Implementation Gate**  
**Repository State:** `main` @ `4426bf7` + Phase 00 governance/architecture documentation and `.gitignore` (zero ML dependencies installed, zero engine code written)

## Phase Roadmap (Compressed Dec 26 – Dec 30 Schedule)

| Phase | Target Date | Scope | Status | Gate Requirement |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 00** | Dec 26 | Research, verified citations & models, architecture, benchmark protocol, risk/defect/acceptance docs, `.gitignore`, `AGENTS.md` | **Complete (Awaiting Phase 01 Go)** | Gate decisions & 10 corrections applied |
| **Phase 01** | Dec 26 | Core `uv` setup, `AudioPreprocessor`, **MFCC-DTW baseline MVP**, `VocabularyMemory`, `CompositionalParser`, `VirtualGridExecutor`, `cli.py` | **Next (Pending Approval)** | End-to-end CLI demo + all 5 Review Focus tests pass |
| **Phase 02** | Dec 27 | `mHuBERT-147` ONNX FP32 export (`378 MB`), `silero-vad` ONNX, `OnnxSSLExtractor`, CPU latency/RSS profile, vocabulary interference sweep | Not Started | Working SSL CLI + measured CPU/RAM + interference log |
| **Phase 03** | Dec 28 | Real-human episodic benchmarks (B1–B3), MUSAN SNR sweeps, live Sarvam credential verification (B4 + separate synthetic report if verified) | Not Started | Leakage checks + real human vs synthetic split reports |
| **Phase 04** | Dec 29 | Thin FastAPI adapter + Minimal Alabaster Voice Studio UI (`web/`) + 2D grid + Playwright E2E test | Not Started | Working Web Studio under `< 750 MB` measured RSS |
| **Phase 05** | Dec 30 | Demo freeze, regression & `.gitignore` audit, `README.md` final verified results, live submission rehearsal | Not Started | All tests pass; zero unverified claims |

## Verified vs. Open Items
- **Verified in Phase 00:** Hardware (`Core Ultra 5 125H`, `15 Gi` RAM, Arch Linux, Python `3.12.13`), primary arXiv paper citations, HF model sizes/licenses (`mHuBERT-147`, `WavLM-Base+`, `hubert-base-ls960`, `silero-vad`, `faster-whisper-tiny`), and public `docs.sarvam.ai` specs.
- **Remaining Open Blockers:**
  - `BLK-001`: Live `SARVAM_API_KEY` & Beta Testers quota access unverified.
  - `BLK-002`: Local `mHuBERT-147` ONNX export, latency, and RSS unmeasured.
  - `BLK-003`: Multi-speaker real-human Coined-Command Corpus not yet recorded.
- **Claims Policy:** Zero accuracy, latency, or memory numbers have been measured yet; all numerical thresholds in `docs/` are unverified targets.
