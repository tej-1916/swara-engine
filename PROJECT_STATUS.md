# SWARA — Project Status

**Last Updated:** 2026-12-26  
**Hackathon Deadline:** 2026-12-30  
**Current Gate:** Phase 01A Code Complete — **STOPPED at Phase 01A Acceptance Gate (Live Sarvam Execution Awaits Exported `SARVAM_API_KEY` in User Shell)**  
**Repository State:** `main` @ `4426bf7` + Phase 00 docs + Phase 01/01R-FIX `MFCC-DTW` engine + Phase 01A stdlib Sarvam TTS provider, dataset generator (`58 <= 60` API calls), benchmark runner, and mocked tests. Original failed human-speech benchmark (`acceptance_20261225T204342Z`) preserved untouched.

## Phase Roadmap (Compressed Dec 26 – Dec 30 Schedule)

| Phase | Target Date | Scope | Status | Gate Requirement |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 00** | Dec 26 | Research, verified citations & models, architecture, benchmark protocol, `.gitignore`, `AGENTS.md` | **Complete (Approved)** | Gate decisions & 10 corrections applied |
| **Phase 01** | Dec 26 | Core `uv` setup, `AudioPreprocessor`, **MFCC-DTW baseline MVP**, `VocabularyMemory`, `CompositionalParser`, `VirtualGridExecutor`, `cli.py` | **Complete** | `28/28` synthetic-fixture tests pass |
| **Phase 01R / 01R-FIX** | Dec 26 | Real-mic run failed (`2/7`, `0/5` known); diagnosed & fixed `DEF-006..009` (`35/35` tests pass) | **Repaired (Fresh Human Run Pending)** | Preserved `acceptance_20261225T204342Z` |
| **Phase 01A** | Dec 26 | Modular Sarvam `bulbul:v4-flash` TTS client, `en-IN`/`hi-IN`/`te-IN` dataset generator (`57` API + `1` smoke + `3` derived `paused_combo`), benchmark runner + JSON/MD reports, feedback doc | **Code Ready — Live Run Blocked (`BLK-001`)** | Run `docs/PHASE_01A.md` commands w/ live key |
| **Phase 02** | Dec 27 | `mHuBERT-147` ONNX FP32 export (`378 MB`), `silero-vad` ONNX, `OnnxSSLExtractor`, CPU latency/RSS profile, interference sweep | **Ready to Start After 01A Gate** | Working SSL CLI + measured CPU/RAM + interference |
| **Phase 03** | Dec 28 | Real-human episodic benchmarks + Sarvam `saaras:v4` baseline (B4) + MUSAN SNR sweeps | Not Started | Leakage checks + human vs synthetic separation |
| **Phase 04** | Dec 29 | FastAPI adapter + Minimal Alabaster Voice Studio UI (`web/`) + 2D grid + Playwright E2E | Not Started | Working UI under `< 750 MB` RSS |
| **Phase 05** | Dec 30 | Demo freeze, regression & `.gitignore` audit, final verified submission | Not Started | All tests pass; zero unverified claims |

## Data Track Separation
- **Real Human Speech (Preserved Failed Baseline):** `var/acceptance_20261225T204342Z/report.json` (`2/7` overall, `0/5` known-word cases, P50 `43.0 ms`, P95 `55.9 ms`, Peak RSS `116.8 MB`).
- **Diagnostic Replay (Phase 01R-FIX):** Read-only check on preserved clipped WAVs after fixing `DEF-006..009` (not an independent acceptance run).
- **Synthetic Sarvam TTS (`bulbul:v4-flash`):** Pipeline & mocked tests complete; live dataset/benchmark results pending `BLK-001` (never merged into human speech accuracy).
