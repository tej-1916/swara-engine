# AGENTS.md — SWARA Engineering & Research Rules

## 1. Environment & Dependency Management
- **Platform:** Arch Linux, Python `3.12.13`, Intel Core Ultra 5 125H CPU-only (`15 Gi` RAM). Never require CUDA or NVIDIA GPUs.
- **Package Manager:** Use `uv` exclusively (`pyproject.toml` + `uv.lock`). Never run global `pip install`.
- **Standard Commands (Phase 01+):**
  - Sync environment: `uv sync`
  - Run unit/integration tests: `uv run pytest tests/unit tests/integration`
  - Lint & format check: `uv run ruff check src tests`
  - Headless CLI: `uv run python -m swara.cli --help`
  - Web Voice Studio (Phase 04+): `uv run uvicorn swara.api.app:app --host 127.0.0.1 --port 8000`

## 2. Hard Architectural Boundaries
- **Core Isolation:** `src/swara/core/` MUST NOT import `fastapi`, `uvicorn`, `web/`, or `sarvamai`.
- **MVP-First Order:** Implement and test the `MFCC-DTW` pipeline end-to-end (Phase 01) before adding `mHuBERT-147` ONNX (Phase 02) or post-MVP optimizations (PCA, INT8, OpenVINO).
- **Zero Hardcoding:** Never hardcode demo words (`Lumo`, `Veko`) or phonemes inside `src/`.
- **Clean Interfaces:** All acoustic frontends implement `FeatureExtractor` (`extract(audio_16k) -> np.ndarray[T, D]`); Sarvam code lives strictly in `src/swara/sarvam/`.

## 3. Scientific Integrity & Evaluation Rules
- **No Unverified Claims:** Treat all Phase 00 accuracy, latency, and memory numbers as targets until actually measured and logged in `benchmarks/results/`.
- **Real Human Speech First:** Real human speech is primary; report Sarvam `bulbul:v4-flash` synthetic speech evaluations separately—never merge them into human accuracy.
- **Test Vocabulary Interference:** Evaluate accuracy and decision margin degradation as vocabulary grows ($N=2 \to 20$ incl. confusable pairs); never claim "zero forgetting" without empirical interference evidence.
- **No Train-Test Leakage:** Fit thresholds, centering/PCA, and calibration strictly on dev splits; keep test speakers, held-out multi-word compositions, and `musan_test` noise files disjoint.
- **No Unverified Cloud Assumptions:** Verify `SARVAM_API_KEY` and beta entitlements live before claiming Sarvam API results; track unresolved gaps in `docs/DEFECT_TRACKER.md`.

## 4. Security & Git Hygiene
- **Never Commit Secrets, Recordings, or Weights:** Ensure `.env`, API keys, `.wav`/audio recordings, datasets, `.onnx`/`.safetensors`/`.pt`/`.bin` model weights, and `.db`/`.npz` caches remain untracked via `.gitignore`.
- **Model Fetch Guardrail:** When downloading `utter-project/mHuBERT-147`, fetch only `model.safetensors` (`378 MB`) and config JSONs—never pull `mhubert147_faiss.index` (`4.74 GB`).
- **UI Palette (`web/`):** Align with `assets/swara-poster.png` (alabaster `#F7F5F2`, charcoal `#18181B`, warm terracotta/amber or slate accents—no violet/lavender).
- **Check Before Every Gate:** Run `pytest`, `ruff check`, and `git status` before closing any phase; update `PROJECT_STATUS.md` and `docs/GATE_DECISIONS.md`.
