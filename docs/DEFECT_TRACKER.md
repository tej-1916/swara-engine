# SWARA — Defect & Blocker Tracker

Track active defects, verification gaps, and environment blockers honestly. Never mark an item resolved without observed verification output.

| ID | Severity | Component | Description | Status | Owner / Next Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BLK-001** | **High** | `swara.sarvam` | Live Sarvam API credentials (`SARVAM_API_KEY`), Beta Testers track entitlements, and actual `saaras:v4` / `bulbul:v4-flash` / `sarvam-105b` quota access have **not** been tested live against `api.sarvam.ai`. | **Open (Unverified)** | Obtain/verify `SARVAM_API_KEY` and run smoke connectivity check in Phase 03 before claiming any live Sarvam benchmark. |
| **BLK-002** | **Medium** | `models/` | `utter-project/mHuBERT-147` ONNX export (`model.safetensors`, `378 MB`) and Core Ultra 5 125H CPU latency/RSS have not yet been measured locally (`torchaudio`/`transformers`/`optimum` not installed yet). | **Open (Phase 02)** | Export FP32 ONNX in Phase 02 (explicitly excluding `4.74 GB` Faiss index) and profile actual P50/P95 latency + RSS. |
| **BLK-003** | **Medium** | `eval/` | Real-human multi-speaker Coined-Command Corpus (`>= 4` speakers, coined words + unseen 2–3 word combos) has not yet been recorded/curated. | **Open (Phase 03)** | Record clean, consent-cleared multi-speaker human audio locally (kept gitignored) before Phase 03 benchmark run. |
| **BLK-004** | **Low** | Tooling / Env | Data Agent Kit GCP plugin unconfigured at session start (`dak-setup`). | **Deferred / Not Needed** | Unused for local CPU-first hackathon build; configure only if GCP BigQuery/GCS integration is later adopted. |
| **DEF-001** | **Resolved** | `docs/RESEARCH.md` | Initial Phase 00 planning identified two mismatched paper IDs/authors in secondary search summaries (`2501.07166` vs real `arXiv:2409.08153`; Qiu vs Klinger et al. `arXiv:2309.16467`). | **Fixed in Phase 00** | Verified directly against primary `arxiv.org` records before writing `docs/RESEARCH.md`. |
