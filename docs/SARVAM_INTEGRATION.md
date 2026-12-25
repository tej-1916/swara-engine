# Phase 00/01A — Sarvam AI Integration Strategy & Verified Specs

> **Verification Constraint (`2026-12-26`):** Public API specifications below were verified from `docs.sarvam.ai`. **Live API key execution could not run in the agent subshell because `SARVAM_API_KEY` was absent from the inherited process environment (`BLK-001`).** Live verification commands are documented in `docs/PHASE_01A.md`.

## 1. Confirmed Public Docs vs. Unverified Beta Assumptions

| Item | Status | Verified Documentation (`docs.sarvam.ai`) | Assumption Guardrail |
| :--- | :--- | :--- | :--- |
| **TTS: `bulbul:v4-flash`** | **Implemented in `swara.sarvam.tts` (Live check pending `BLK-001`)** | `POST https://api.sarvam.ai/text-to-speech`; header `api-subscription-key`; JSON fields `text` (<=2,500 chars), `target_language_code`, `model="bulbul:v4-flash"`, `speaker` (`<name>_<lang>_<style>`, default `shubh_enhi_ads`), `pace` (`0.6–1.5`), `speech_sample_rate` (`8000`–`48000`, SWARA uses `16000`), `enable_preprocessing`. Documented rate: `₹2.00 / 1,000 chars` (`bulbul:v3` `₹3.00 / 1,000 chars`). | Persona IDs from v3 and v4 are incompatible. Synthetic TTS eval results MUST be reported strictly separately from real human speech. |
| **Credits / Errors** | **Documented** | Unified org credit pool; `402` (`insufficient_quota_error`) on empty balance vs `429` on rate limit. No public programmatic balance endpoint verified. | `SarvamTTSClient` halts immediately on `401`/`402`/`403` and enforces local `max_samples_budget=60`. |
| **STT: `saaras:v4`** | **Documented (Phase 03)** | `POST https://api.sarvam.ai/speech-to-text`, Batch, WS `wss://api.sarvam.ai/speech-to-text/ws`; 22 Indic langs + `en-IN`; `transcribe`/`translate`/`verbatim`/`translit`/`codemix`; `keyterms` (<=50). | Legacy `saarika:*` & `saaras:v3` superseded. Keyterms do not learn acoustic prototypes for unwritten sounds. |
| **Translation: `mayura:v1`, `sarvam-translate:v1`** | **Documented (Optional)** | `mayura:v1` (10 Indic + EN conversational); `sarvam-translate:v1` (22 Indic + EN formal). | Optional UI localization only. |
| **LLM: `sarvam-105b`, `sarvam-105b-conversations`** | **Documented (Optional)** | `POST /v2/chat/completions`. `sarvam-30b` & `sarvam-m` removed/deprecated on hosted API. | Never call deprecated model IDs. |
| **Private Beta Models / Custom Acoustic Adapters / Voice Cloning** | **UNVERIFIED — NOT ASSUMED** | No live credentials/entitlements tested in this shell. | Report unavailable rather than inventing access. |

## 2. Implemented Phase 01A Integration (`src/swara/sarvam/tts.py`)
- Stdlib HTTP (`urllib.request`) — **zero extra dependencies**.
- Env-only `SARVAM_API_KEY` authentication; redacts secrets from all errors and never writes secrets to cache metadata.
- Request timeouts (`30 s`), bounded retries (`3`) on `429`/`5xx`/transient network errors with `Retry-After` handling.
- SHA256 content-addressed cache (`benchmarks/cache/sarvam_tts/`) storing validated, normalized `16 kHz` mono PCM16 WAVs + usage/latency JSON metadata.
- Budget enforcement (`max_samples_budget=60`, `max_chars_budget=5000`) and estimated INR cost tracking.
- Verified persona IDs used in `scripts/generate_sarvam_dataset.py`:
  - Enrollment: `shubh_enhi_ads`, `kavya_hi_conversational`
  - Evaluation (disjoint): `ishita_hi_devotional`, `simran_en_customer`
