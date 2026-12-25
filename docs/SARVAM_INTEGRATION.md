# Phase 00 — Sarvam AI Integration Strategy

> **Verification Constraint:** Public capabilities below were verified from `docs.sarvam.ai` web documentation (`2026-12-26`). **Live API key validity, Beta Testers track quota, and private beta models have NOT yet been verified via live HTTP execution** and are tracked as an open Phase 03 blocker in `docs/DEFECT_TRACKER.md`.

## 1. Confirmed Public Docs vs. Unverified Beta Assumptions

| Item | Status | Verified Documentation (`docs.sarvam.ai`) | Assumption Guardrail |
| :--- | :--- | :--- | :--- |
| **STT: `saaras:v4`** | **Documented (Public API)** | `POST https://api.sarvam.ai/speech-to-text` (<=30 s), Batch (<=2 h, diarization), WebSocket `wss://api.sarvam.ai/speech-to-text/ws`, Python SDK `sarvamai>=0.1.50`. 22 Indic languages + `en-IN`; `transcribe`, `translate`, `verbatim`, `translit`, `codemix` modes; `keyterms` (<=50 terms, <=64 chars). Legacy `saarika:*` & `saaras:v3` superseded. | Do **not** assume keyterms teach acoustic prototypes for unwritten/coined phonemes—verify empirically in B4. |
| **TTS: `bulbul:v4-flash`, `bulbul:v3`** | **Documented (Public API)** | `bulbul:v4-flash`: `<250 ms` TTFA, 200+ persona voices, 11 languages (`hi-IN`, `bn-IN`, `ta-IN`, `te-IN`, `gu-IN`, `kn-IN`, `ml-IN`, `mr-IN`, `pa-IN`, `od-IN`, `en-IN`), prosody controls. | Synthetic speech evaluation is reported **separately** from human speech metrics. |
| **Translation: `mayura:v1`, `sarvam-translate:v1`** | **Documented (Public API)** | `mayura:v1` (conversational/code-mixed, 10 Indic + EN); `sarvam-translate:v1` (formal, 22 Indic + EN). | Optional UI localization only. |
| **LLM: `sarvam-105b`, `sarvam-105b-conversations`** | **Documented (Public API)** | `POST /v2/chat/completions`; `sarvam-30b` & `sarvam-m` deprecated/removed on API (`sarvam-30b` open weights remain separate). | Do **not** call deprecated `sarvam-30b`/`sarvam-m` API IDs. |
| **Beta Testers Private Endpoints / Acoustic Adapter API / Voice Cloning** | **UNVERIFIED — NOT ASSUMED** | No live credentials or private beta endpoints tested yet in this repo. | Must verify API key & account entitlements in Phase 03 before claiming any Beta feature. |

## 2. Proposed Integrations (Strictly Optional, Offline-Safe)

1. **Scientific Baseline B4 (`saaras:v4` Vanilla & Keyterms):**
   - Benchmark `saaras:v4` (`transcribe` & `translit`) with and without `keyterms` on identical coined-word and Indic test recordings used for SWARA, answering the core README research question.
2. **Cross-Modal Human-to-Synthetic Evaluation (`bulbul:v4-flash`):**
   - Enroll words from real human voices, test recognition against `bulbul:v4-flash` voices across Indian accents/genders, and report synthetic accuracy in a dedicated non-human benchmark table.
   - Optional UI spoken feedback confirming learned/executed commands in Indian languages.
3. **Multilingual Teaching Intent Helper (`saaras:v4` + `sarvam-105b`):**
   - Optional helper translating natural spoken instructions (*"when I say Lumo, move right"*) into suggested semantic bindings, while target word audio is still learned locally.

## 3. Security, Privacy & Fallback Controls
- API key supplied strictly via `SARVAM_API_KEY` environment variable (`.env` gitignored; never logged or committed).
- Core engine (`swara.core`) runs 100% locally with zero network dependency; if `SARVAM_API_KEY` is absent or API access is unverified, Sarvam UI/eval panels degrade cleanly to explicit `Offline / Unverified` status without blocking the MVP.
- All verified cloud responses are SHA256-cached locally in gitignored `benchmarks/cache/` to stay within starter credit bounds (`₹100` documented sign-up credits).
