# SWARA — Sarvam Beta Testing & Product Feedback Report

> **Verification Status (`2026-12-26`):** Live API execution was **not** completed inside the automated agent shell because `SARVAM_API_KEY` was not inherited into the subshell (`BLK-001`). **No subjective audio evaluations, latency measurements, or live failure claims are fabricated here.** This document separates verified documentation observations from pending live empirical beta checks.

## 1. Documentation-Verified Developer Experience Feedback (`docs.sarvam.ai`)

| Area | Verified Observation | Actionable Feedback for Sarvam Team |
| :--- | :--- | :--- |
| **Credits / Balance API** | Unified credit balance draws across STT/TTS/LLM (`402 insufficient_quota_error` on exhaustion), distinct from `429` rate limits. | **High value:** Expose a lightweight read-only `GET /v1/billing/balance` (or credit-remaining response header) so CI/hackathon benchmark harnesses can verify remaining budget *before* launching bulk runs without probing with paid calls. |
| **Persona ID Discovery (`bulbul:v4-flash`)** | `bulbul:v4-flash` uses `<name>_<lang>_<style>` IDs (200+ voices), while `bulbul:v3` uses flat speaker names; passing v3 names to v4 fails. | **High value:** Provide a programmatic `GET /text-to-speech/voices?model=bulbul:v4-flash` endpoint returning valid speaker IDs, primary language tags, and gender metadata for reproducible multi-speaker benchmarking. |
| **Model Deprecation Hygiene** | Legacy `saarika:*`, `saaras:v3`, `sarvam-30b`, and `sarvam-m` docs clearly mark deprecations, while `bulbul:v4-flash` requires explicit `model` selection (defaulting silently to `bulbul:v3`). | Return `x-sarvam-model-resolved` response header on REST TTS/STT responses so evaluation logs can confirm exact model versions served. |
| **Cross-Lingual Flexibility** | Docs state `bulbul:v4-flash` persona language tags are non-restrictive (`language_code` drives text normalization across `en-IN`, `hi-IN`, `te-IN`). | Great design for multilingual/code-mixed evaluation! Document per-language pronunciation quirks for coined/nonce words (e.g., `"zaro"`, `"tavi"` vs native-script spellings). |

## 2. Pending Live Empirical Checks (To Populate After Running Phase 01A Locally)

Run the exact commands in `docs/PHASE_01A.md`, then fill these slots from real generated WAVs & `benchmarks/results/phase01a_sarvam_synthetic.json`:

- [ ] Authenticated `bulbul:v4-flash` minimal smoke call HTTP status & TTFA/latency (ms).
- [ ] Invented-word pronunciation fidelity (`zaro`, `tavi`, `zara` in `en-IN` vs Devanagari `ज़ारो`/`तावी` in `hi-IN` vs Telugu `జారో`/`తావీ` in `te-IN`).
- [ ] Cross-persona consistency (`shubh_enhi_ads`/`kavya_hi_conversational` vs `ishita_hi_devotional`/`simran_en_customer`).
- [ ] Actual `pace` (`0.92`, `1.00`, `1.08`) duration scaling ratio vs requested rate.
- [ ] `429` / `5xx` retry rate and observed `estimated_cost_inr` across the 58-call budget.
- [ ] Any private beta model availability or entitlement errors returned by the hackathon key.
