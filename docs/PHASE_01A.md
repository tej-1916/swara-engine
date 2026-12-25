# Phase 01A — Sarvam-Powered Automated Speech Evaluation

**Status:** Code & Offline Verification Complete — **Live API Execution Blocked (`BLK-001`: `SARVAM_API_KEY` not visible in this subshell environment)**  
**Updated:** 2026-12-26

> **Honest Reporting Notice:** Zero live Sarvam HTTP requests, zero live WAV datasets, and zero synthetic TTS benchmark numbers were generated during this session because `SARVAM_API_KEY` was not inherited into the agent shell (and no `.env` exists in the repo). All mocked tests verify client contracts, retries, caching, budget guards, and benchmark schema only.

## 1. Architecture & Zero-Dependency Provider

- **`src/swara/sarvam/tts.py`** — Pure Python stdlib HTTP (`urllib.request`) + existing `numpy`/`soundfile`/`pydantic` (`0` new dependencies!).
  - Verified endpoint (`docs.sarvam.ai`): `POST https://api.sarvam.ai/text-to-speech` (`api-subscription-key` header).
  - Defaults: `model="bulbul:v4-flash"`, `speaker="shubh_enhi_ads"`, `speech_sample_rate=16000`, `enable_preprocessing=True`, `pace=1.0`, `timeout_s=30.0`, `max_retries=3`.
  - Error classification: `SarvamAuthError` (`401`/`403` or missing key), `SarvamQuotaError` (`402 insufficient_quota_error`), `SarvamRateLimitError` (`429` with `Retry-After` honoring), `SarvamBudgetError` (`max_samples_budget=60`, `max_chars_budget=5000`), `SarvamAPIError` (invalid JSON/WAV/base64/5xx).
  - Secret safety: `_redact_secret()` strips any key substring from exception messages and never writes keys into cache JSON.
  - Content-addressed SHA256 cache under gitignored `benchmarks/cache/sarvam_tts/` storing normalized 16 kHz mono PCM16 WAVs + usage/latency JSON metadata.
  - Budget & latency tracking via `TTSUsageTracker` and `get_budget_status()`.

## 2. Budgeted Dataset Plan (`scripts/generate_sarvam_dataset.py`)

- **Languages:** `en-IN` (English), `hi-IN` (Hindi), `te-IN` (Telugu).
- **Verified `bulbul:v4-flash` persona IDs (`docs.sarvam.ai`):**
  - Enrollment: `shubh_enhi_ads`, `kavya_hi_conversational`
  - Evaluation (strictly disjoint from enrollment): `ishita_hi_devotional`, `simran_en_customer`
- **API Budget Breakdown (`58 <= 60` total live API calls):**
  - Smoke check: **`1` call** (`"ok"` in `en-IN`).
  - Enrollment split: `7` calls/lang (`3` action, `3` modifier, `1` confusable) × `3` langs = **`21` calls**.
  - Dev sanity split (excluded from eval reporting): `3` calls/lang × `3` langs = **`9` calls**.
  - Held-out eval split: `9` calls/lang (`isolated_action`, `isolated_modifier`, `2x continuous_combo`, `2x reversed_combo`, `unknown_word`, `hybrid_known_unknown`, `confusable_query`) × `3` langs = **`27` calls**.
  - Locally derived `paused_combo`: `1` clip/lang stitched from eval `isolated_modifier` + `0.35 s` silence + eval `isolated_action` (`0` extra API calls).
  - **Estimated cost:** ~`500–600` input characters ≈ **`₹1.00–₹1.20`** at documented `bulbul:v4-flash` rate (`₹2.00 / 1,000 chars`).
  - **Storage:** Gitignored `data/sarvam_eval_v1/` and `benchmarks/cache/sarvam_tts/`.

## 3. Automated Benchmark Engine (`scripts/run_sarvam_benchmark.py`)

- Evaluates frozen default `DecoderConfig()` on held-out `split == "eval"` ONLY (never mixes `dev` into reported metrics; never tunes thresholds on eval clips; asserts `enroll_speakers ∩ eval_speakers == ∅`).
- Conditions: `1shot_base`, `3shot_base`, `3shot_with_confusable` (measuring vocabulary interference delta!).
- Outputs strictly labeled `speech_type: synthetic_sarvam_bulbul_v4_flash`:
  - `benchmarks/results/phase01a_sarvam_synthetic.json`
  - `benchmarks/results/phase01a_sarvam_synthetic.md`

## 4. Exact Reproduction Commands (Run in Terminal Where `SARVAM_API_KEY` Is Exported)

```bash
# 0. Verify key presence safely (never prints value)
python3 -c "import os; print('SET' if os.environ.get('SARVAM_API_KEY') else 'MISSING')"

# 1. Inspect plan & estimated cost (0 API calls)
uv run python scripts/generate_sarvam_dataset.py --dry-run

# 2. Single minimal authenticated TTS smoke check (1 API call)
uv run python scripts/generate_sarvam_dataset.py --smoke-only

# 3. Generate & cache budgeted dataset (<= 58 live API calls incl. smoke)
uv run python scripts/generate_sarvam_dataset.py --skip-smoke

# 4. Run reproducible MFCC-DTW synthetic benchmark & write JSON + Markdown reports
uv run python scripts/run_sarvam_benchmark.py
```

*(Note: `--skip-smoke` avoids duplicating the smoke call performed in step 2. Running step 3 without step 2 performs the 1 smoke call automatically.)*
