# SWARA — Phase 01A Synthetic Sarvam TTS Benchmark Report

> **Speech Type:** `synthetic_sarvam_bulbul_v4_flash` — **NOT real human speech.**  
> **Extractor:** `mfcc-36-cmn` | **Evaluated:** `2026-12-25T21:13:11.717504+00:00`  
> **Enroll Speakers:** `['kavya_hi_conversational', 'shubh_enhi_ads']` | **Eval Speakers:** `['ishita_hi_devotional', 'simran_en_customer']` (disjoint verified)

| Condition | N | Overall | Known Word | Compositional | Unknown Reject | Mean Margin | P50 / P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1shot_base` | 27 | 48.1% | 83.3% | 13.3% | 100.0% | 0.462 | 13.6 / 21.0 |
| `3shot_base` | 27 | 70.4% | 100.0% | 46.7% | 100.0% | 0.459 | 32.2 / 44.7 |
| `3shot_with_confusable` | 30 | 60.0% | 100.0% | 40.0% | 100.0% | 0.348 | 37.6 / 52.3 |

## Vocabulary Interference Delta (3-shot base -> +confusable neighbor)
- Known-word token accuracy delta: `+0.0%`
- Mean margin delta: `-0.111`
- Compositional execution delta: `-6.7%`

## Compute & API Usage
- Peak RSS: `117.1 MB`
- Sarvam Usage: `{"api_calls": 58, "failed_calls": 0, "cache_hits": 0, "chars_billed_est": 321, "chars_cached": 0, "estimated_cost_inr": 0.6420000000000003, "retries": 0, "total_api_latency_ms": 16447.894553003607}`
