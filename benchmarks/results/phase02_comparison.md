# SWARA — Phase 02 Comparative Speech Benchmark (Synthetic Sarvam TTS)

> **Speech Type:** `synthetic_sarvam_bulbul_v4_flash` — **NOT real human speech.**  
> **Model:** `models/mhubert147/mhubert147_layers.onnx` (`306.12 MB`, cold start `437.3 ms`)  
> **Selected Layer (dev-only):** `layer_9` | **Single-Session Peak RSS:** `692.0 MB` (benchmark proc RSS: `459.9 MB`)

## Dev-Only Layer Ablation (Enroll + Dev Splits — Zero Eval Leakage)

| Layer | Mean Same-Word DTW | Mean Diff-Word DTW | Mean Unknown DTW | Separation Gap |
| :--- | ---: | ---: | ---: | ---: |
| `layer_6` | 0.5903 | 0.3677 | 0.3355 | **0.2226** |
| `layer_7` | 0.6027 | 0.3643 | 0.3252 | **0.2384** |
| `layer_8` | 0.6139 | 0.3673 | 0.3361 | **0.2465** |
| `layer_9` | 0.6325 | 0.3859 | 0.3338 | **0.2466** |
| `layer_10` | 0.6494 | 0.4061 | 0.3591 | **0.2433** |

## System Comparison (Held-Out `eval` Split Only)

| System | Cond | Overall | Known | Comp | Unk Rej | Margin | P50 / P95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mfcc_dtw` | `1shot_base` | 48.1% | 83.3% | 13.3% | 100.0% | 0.462 | 12.0 / 20.1 |
| `mfcc_dtw` | `3shot_base` | 70.4% | 100.0% | 46.7% | 100.0% | 0.459 | 31.7 / 50.6 |
| `mfcc_dtw` | `3shot_with_confusable` | 60.0% | 100.0% | 40.0% | 100.0% | 0.348 | 36.3 / 48.1 |
| `ssl_dtw_raw` | `1shot_base` | 88.9% | 100.0% | 80.0% | 100.0% | 0.203 | 88.6 / 112.8 |
| `ssl_dtw_raw` | `3shot_base` | 96.3% | 100.0% | 93.3% | 100.0% | 0.197 | 87.6 / 152.3 |
| `ssl_dtw_raw` | `3shot_with_confusable` | 73.3% | 100.0% | 66.7% | 100.0% | 0.147 | 90.7 / 122.2 |
| `ssl_dtw_raw_devcal` | `1shot_base` | 59.3% | 100.0% | 26.7% | 100.0% | 0.203 | 81.0 / 142.5 |
| `ssl_dtw_raw_devcal` | `3shot_base` | 77.8% | 100.0% | 60.0% | 100.0% | 0.199 | 91.8 / 125.3 |
| `ssl_dtw_raw_devcal` | `3shot_with_confusable` | 60.0% | 100.0% | 40.0% | 100.0% | 0.149 | 90.8 / 125.7 |
| `ssl_pooled_proto` | `1shot_base` | 22.2% | 0.0% | 0.0% | 100.0% | 0.595 | 73.8 / 100.9 |
| `ssl_pooled_proto` | `3shot_base` | 22.2% | 0.0% | 0.0% | 100.0% | 0.852 | 71.0 / 93.9 |
| `ssl_pooled_proto` | `3shot_with_confusable` | 20.0% | 0.0% | 0.0% | 100.0% | 0.468 | 69.0 / 107.6 |
| `ssl_pooled_proto_devcal` | `1shot_base` | 22.2% | 0.0% | 0.0% | 100.0% | 0.595 | 69.3 / 94.0 |
| `ssl_pooled_proto_devcal` | `3shot_base` | 29.6% | 33.3% | 0.0% | 100.0% | 0.852 | 75.1 / 110.3 |
| `ssl_pooled_proto_devcal` | `3shot_with_confusable` | 30.0% | 33.3% | 0.0% | 100.0% | 0.468 | 72.6 / 99.8 |
| `ssl_dtw_centered` | `1shot_base` | 37.0% | 50.0% | 6.7% | 100.0% | 0.325 | 89.1 / 142.0 |
| `ssl_dtw_centered` | `3shot_base` | 66.7% | 100.0% | 40.0% | 100.0% | 0.322 | 98.6 / 145.9 |
| `ssl_dtw_centered` | `3shot_with_confusable` | 63.3% | 100.0% | 33.3% | 100.0% | 0.240 | 83.3 / 125.6 |
| `ssl_dtw_centered_devcal` | `1shot_base` | 55.6% | 83.3% | 26.7% | 100.0% | 0.329 | 81.3 / 111.7 |
| `ssl_dtw_centered_devcal` | `3shot_base` | 88.9% | 100.0% | 80.0% | 100.0% | 0.322 | 84.1 / 126.1 |
| `ssl_dtw_centered_devcal` | `3shot_with_confusable` | 73.3% | 100.0% | 53.3% | 100.0% | 0.241 | 84.6 / 119.0 |
| `ssl_dtw_pca128_devcal` | `1shot_base` | 59.3% | 83.3% | 33.3% | 100.0% | 0.346 | 99.4 / 133.6 |
| `ssl_dtw_pca128_devcal` | `3shot_base` | 88.9% | 100.0% | 80.0% | 100.0% | 0.337 | 106.2 / 147.8 |
| `ssl_dtw_pca128_devcal` | `3shot_with_confusable` | 73.3% | 100.0% | 53.3% | 100.0% | 0.249 | 112.1 / 180.1 |

## Vocabulary Interference (3-shot base -> +confusable)

- `mfcc_dtw`: known `+0.0%`, comp `-6.7%`, margin `-0.111`
- `ssl_dtw_raw`: known `+0.0%`, comp `-26.7%`, margin `-0.050`
- `ssl_dtw_raw_devcal`: known `+0.0%`, comp `-20.0%`, margin `-0.050`
- `ssl_pooled_proto`: known `+0.0%`, comp `+0.0%`, margin `-0.383`
- `ssl_pooled_proto_devcal`: known `+0.0%`, comp `+0.0%`, margin `-0.383`
- `ssl_dtw_centered`: known `+0.0%`, comp `-6.7%`, margin `-0.081`
- `ssl_dtw_centered_devcal`: known `+0.0%`, comp `-26.7%`, margin `-0.081`
- `ssl_dtw_pca128_devcal`: known `+0.0%`, comp `-26.7%`, margin `-0.088`
