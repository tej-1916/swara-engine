# Phase 00 — Reproducible Benchmark & Evaluation Protocol

> **Critical Policy:** All metrics below are evaluation definitions and `[UNVERIFIED TARGETS]`. **Real human speech** is the primary evaluation benchmark; **synthetic speech (`bulbul:v4-flash`)** results MUST be reported in a separate table and never averaged into human speech accuracy.

## 1. Benchmark Datasets & Leakage Prevention

| Track | Source | Role | Strict Leakage Controls |
| :--- | :--- | :--- | :--- |
| **Primary Track A (English Few-Shot & Open-Set)** | Google Speech Commands v2 (`Warden, 2018`, `arXiv:1804.03209`) | 1-shot, 3-shot, 5-shot classification + `<UNKNOWN>` open-set rejection | 15 candidate known words; 10 disjoint words reserved strictly as `<UNKNOWN>` negatives. Speakers disjoint across support/query. |
| **Primary Track B (Indian Languages)** | `MSWC` (`Mazumder et al., 2021`, Hindi/Tamil splits) + AI4Bharat `Kathbath`/`IndicSUPERB` (`Javed et al., 2023`) aligned word slices | Cross-accent & Indic phoneme generalization (Indo-Aryan + Dravidian) | Disjoint speaker & word splits between dev calibration and held-out test. |
| **Primary Track C (Compositional & Coined Words)** | **SWARA Real-Human Coined-Command Corpus** (>= 4 human speakers, >= 8 coined words + unseen 2–3 word continuous commands) | Unseen composition (`Veko Lumo`), cross-speaker generalization, zero-pause decoding | Only isolated single-word clips in enrollment ($K \in \{1, 3, 5\}$); **multi-word sequences 100% held out** for evaluation. |
| **Primary Track D (Vocabulary Interference)** | Progressive subset scaling from Tracks A/B/C ($|V| \in \{2, 5, 10, 20\}$ incl. phonetic minimal pairs) | Measure accuracy drop, margin shrinkage, and FAR shift as new words are enrolled | Fixed initial test words tracked before and after adding confusable neighbors. |
| **Noise Augmentation** | `MUSAN` (`Snyder et al., 2015`, `arXiv:1510.08484`) | Clean, `20 dB`, `10 dB`, `5 dB`, `0 dB` SNR sweeps | 50/50 noise file split: `musan_dev` for threshold tuning, `musan_test` strictly for reporting. |
| **Separate Synthetic Track S (Non-Primary)** | Sarvam `bulbul:v4-flash` synthetic Indian voices | Cross-modal test (enroll human $\rightarrow$ eval synthetic) | **Reported strictly separately from human speech benchmarks.** |

**Zero-Leakage Rule:** Any dev-fitted hyperparameters ($\tau_{\text{accept}}, \tau_{\text{margin}}, \lambda_{\text{trans}}$, layer choice, optional PCA/centering) are frozen on dev splits BEFORE touching any held-out test split. Automated `pytest` manifest checks enforce zero speaker/utterance/noise overlap.

## 2. Four Mandatory Baselines

1. **B1 — MFCC + CMVN + Subsequence/Connected DTW:** Classical DSP baseline built first in Phase 01.
2. **B2 — Frozen SSL Pooled Cosine Nearest-Prototype:** Same `mHuBERT-147` encoder with utterance mean-pooling + simple pause VAD splitting (`>= 150 ms`), no connected DTW. Isolates continuous decoding gain.
3. **B3 — Local Lightweight ASR (`faster-whisper` `tiny`, `MIT`) + Fuzzy Phonetic Mapper:** Local end-to-end STT baseline testing whether small ASR handles coined/Indic commands.
4. **B4 — Sarvam Cloud ASR (`saaras:v4`, `transcribe`/`translit`, w/ & w/o `keyterms`) + Mapper:** Evaluates cloud Indic SOTA when API access is verified live (logged as blocked/skipped if credentials/access unavailable).

## 3. Metrics & Statistical Uncertainty

- **Episodic Sampling:** $N \ge 200$ stratified episodes per $(K\text{-shot}, N\text{-way})$ condition with deterministic seeds (`seed=42..241`).
- **Classification & Interference:** Top-1 Accuracy, Macro-$F_1$, confusion matrices, and per-word accuracy delta $\Delta_{\text{interference}}(|V|)$.
- **Open-Set Rejection:** `AUROC`, `AUPR`, **FAR @ 5% FRR**, **FAR @ 10% FRR**, and **OSCR**.
- **Compositional Execution:** End-to-End Execution Accuracy (exact primitive sequence match), Oracle-Token AST Accuracy, and Segment Insertion/Deletion/Substitution error rate.
- **Speaker Generalization:** Same-speaker vs. disjoint cross-speaker accuracy ($\text{Enroll}=S_A, \text{Test}=S_B \neq S_A$).
- **System Efficiency (Intel Core Ultra 5 125H CPU):** Cold-start time (s), P50/P95/P99 latency (ms) on `1 s` and `2 s` clips, Real-Time Factor (`RTF`), and Peak RSS (`MB` via `psutil`).
- **Uncertainty:** Report **mean $\pm$ 95% bootstrap confidence intervals** (`1,000` resamples) and **paired McNemar's test** ($p < 0.05$) on matched evaluation trials.

## 4. Engineering Targets (`[UNVERIFIED TARGETS — TO BE MEASURED]`)

| Dimension | MVP Go/No-Go Target | Stretch Target |
| :--- | :--- | :--- |
| 3-shot isolated real-human accuracy (10-way) | `>= 75%` *(to be measured)* | `>= 88%` |
| Unseen 2-word composition accuracy (3-shot human) | `>= 70%` *(to be measured)* | `>= 85%` |
| Open-set unknown rejection (`AUROC` / `FAR@10%FRR`) | `>= 0.85` / `<= 12%` *(to be measured)* | `>= 0.92` / `<= 6%` |
| End-to-end CPU latency (2 s utterance, P95) | `<= 500 ms` (`RTF <= 0.25`) *(to be measured)* | `<= 250 ms` |
| Peak process RSS memory | `<= 750 MB` *(to be measured)* | `<= 450 MB` |
