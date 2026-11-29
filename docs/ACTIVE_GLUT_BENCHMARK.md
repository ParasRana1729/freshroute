# Path A: Next-day active glut benchmark (`Train-Fixed Q70/Q30`)

This benchmark reformulates FreshRoute's operational dispatch forecast from rare
`0 -> 1` surprise onset against tomorrow's floating national percentile cutoff
(Track 1A) to **next-day active glut** across all active markets against
Train-fitted per-commodity severity cutoffs:

```text
active_glut(e, t+1) = 1[ log_arrival(e, t+1) >= Q70_train(c)
                         AND log_price(e, t+1) <= Q30_train(c) ]
```

## Why this reformulation

Across the Track 1A archive and cohort benchmarks (`docs/ONSET_ARCHIVE_BENCHMARK.md`,
`docs/ONSET_COHORT_BENCHMARK.md`, `docs/ONSET_ADVANCE_SIGNALS.md`), ~20 leak-free
model and feature families plateaued at **47.49% May holdout F1** (47.56%–48.21%
April validation F1). Retrospective diagnostics proved an upper bound below 80%
on the unchanged Track 1A target from day-`t` APMC data alone:

- **75.81% diagnostic F1 ceiling:** Substituting exact next-day focal price and
  arrival levels with forecast daily cutoffs still fell short of 80%.
- **~32% peer-cutoff noise (`data/processed/onset_mechanism_april.json`):** Of
  10,378 April onsets, 1,823 (17.6%) occurred purely because *other* mandis
  shifted tomorrow's cross-sectional percentiles, and 1,483 (14.3%) required both
  local and peer shifts.

Path A keeps the exact `70 / 30` supply-and-price severity from
`configs/experiment_config.yaml`, the 5-key `(state, market, commodity, variety,
grade)` grain, all active consecutive pairs (`n_comm_day >= 10`), and the strict
chronological `10d / 7d / 4d` split (`Train = 136,105`, `Val = 76,184`,
`Test = 36,841`, `4,442` Test positives, `12.06%` base rate), while fitting the
per-commodity `Q70` arrival and `Q30` price cutoffs strictly on Train
(`date <= 2025-11-05`, `246` commodities plus global fallback).

## Model & features

`scripts/train_active_glut.py` constructs **191 strictly `<= t` causal features**
(zero static Train-window entity target encodings):

- Core Plan v3.1 causal base features, cumulative peer history, and day-`t`
  cross-sectional cutoff margins.
- Train-fixed cutoff margins (`fx_arr_margin`, `fx_prc_margin`, min/sum margins,
  gate indicators, lags `1..3`, 5-report rolling mean/std, Z-scores, and
  mean-reversion / `t-6` weekday margin proxies).
- Consecutive glut / normal streaks (`fx_pos_streak`, `fx_neg_streak`), days
  since last observed glut/normal state, exact `t-6` and `t-7` lookups.
- Causal empirical-Bayes cumulative `stay (1->1)`, `enter (0->1)`, and exact
  value-repeat stickiness rates across entity, market-commodity, state-commodity,
  and commodity grains, plus leave-one-out same-day state-commodity spillover.

The production ensemble combines four Train-fitted heads using simplex weights
selected strictly on Validation PR-AUC (`50%` Global XGBoost, `40%` Decomposed
`P(high_arr) × P(low_price)`, `10%` Regime-Split `0->1` / `1->1` XGBoost, `0%`
HistGradientBoosting) with Val-tuned dual-regime decision thresholds
(`0.5385` when `fx_state(t) == 0`, `0.2964` when `fx_state(t) == 1`).

## Results (`10d_7d_4d` chronological holdout)

All numbers are recorded in
[data/processed/active_glut_metrics.json](../data/processed/active_glut_metrics.json)
(`Test n = 36,841`, `4,442` positives, base rate `12.06%`):

| Model (Val-tuned dual thresholds) | Val `P / R / F1` | Test `Precision` | Test `Recall` | Test `F1` | Test `PR-AUC` | Test `ROC-AUC` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Naive Persistence` (`y_hat(t+1) = fx_state(t)`) | 82.69 / 83.23 / 82.96% | 83.26% | 83.18% | 83.22% | 0.7128 | 0.9044 |
| `LogisticRegression` | 83.01 / 84.26 / 83.63% | 83.16% | 84.38% | 83.76% | 0.8994 | 0.9819 |
| `HGB_Ensemble` | 83.73 / 83.70 / 83.71% | 84.76% | 82.89% | 83.82% | 0.9081 | 0.9838 |
| `XGB_Global` | 83.88 / 83.85 / 83.86% | 85.31% | 83.16% | 84.22% | 0.9136 | 0.9846 |
| `XGB_RegimeSplit` (`0 -> 1` / `1 -> 1`) | 83.77 / 83.74 / 83.76% | 84.79% | 83.70% | 84.24% | 0.9117 | 0.9844 |
| `Decomposed_GateProduct` (`P(arr) × P(price)`) | 84.00 / 83.97 / 83.98% | 84.95% | 83.72% | 84.33% | 0.9165 | 0.9853 |
| **`ActiveGlut_4Head_Ensemble`** | **84.00 / 83.97 / 83.98%** | **85.22%** | **83.48%** | **84.34%** | **0.9162** | **0.9852** |

- **Lift over Naive Persistence:** `+1.96` pts Precision, `+0.29` pts Recall,
  `+1.12` pts F1, and `+0.2034` PR-AUC.
- **Regime breakdown:** `normal_today_0_to_1` (`n = 32,403`, `747` onsets) flags
  new onsets at **62.31% Precision** (`0.3635` PR-AUC, `0.9518` ROC-AUC);
  `glut_today_1_to_1` (`n = 4,438`, `3,695` continuations) achieves **85.93%
  Precision, 98.16% Recall, 91.64% F1** (`0.9620` PR-AUC).

### Per-date Test breakdown (`2025-11-16` – `2025-11-19`)

| Target Date | Rows | Positives | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `2025-11-16` | 8,226 | 751 | 83.42% | 86.42% | 84.89% | 649 / 129 / 102 |
| `2025-11-17` | 8,713 | 903 | 84.74% | 82.39% | 83.55% | 744 / 134 / 159 |
| `2025-11-18` | 13,414 | 1,724 | 86.13% | 84.63% | 85.37% | 1,459 / 235 / 265 |
| `2025-11-19` | 6,488 | 1,064 | 85.51% | 80.45% | 82.91% | 856 / 145 / 208 |

## Anti-leakage verification & reproduction

`tests/test_active_glut.py` enforces chronological non-overlap, `7/7` Val
weekday coverage, forbidden-column exclusion, byte-identical `<= t` feature
invariance under future row deletion and `500×`/`1000×` perturbations,
multi-seed shuffled-target collapse (`ROC-AUC ∈ [0.45, 0.55]`), and the
`>= 80%` Precision, Recall, and F1 gate beating Naive Persistence.

```bash
python scripts/fetch_benchmark_data.py
python scripts/clean_dataset.py
python scripts/train_active_glut.py
python -m pytest -v tests/test_active_glut.py tests/test_pipeline_integrity.py
```
