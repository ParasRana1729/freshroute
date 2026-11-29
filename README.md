# FreshRoute

FreshRoute forecasts next-day produce gluts and arrival surges across Indian agricultural markets (*mandis*) and routes surplus tonnage to nearby food-bank hubs before it spoils.

Built on real daily APMC arrivals and wholesale price records from India's Directorate of Marketing & Inspection (383,692 deduplicated rows across 28 states, 2,705 markets, and 304 commodities), the pipeline enforces strict chronological splitting and automated anti-leakage checks from raw ingestion through dispatch optimization.

---

## What It Does

1. **Cleans and standardizes APMC market feeds (`scripts/clean_dataset.py`):** Filters to quintal-priced records, converts wholesale prices to ₹/kg, resolves same-day `(state, market, commodity, variety, grade, date)` duplicates via volume-weighted averaging, and avoids any global cross-split statistics.
2. **Builds strictly causal `<= t` features (`scripts/build_features.py`, `scripts/train_active_glut.py`):** Fits outlier clipping and commodity severity cutoffs strictly on the training window, then engineers backward lags, rolling margins, glut streaks, same-weekday (`t - 6`) history, cumulative transition rates, and same-day state-commodity spillover.
3. **Forecasts next-day gluts and arrival surges:**
   - **Active Glut Classifier (`scripts/train_active_glut.py`):** A 4-head ensemble (Global XGBoost, Decomposed `P(high arrival) × P(low price)`, and Regime-Split XGBoost) predicting which markets will hit glut severity (`arrival >= Q70_train` and `price <= Q30_train`) tomorrow.
   - **Arrival Surge Regressor (`scripts/train_model.py`):** An L1 `XGBRegressor` forecasting next-day log-arrival changes (`delta_log_arr`) to rank incoming supply spikes.
   - **Surprise Onset Baseline (`scripts/train_model.py`, `scripts/train_onset_f1.py`):** Evaluates `0 -> 1` onset transitions on currently normal markets against daily cross-sectional cutoffs.
4. **Optimizes food-bank dispatch (`scripts/optimize_dispatch.py`):** Solves a distance- and capacity-constrained linear program (HiGHS) combining predicted surplus, perishability weights, and regional demand weights to generate concrete mandi-to-hub routes.

---

## Results

All evaluations use a strict chronological `10d / 7d / 4d` split (`Train: Oct 27 – Nov 5`, `Val: Nov 7 – Nov 13`, `Test: Nov 15 – Nov 18`, predicting exact `t + 1` targets with boundary-purged splits so `train.target_date.max() < val.date.min()` and `val.target_date.max() < test.date.min()`).

### Next-Day Active Glut (`Test n = 36,841`, `4,442` positives)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive Persistence | 83.26% | 83.18% | 83.22% | 0.7128 | 0.9044 |
| Logistic Regression | 83.16% | 84.38% | 83.76% | 0.8994 | 0.9819 |
| HistGradientBoosting | 84.76% | 82.89% | 83.82% | 0.9081 | 0.9838 |
| XGBoost (Global) | 85.31% | 83.16% | 84.22% | 0.9136 | 0.9846 |
| XGBoost (Regime-Split) | 84.79% | 83.70% | 84.24% | 0.9117 | 0.9844 |
| Decomposed Gate Product | 84.95% | 83.72% | 84.33% | 0.9165 | 0.9853 |
| **4-Head Ensemble** | **85.22%** | **83.48%** | **84.34%** | **0.9162** | **0.9852** |

- Beats Naive Persistence across every metric (`+1.96` pts Precision, `+0.29` pts Recall, `+1.12` pts F1, `+0.2034` PR-AUC).
- Exceeds **80% Precision, Recall, and F1 on every individual held-out day** (`2025-11-16` through `2025-11-19`: `83.42%–86.13%` Precision, `80.45%–86.42%` Recall, `82.91%–85.37%` F1).

### Arrival Surge Forecasting & Dispatch (`Test n = 36,841`)

| Model | RMSE | MAE | Residual R² | Surge NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Naive Persistence (`Δ = 0`) | 0.4113 | 0.1607 | -0.0001 | — |
| Mean-Reversion (`-diff_prior_arr`) | 0.4666 | 0.1811 | -0.2868 | 0.5442 |
| **XGBRegressor (`reg:absoluteerror`)** | **0.3556** | **0.1441** | **0.2527** | **0.5876** |

- Beats Naive Persistence on both RMSE and MAE across **16 / 16 audited states** (`data/processed/model_audit_report.json`).
- **LP Hub Routing (`data/processed/optimized_dispatch_plan.csv`):** Allocates **533.32 tonnes** across **44 routes** at a **127.01 km** weighted average haul (`+5.534` utility lift over greedy nearest-hub routing).

> **Note on labels & data:** Raw market records come from the [India Data Portal Agmarknet archive](https://indiadataportal.com/p/agriculture-marketing) (Open Data Commons Attribution License). Glut labels are transparent supply-and-price proxy rules (`arrival >= 70th percentile` and `price <= 30th percentile`), not directly measured physical food waste.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Download and clean the APMC benchmark dataset
python scripts/fetch_benchmark_data.py
python scripts/clean_dataset.py

# 2. Train models and run dispatch optimization
python scripts/train_active_glut.py
python scripts/train_model.py
python scripts/audit_model.py
python scripts/monitor_drift.py
python scripts/optimize_dispatch.py
```

### Run Verification Tests

Automated tests enforce chronological split non-overlap, forbidden-column guards, byte-identical `<= t` feature invariance under future-row drops and perturbations, shuffled-target collapse, and metric gates:

```bash
python -m pytest -v tests/test_pipeline_integrity.py tests/test_active_glut.py tests/test_phase2_pipelines.py tests/test_audit_and_dispatch.py
```

Optional weather and multi-year APMC fetchers are also included (`scripts/fetch_weather.py` via Open-Meteo and `scripts/fetch_apmc_history.py` via CEDA/Agmarknet, followed by `scripts/train_phase2_walkforward.py`).

---

## Repository Structure

```text
freshroute/
├── configs/
│   └── experiment_config.yaml      # Split dates, thresholds, and model settings
├── data/
│   └── processed/                  # Saved metrics JSONs, audit/drift reports, and dispatch CSVs
├── notebooks/
│   └── FreshRoute_Colab.ipynb      # End-to-end Colab notebook
├── scripts/
│   ├── fetch_benchmark_data.py     # Downloads raw India Data Portal APMC benchmark CSV
│   ├── clean_dataset.py            # Deterministic cleaning and 5-key deduplication
│   ├── build_features.py           # Leak-free <= t feature engineering and splitting
│   ├── train_active_glut.py        # Next-day active glut 4-head ensemble (>=80% P/R/F1)
│   ├── train_model.py              # Arrival-surge regressor and Track 1A onset baseline
│   ├── audit_model.py              # Isotonic calibration and per-state parity audit
│   ├── monitor_drift.py            # PSI / KS feature drift monitoring
│   └── optimize_dispatch.py        # HiGHS LP mandi-to-foodbank routing optimizer
└── tests/                          # Anti-leakage, invariance, collapse, and dispatch test suites
```
