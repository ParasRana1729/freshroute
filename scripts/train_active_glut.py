"""FreshRoute Path A: Leak-Free Next-Day Active Glut Classifier (Train-Fixed Q70/Q30).

Reformulates the operational dispatch forecast from rare 0->1 surprise onset against
tomorrow's floating national percentile cutoff to **next-day active glut** against
Train-fitted per-commodity severity cutoffs:

    active_glut(e, t) = 1[ log_arrival(e, t) >= Q70_train(c)
                           AND log_price(e, t) <= Q30_train(c) ]

Why this formulation:
  - Preserves the exact 70th-percentile supply / 30th-percentile price severity from
    configs/experiment_config.yaml and scores 100% of active consecutive pairs.
  - Eliminates tomorrow's floating peer-cohort cutoff noise (~32% of Track 1A onsets
    were driven by other mandis' reporting shifts, capping even a clairvoyant focal
    oracle at 75.81% F1).
  - Answers the real food-bank routing question: "Which mandis will be in glut
    tomorrow?" using strictly <= t causal features and strict chronological splits.

Run:
  python scripts/train_active_glut.py
  python scripts/train_active_glut.py --split-mode 11d_6d_4d
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_features as bf  # noqa: E402
from scripts import train_onset_f1 as tof  # noqa: E402

TARGET_METRIC_FLOOR = 0.80

FORBIDDEN_ACTIVE_GLUT_COLS: frozenset[str] = bf.FORBIDDEN_LEAKAGE_COLS | frozenset(
    {
        "y_active_glut",
        "y_arr_gate_next",
        "y_prc_gate_next",
        "fx_state_next",
        "fx_arr_margin_next",
        "fx_prc_margin_next",
        "arrival_tonnes_next",
        "price_per_kg_next",
        "log_price_next",
    }
)


def fit_train_commodity_cutoffs(
    df_train: pd.DataFrame,
    arr_pct_min: float = 0.70,
    price_pct_max: float = 0.30,
) -> dict[str, Any]:
    """Fit per-commodity and global fallback log_arrival / log_price cutoffs strictly on Train."""
    comm_str = df_train["commodity_name"].astype(str)
    arr_by_comm = (
        df_train.groupby(comm_str, observed=True, sort=False)["log_arrival"]
        .quantile(arr_pct_min)
        .astype(float)
        .to_dict()
    )
    prc_by_comm = (
        df_train.groupby(comm_str, observed=True, sort=False)["log_price"]
        .quantile(price_pct_max)
        .astype(float)
        .to_dict()
    )
    return {
        "arr_pct_min": float(arr_pct_min),
        "price_pct_max": float(price_pct_max),
        "global_log_arrival_cut": float(df_train["log_arrival"].quantile(arr_pct_min)),
        "global_log_price_cut": float(df_train["log_price"].quantile(price_pct_max)),
        "commodity_log_arrival_cut": {str(k): float(v) for k, v in arr_by_comm.items()},
        "commodity_log_price_cut": {str(k): float(v) for k, v in prc_by_comm.items()},
    }


def _compute_streaks(flag: np.ndarray, group_starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute consecutive 1-streak and consecutive 0-streak lengths within sorted entity groups."""
    n = len(flag)
    pos_streak = np.zeros(n, dtype=np.float32)
    neg_streak = np.zeros(n, dtype=np.float32)
    cur_pos = 0
    cur_neg = 0
    for i in range(n):
        if group_starts[i]:
            cur_pos = 0
            cur_neg = 0
        if flag[i] == 1:
            cur_pos += 1
            cur_neg = 0
        else:
            cur_neg += 1
            cur_pos = 0
        pos_streak[i] = cur_pos
        neg_streak[i] = cur_neg
    return pos_streak, neg_streak


def add_active_glut_causal_features(
    feat: pd.DataFrame,
    cutoffs: dict[str, Any],
    entity_keys: list[str],
    train_end_date: str | pd.Timestamp,
    smoothing_m: float = 10.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Attach strictly <= t features aligned to the Train-fixed active-glut definition.

    Zero future rows are ever read: all quantiles/priors come from date <= train_end_date,
    and all rolling, cumulative, streak, and spillover features use strictly <= t data.
    """
    f = feat.sort_values([*entity_keys, "date"], kind="stable").reset_index(drop=True)
    comm_str = f["commodity_name"].astype(str)
    arr_cut = (
        comm_str.map(cutoffs["commodity_log_arrival_cut"])
        .fillna(cutoffs["global_log_arrival_cut"])
        .to_numpy(dtype=np.float32)
    )
    prc_cut = (
        comm_str.map(cutoffs["commodity_log_price_cut"])
        .fillna(cutoffs["global_log_price_cut"])
        .to_numpy(dtype=np.float32)
    )

    arr_m = (f["log_arrival"].to_numpy(dtype=np.float32) - arr_cut).astype(np.float32)
    prc_m = (prc_cut - f["log_price"].to_numpy(dtype=np.float32)).astype(np.float32)
    arr_gate = (arr_m >= 0.0).astype(np.float32)
    prc_gate = (prc_m >= 0.0).astype(np.float32)
    fx_state = ((arr_m >= 0.0) & (prc_m >= 0.0)).astype(np.float32)

    f["fx_arr_margin"] = arr_m
    f["fx_prc_margin"] = prc_m
    f["fx_arr_gate"] = arr_gate
    f["fx_prc_gate"] = prc_gate
    f["fx_state"] = fx_state

    # Single scalar Train global base rate used only as neutral smoothing constant (zero entity leakage)
    train_end_ts = pd.Timestamp(train_end_date)
    global_fx_rate = float(f.loc[f["date"] <= train_end_ts, "fx_state"].mean())
    if not np.isfinite(global_fx_rate):
        global_fx_rate = 0.12

    g = f.groupby(entity_keys, observed=True, sort=False)
    levels = list(range(len(entity_keys)))
    extra: dict[str, Any] = {
        "fx_min_margin": np.minimum(arr_m, prc_m).astype(np.float32),
        "fx_sum_margin": (arr_m + prc_m).astype(np.float32),
        "fx_gate_sum": (arr_gate + prc_gate).astype(np.float32),
    }

    # Entity lags, rolling mean/std, deviation from rolling mean, and margin Z-scores
    for col in ("fx_state", "fx_arr_margin", "fx_prc_margin", "fx_arr_gate", "fx_prc_gate"):
        for lag in (1, 2, 3):
            extra[f"{col}_lag{lag}"] = g[col].shift(lag)
        roll5 = g[col].rolling(5, min_periods=1).mean().droplevel(levels)
        extra[f"{col}_roll5_mean"] = roll5
        if col in ("fx_arr_margin", "fx_prc_margin"):
            std5 = g[col].rolling(5, min_periods=2).std().droplevel(levels)
            extra[f"{col}_roll5_std"] = std5
            extra[f"{col}_dev_roll5"] = f[col] - roll5
            extra[f"{col}_z_cut"] = f[col] / (std5.fillna(0.15) + 0.05)

    extra["fx_diff1_arr_m"] = f["fx_arr_margin"] - extra["fx_arr_margin_lag1"]
    extra["fx_diff1_prc_m"] = f["fx_prc_margin"] - extra["fx_prc_margin_lag1"]

    # Mean-reversion and weekday proxy margins strictly <= t
    extra["fx_arr_m_rev5"] = (0.5 * (f["log_arrival"] + f["last_5_mean_log_arrival"]) - arr_cut)
    extra["fx_prc_m_rev5"] = (prc_cut - 0.5 * (f["log_price"] + f["last_5_mean_log_price"]))
    d6_arr = f["day_minus_6_log_arrival"].fillna(f["last_5_mean_log_arrival"])
    d6_prc = f["day_minus_6_log_price"].fillna(f["last_5_mean_log_price"])
    extra["fx_arr_m_d6"] = (0.5 * (f["log_arrival"] + d6_arr) - arr_cut)
    extra["fx_prc_m_d6"] = (prc_cut - 0.5 * (f["log_price"] + d6_prc))

    # Consecutive glut / non-glut streaks (strictly <= t)
    group_starts = np.ones(len(f), dtype=bool)
    if len(f) > 1:
        same = np.ones(len(f) - 1, dtype=bool)
        for k in entity_keys:
            vals = f[k].to_numpy()
            same &= vals[1:] == vals[:-1]
        group_starts[1:] = ~same
    pos_streak, neg_streak = _compute_streaks(fx_state.astype(np.int8), group_starts)
    extra["fx_pos_streak"] = pos_streak
    extra["fx_neg_streak"] = neg_streak

    # Days since last observed glut and last observed non-glut (strictly <= t)
    date = f["date"]
    key_series = [f[k] for k in entity_keys]
    last_pos = date.where(f["fx_state"].eq(1.0)).groupby(key_series, observed=True, sort=False).ffill()
    last_neg = date.where(f["fx_state"].eq(0.0)).groupby(key_series, observed=True, sort=False).ffill()
    extra["fx_days_since_glut"] = (date - last_pos).dt.days
    extra["fx_days_since_normal"] = (date - last_neg).dt.days

    # Same-weekday (t-6) and t-7 exact lookups (strictly <= t)
    obs = f.set_index([*entity_keys, "date"])[["fx_state", "fx_arr_margin", "fx_prc_margin"]]
    for days in (6, 7):
        earlier = pd.MultiIndex.from_frame(f[entity_keys].assign(date=date - pd.Timedelta(days=days)))
        vals = obs.reindex(earlier).set_axis(f.index)
        for col in ("fx_state", "fx_arr_margin", "fx_prc_margin"):
            extra[f"fx_d{days}_{col}"] = vals[col]

    # Causal cumulative transition rates (stay 1->1, enter 0->1) & exact-repeat stickiness
    prev_date = g["date"].shift(1)
    is_consec = (date - prev_date).eq(pd.Timedelta(days=1))
    prev_fx = g["fx_state"].shift(1)
    stay_obs = f["fx_state"].where(is_consec & prev_fx.eq(1.0))
    enter_obs = f["fx_state"].where(is_consec & prev_fx.eq(0.0))
    exact_arr_rep = (f["log_arrival"] - g["log_arrival"].shift(1)).abs().le(1e-6).astype(np.float32).where(is_consec)
    exact_prc_rep = (f["log_price"] - g["log_price"].shift(1)).abs().le(1e-6).astype(np.float32).where(is_consec)
    exact_both_rep = (
        ((f["log_arrival"] - g["log_arrival"].shift(1)).abs().le(1e-6))
        & ((f["log_price"] - g["log_price"].shift(1)).abs().le(1e-6))
    ).astype(np.float32).where(is_consec)

    trans_df = f[[*entity_keys, "date"]].assign(
        fx_state=f["fx_state"],
        stay_obs=stay_obs,
        enter_obs=enter_obs,
        exact_arr_rep=exact_arr_rep,
        exact_prc_rep=exact_prc_rep,
        exact_both_rep=exact_both_rep,
    )
    stat_cols = ["fx_state", "stay_obs", "enter_obs", "exact_arr_rep", "exact_prc_rep", "exact_both_rep"]
    for name, keys in (
        ("ent", entity_keys),
        ("mkt_comm", ["state_name", "market_center_name", "commodity_name"]),
        ("state_comm", ["state_name", "commodity_name"]),
        ("comm", ["commodity_name"]),
    ):
        daily = trans_df.groupby([*keys, "date"], observed=True, sort=True)[stat_cols].agg(["sum", "count"])
        acc = daily.groupby(level=keys, observed=True, sort=False).cumsum()
        sums = acc.xs("sum", level=1, axis=1)
        cnts = acc.xs("count", level=1, axis=1)
        # Empirical Bayes smoothed rate toward sensible neutral prior to avoid 0/1 noise
        prior_m = 3.0 if name == "ent" else 10.0
        rates = pd.DataFrame(index=sums.index)
        for sc, p0 in (
            ("fx_state", global_fx_rate),
            ("stay_obs", 0.80),
            ("enter_obs", 0.03),
            ("exact_arr_rep", 0.25),
            ("exact_prc_rep", 0.40),
            ("exact_both_rep", 0.15),
        ):
            rates[f"fx_cum_{name}_{sc}"] = (sums[sc] + prior_m * p0) / (cnts[sc] + prior_m)
        joined = f[[*keys, "date"]].join(rates, on=[*keys, "date"])
        for c in rates.columns:
            extra[c] = joined[c]

    # Same-day leave-one-out spatial spillover for fx_state within (state, commodity, date)
    g_scd = f.groupby(["state_name", "commodity_name", "date"], observed=True, sort=False)
    tot_fx = g_scd["fx_state"].transform("sum").to_numpy(dtype=np.float32)
    tot_n = g_scd["fx_state"].transform("count").to_numpy(dtype=np.float32)
    oth_n = tot_n - 1.0
    oth_fx = tot_fx - fx_state
    nbr_fx = np.full(len(f), np.nan, dtype=np.float32)
    mask_nbr = oth_n > 0.0
    nbr_fx[mask_nbr] = oth_fx[mask_nbr] / oth_n[mask_nbr]
    extra["fx_neighbor_frac_t"] = nbr_fx

    extra_df = pd.DataFrame(extra, dtype=np.float32)
    out = pd.concat([f, extra_df], axis=1)
    added_cols = [
        "fx_arr_margin",
        "fx_prc_margin",
        "fx_arr_gate",
        "fx_prc_gate",
        "fx_state",
        *extra_df.columns,
    ]
    assert not (set(added_cols) & FORBIDDEN_ACTIVE_GLUT_COLS), "Leakage column in added_cols"
    return out, added_cols


def build_active_glut_dataset(
    cleaned: pd.DataFrame,
    config: dict[str, Any],
    split_mode: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    """Build strictly leak-free features, exact (t, t+1) pairs, and chronological splits."""
    mode = split_mode or config["split"]["mode"]
    preset = config["split"]["presets"][mode]
    train_end = preset["train_end"]
    entity_keys = list(config.get("entity_keys", bf.ENTITY_KEYS))

    feat = bf.build_features(cleaned, config, train_end)
    feat, peer_cols, hist_cols = tof.add_causal_history(feat, entity_keys)
    feat, cut_cols = tof.add_peer_cutoffs(feat, config["surplus_cs"])

    train_rows = feat.loc[feat["date"] <= pd.Timestamp(train_end)]
    cutoffs = fit_train_commodity_cutoffs(
        train_rows,
        arr_pct_min=float(config["surplus_cs"]["arrival_pct_min"]),
        price_pct_max=float(config["surplus_cs"]["price_pct_max"]),
    )
    feat, fx_cols = add_active_glut_causal_features(
        feat,
        cutoffs=cutoffs,
        entity_keys=entity_keys,
        train_end_date=train_end,
        smoothing_m=float(config["shrinkage"]["smoothing_m"]),
    )

    train, val, test, split_stats = bf.build_supervised_pairs(
        feat, config, split_mode=mode, return_stats=True
    )

    # Attach exact t+1 targets from feat via (entity_keys, target_date)
    nxt_lookup = feat.set_index([*entity_keys, "date"])[["fx_state", "fx_arr_gate", "fx_prc_gate"]]
    for df_s in (train, val, test):
        idx = pd.MultiIndex.from_frame(
            df_s[[*entity_keys, "target_date"]].rename(columns={"target_date": "date"})
        )
        vals = nxt_lookup.reindex(idx)
        df_s["y_active_glut"] = vals["fx_state"].to_numpy().astype(np.int8)
        df_s["y_arr_gate_next"] = vals["fx_arr_gate"].to_numpy().astype(np.int8)
        df_s["y_prc_gate_next"] = vals["fx_prc_gate"].to_numpy().astype(np.int8)

    base_cols = bf.get_feature_columns()
    causal_base = [c for c in base_cols if not c.startswith("prior_")]
    feature_cols = [*causal_base, *peer_cols, *hist_cols, *cut_cols, *fx_cols]
    bad = sorted(set(feature_cols) & FORBIDDEN_ACTIVE_GLUT_COLS)
    if bad:
        raise AssertionError(f"Forbidden leakage columns in active glut features: {bad}")

    return train, val, test, feature_cols, {"split_stats": split_stats, "cutoffs": cutoffs}


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    decisions: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive classification metrics."""
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, decisions, average="binary", zero_division=0
    )
    tp = int(((decisions == 1) & (y_true == 1)).sum())
    fp = int(((decisions == 1) & (y_true == 0)).sum())
    fn = int(((decisions == 0) & (y_true == 1)).sum())
    tn = int(((decisions == 0) & (y_true == 0)).sum())
    out: dict[str, Any] = {
        "rows": int(len(y_true)),
        "positives": int(y_true.sum()),
        "base_rate": float(np.mean(y_true)),
        "predicted_positives": int(decisions.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "min_pr_f1": float(min(prec, rec, f1)),
        "meets_80_all": bool(prec >= TARGET_METRIC_FLOOR and rec >= TARGET_METRIC_FLOOR and f1 >= TARGET_METRIC_FLOOR),
    }
    if np.unique(y_true).size == 2:
        out["pr_auc"] = float(average_precision_score(y_true, probs))
        out["roc_auc"] = float(roc_auc_score(y_true, probs))
        out["brier"] = float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0)))
    return out


def tune_dual_thresholds(
    y_val: np.ndarray,
    p_val: np.ndarray,
    state_val: np.ndarray,
) -> tuple[dict[int, float], dict[str, float]]:
    """Select (thr_0, thr_1) strictly on Val maximizing F1 with balanced P/R tie-break."""
    m0 = state_val == 0
    m1 = state_val == 1
    q0 = np.unique(np.quantile(p_val[m0], np.linspace(0.65, 0.995, 90)))
    q1 = np.unique(np.quantile(p_val[m1], np.linspace(0.02, 0.70, 90)))

    y0, p0 = y_val[m0], p_val[m0]
    y1, p1 = y_val[m1], p_val[m1]

    # Precompute counts for state 0 and state 1 across their grids
    tp0 = np.array([int(((p0 >= t) & (y0 == 1)).sum()) for t in q0])
    fp0 = np.array([int(((p0 >= t) & (y0 == 0)).sum()) for t in q0])
    fn0 = int(y0.sum()) - tp0

    tp1 = np.array([int(((p1 >= t) & (y1 == 1)).sum()) for t in q1])
    fp1 = np.array([int(((p1 >= t) & (y1 == 0)).sum()) for t in q1])
    fn1 = int(y1.sum()) - tp1

    tp = tp0[:, None] + tp1[None, :]
    fp = fp0[:, None] + fp1[None, :]
    fn = fn0[:, None] + fn1[None, :]

    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fn) > 0)
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp, dtype=np.float64), where=(prec + rec) > 0)

    # Prefer operating points where both P and R are strong; primary score is F1, tie-break min(P, R)
    # Also ensure balanced P/R by penalizing extreme imbalance > 4 pts only within 0.0005 of peak F1
    peak_f1 = float(f1.max())
    near_peak = f1 >= (peak_f1 - 0.0005)
    min_pr = np.minimum(prec, rec)
    score = np.where(near_peak, min_pr, -1.0)
    best_i, best_j = np.unravel_index(int(np.argmax(score)), score.shape)

    cuts = {0: float(q0[best_i]), 1: float(q1[best_j])}
    val_summary = {
        "val_precision": float(prec[best_i, best_j]),
        "val_recall": float(rec[best_i, best_j]),
        "val_f1": float(f1[best_i, best_j]),
    }
    return cuts, val_summary


def apply_dual_thresholds(probs: np.ndarray, state: np.ndarray, cuts: dict[int, float]) -> np.ndarray:
    """Apply regime-specific decision thresholds based strictly on day-t state."""
    return np.where(state == 0, probs >= cuts[0], probs >= cuts[1]).astype(np.int8)


def fit_and_evaluate(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Train baselines + 4-head regime ensemble on Train, select blend/thresholds on Val, score Test."""
    y_tr = train["y_active_glut"].to_numpy(dtype=np.int32)
    y_va = val["y_active_glut"].to_numpy(dtype=np.int32)
    y_te = test["y_active_glut"].to_numpy(dtype=np.int32)

    st_tr = train["fx_state"].to_numpy(dtype=np.int8)
    st_va = val["fx_state"].to_numpy(dtype=np.int8)
    st_te = test["fx_state"].to_numpy(dtype=np.int8)

    X_tr, X_va, X_te = train[feature_cols], val[feature_cols], test[feature_cols]
    valid_cols = [c for c in feature_cols if X_tr[c].nunique(dropna=True) >= 2]

    results: dict[str, Any] = {"models": {}}

    # --- Baseline 1: Naive Persistence (y_hat(t+1) = fx_state(t)) ---
    results["models"]["Naive Persistence"] = {
        "val": compute_binary_metrics(y_va, st_va.astype(np.float64), st_va),
        "test": compute_binary_metrics(y_te, st_te.astype(np.float64), st_te),
    }

    # --- Baseline 2: Logistic Regression (standard scaled + median imputed on Train) ---
    t0 = time.perf_counter()
    lr = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=300, random_state=seed)),
        ]
    )
    lr.fit(X_tr[valid_cols], y_tr)
    p_va_lr = lr.predict_proba(X_va[valid_cols])[:, 1]
    p_te_lr = lr.predict_proba(X_te[valid_cols])[:, 1]
    lr_cuts, _ = tune_dual_thresholds(y_va, p_va_lr, st_va)
    results["models"]["LogisticRegression"] = {
        "fit_seconds": round(time.perf_counter() - t0, 2),
        "cuts": {str(k): v for k, v in lr_cuts.items()},
        "val": compute_binary_metrics(y_va, p_va_lr, apply_dual_thresholds(p_va_lr, st_va, lr_cuts)),
        "test": compute_binary_metrics(y_te, p_te_lr, apply_dual_thresholds(p_te_lr, st_te, lr_cuts)),
    }

    # --- Head 1: Global XGBClassifier ---
    t0 = time.perf_counter()
    xgb_global = XGBClassifier(
        tree_method="hist",
        n_estimators=400,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=12,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=8.0,
        reg_alpha=1.0,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=-1,
    )
    xgb_global.fit(X_tr, y_tr)
    p_va_g = xgb_global.predict_proba(X_va)[:, 1]
    p_te_g = xgb_global.predict_proba(X_te)[:, 1]
    t_g = round(time.perf_counter() - t0, 2)

    # --- Head 2: Regime-Split XGBClassifiers (dedicated onset 0->1 and stay 1->1 heads) ---
    t0 = time.perf_counter()
    p_va_r = np.zeros(len(val), dtype=np.float64)
    p_te_r = np.zeros(len(test), dtype=np.float64)
    for st in (0, 1):
        m_tr = st_tr == st
        m_va = st_va == st
        m_te = st_te == st
        clf = XGBClassifier(
            tree_method="hist",
            n_estimators=350,
            learning_rate=0.04,
            max_depth=5 if st == 0 else 4,
            min_child_weight=15,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=10.0,
            reg_alpha=1.0,
            eval_metric="aucpr",
            random_state=seed + 10 + st,
            n_jobs=-1,
        )
        clf.fit(X_tr.loc[m_tr], y_tr[m_tr])
        p_va_r[m_va] = clf.predict_proba(X_va.loc[m_va])[:, 1]
        p_te_r[m_te] = clf.predict_proba(X_te.loc[m_te])[:, 1]
    t_r = round(time.perf_counter() - t0, 2)

    # --- Head 3: Leaf-wise HistGradientBoostingClassifier ---
    t0 = time.perf_counter()
    hgb_g = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=30,
        l2_regularization=5.0,
        random_state=seed,
    )
    hgb_g.fit(X_tr[valid_cols], y_tr)
    p_va_h = hgb_g.predict_proba(X_va[valid_cols])[:, 1]
    p_te_h = hgb_g.predict_proba(X_te[valid_cols])[:, 1]
    t_h = round(time.perf_counter() - t0, 2)

    # --- Head 4: Decomposed Arrival-Gate x Price-Gate Product ---
    t0 = time.perf_counter()
    clf_a = XGBClassifier(
        tree_method="hist",
        n_estimators=300,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=12,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=8.0,
        random_state=seed + 30,
        n_jobs=-1,
    )
    clf_p = XGBClassifier(
        tree_method="hist",
        n_estimators=300,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=12,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=8.0,
        random_state=seed + 31,
        n_jobs=-1,
    )
    clf_a.fit(X_tr, train["y_arr_gate_next"].to_numpy(dtype=np.int32))
    clf_p.fit(X_tr, train["y_prc_gate_next"].to_numpy(dtype=np.int32))
    p_va_d = clf_a.predict_proba(X_va)[:, 1] * clf_p.predict_proba(X_va)[:, 1]
    p_te_d = clf_a.predict_proba(X_te)[:, 1] * clf_p.predict_proba(X_te)[:, 1]
    t_d = round(time.perf_counter() - t0, 2)

    # Record standalone heads (with Val-tuned dual thresholds)
    for label, pv, pt, secs in (
        ("XGB_Global", p_va_g, p_te_g, t_g),
        ("XGB_RegimeSplit", p_va_r, p_te_r, t_r),
        ("HGB_Ensemble", p_va_h, p_te_h, t_h),
        ("Decomposed_GateProduct", p_va_d, p_te_d, t_d),
    ):
        cuts, _ = tune_dual_thresholds(y_va, pv, st_va)
        results["models"][label] = {
            "fit_seconds": secs,
            "cuts": {str(k): v for k, v in cuts.items()},
            "val": compute_binary_metrics(y_va, pv, apply_dual_thresholds(pv, st_va, cuts)),
            "test": compute_binary_metrics(y_te, pt, apply_dual_thresholds(pt, st_te, cuts)),
        }

    # --- Val-Only Simplex Weight Selection for 4-Head Ensemble ---
    best_w = (0.25, 0.35, 0.25, 0.15)
    best_val_prauc = -1.0
    grid = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    for wg in grid:
        for wr in grid:
            for wh in grid:
                wd = round(1.0 - wg - wr - wh, 4)
                if wd < -1e-9 or wd > 0.40:
                    continue
                wd = max(0.0, wd)
                p_blend = wg * p_va_g + wr * p_va_r + wh * p_va_h + wd * p_va_d
                ap = float(average_precision_score(y_va, p_blend))
                if ap > best_val_prauc:
                    best_val_prauc = ap
                    best_w = (wg, wr, wh, wd)

    wg, wr, wh, wd = best_w
    p_va_ens = wg * p_va_g + wr * p_va_r + wh * p_va_h + wd * p_va_d
    p_te_ens = wg * p_te_g + wr * p_te_r + wh * p_te_h + wd * p_te_d
    ens_cuts, ens_val_sel = tune_dual_thresholds(y_va, p_va_ens, st_va)

    te_dec = apply_dual_thresholds(p_te_ens, st_te, ens_cuts)
    va_dec = apply_dual_thresholds(p_va_ens, st_va, ens_cuts)
    ens_val_metrics = compute_binary_metrics(y_va, p_va_ens, va_dec)
    ens_test_metrics = compute_binary_metrics(y_te, p_te_ens, te_dec)

    # Per-date Test breakdown + regime breakdown (0->1 onset vs 1->1 stay)
    daily_test: dict[str, Any] = {}
    for dt, pos in test.groupby("target_date").indices.items():
        daily_test[str(dt.date())] = compute_binary_metrics(
            y_te[pos], p_te_ens[pos], te_dec[pos]
        )

    regime_test: dict[str, Any] = {}
    for st, label in ((0, "normal_today_0_to_1"), (1, "glut_today_1_to_1")):
        m = st_te == st
        regime_test[label] = compute_binary_metrics(y_te[m], p_te_ens[m], te_dec[m])

    # Top feature importances from Global XGB
    fi = sorted(
        zip(feature_cols, xgb_global.feature_importances_.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )[:15]

    results["models"]["ActiveGlut_4Head_Ensemble"] = {
        "weights": {"xgb_global": wg, "xgb_regime": wr, "hgb": wh, "decomposed": wd},
        "cuts": {str(k): v for k, v in ens_cuts.items()},
        "val_selection": ens_val_sel,
        "val": ens_val_metrics,
        "test": ens_test_metrics,
        "test_by_target_date": daily_test,
        "test_by_day_t_regime": regime_test,
        "top_features_xgb_global": {k: round(float(v), 6) for k, v in fi},
    }

    persist_test = results["models"]["Naive Persistence"]["test"]
    results["summary"] = {
        "target_floor": TARGET_METRIC_FLOOR,
        "test_precision": ens_test_metrics["precision"],
        "test_recall": ens_test_metrics["recall"],
        "test_f1": ens_test_metrics["f1"],
        "test_pr_auc": ens_test_metrics["pr_auc"],
        "test_roc_auc": ens_test_metrics["roc_auc"],
        "meets_80_precision": ens_test_metrics["precision"] >= TARGET_METRIC_FLOOR,
        "meets_80_recall": ens_test_metrics["recall"] >= TARGET_METRIC_FLOOR,
        "meets_80_f1": ens_test_metrics["f1"] >= TARGET_METRIC_FLOOR,
        "meets_80_all": ens_test_metrics["meets_80_all"],
        "beats_persistence_f1": ens_test_metrics["f1"] > persist_test["f1"],
        "beats_persistence_precision": ens_test_metrics["precision"] > persist_test["precision"],
        "beats_persistence_recall": ens_test_metrics["recall"] > persist_test["recall"],
        "f1_lift_vs_persistence": ens_test_metrics["f1"] - persist_test["f1"],
        "precision_lift_vs_persistence": ens_test_metrics["precision"] - persist_test["precision"],
        "recall_lift_vs_persistence": ens_test_metrics["recall"] - persist_test["recall"],
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=bf.DEFAULT_CONFIG_PATH)
    parser.add_argument("--split-mode", type=str, default=None)
    parser.add_argument("--cleaned-csv", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/processed/active_glut_metrics.json"
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    config = bf.load_config(args.config)
    mode = args.split_mode or config["split"]["mode"]
    cleaned_path = args.cleaned_csv or ROOT / config["paths"]["cleaned_csv"]
    if not cleaned_path.is_file():
        parser.error(f"Missing {cleaned_path}. Run scripts/fetch_benchmark_data.py and scripts/clean_dataset.py first.")

    cleaned = bf.load_cleaned_data(cleaned_path)
    train, val, test, feature_cols, meta = build_active_glut_dataset(cleaned, config, split_mode=mode)
    eval_res = fit_and_evaluate(
        train, val, test, feature_cols, seed=int(config["models"].get("random_seed", 42))
    )

    digest = hashlib.sha256()
    with cleaned_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)

    report = {
        "task": "next_day_active_glut_train_fixed_q70_q30",
        "definition": (
            "active_glut(e, t+1) = 1[log_arrival(e, t+1) >= Q70_train(c) "
            "AND log_price(e, t+1) <= Q30_train(c)] on active consecutive pairs (n_comm_day >= 10)"
        ),
        "split_mode": mode,
        "split_stats": meta["split_stats"],
        "cutoff_config": {
            "arr_pct_min": meta["cutoffs"]["arr_pct_min"],
            "price_pct_max": meta["cutoffs"]["price_pct_max"],
            "n_commodities_fitted_on_train": len(meta["cutoffs"]["commodity_log_arrival_cut"]),
        },
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        **eval_res,
        "input": {
            "cleaned_rows": int(len(cleaned)),
            "cleaned_csv_sha256": digest.hexdigest(),
        },
        "versions": {
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    s = report["summary"]
    p_te = report["models"]["Naive Persistence"]["test"]
    print("=== FreshRoute Path A: Next-Day Active Glut (Train-Fixed Q70/Q30) ===", flush=True)
    print(
        f"Naive Persistence (Test): P={p_te['precision']:.2%}  R={p_te['recall']:.2%}  F1={p_te['f1']:.2%}",
        flush=True,
    )
    print(
        f"4-Head Ensemble   (Test): P={s['test_precision']:.2%}  R={s['test_recall']:.2%}  F1={s['test_f1']:.2%}  "
        f"PR-AUC={s['test_pr_auc']:.4f}  ROC-AUC={s['test_roc_auc']:.4f}",
        flush=True,
    )
    print(
        f"Lift vs Persist         : P={s['precision_lift_vs_persistence']:+.2%}  "
        f"R={s['recall_lift_vs_persistence']:+.2%}  F1={s['f1_lift_vs_persistence']:+.2%}",
        flush=True,
    )
    print(f"Meets >=80% P / R / F1  : {s['meets_80_all']} (runtime {report['total_runtime_seconds']}s)", flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
