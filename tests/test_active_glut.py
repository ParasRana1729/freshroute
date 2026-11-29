"""Automated anti-leakage, invariance, collapse, and benchmark tests for Path A Active Glut."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_features as bf  # noqa: E402
from scripts import train_active_glut as tag  # noqa: E402
from scripts import train_onset_f1 as tof  # noqa: E402


def _build_all_causal_features(
    sample: pd.DataFrame,
    config: dict[str, Any],
    train_end: str | pd.Timestamp,
) -> tuple[pd.DataFrame, list[str]]:
    ek = list(config.get("entity_keys", bf.ENTITY_KEYS))
    feat = bf.build_features(sample, config, train_end)
    feat, peer_cols, hist_cols = tof.add_causal_history(feat, ek)
    feat, cut_cols = tof.add_peer_cutoffs(feat, config["surplus_cs"])
    train_rows = feat.loc[feat["date"] <= pd.Timestamp(train_end)]
    cutoffs = tag.fit_train_commodity_cutoffs(
        train_rows,
        arr_pct_min=float(config["surplus_cs"]["arrival_pct_min"]),
        price_pct_max=float(config["surplus_cs"]["price_pct_max"]),
    )
    feat, fx_cols = tag.add_active_glut_causal_features(
        feat,
        cutoffs=cutoffs,
        entity_keys=ek,
        train_end_date=train_end,
        smoothing_m=float(config["shrinkage"]["smoothing_m"]),
    )
    causal_base = [c for c in bf.get_feature_columns() if not c.startswith("prior_")]
    feature_cols = [*causal_base, *peer_cols, *hist_cols, *cut_cols, *fx_cols]
    return feat, feature_cols


@pytest.fixture(scope="module")
def active_glut_context() -> dict[str, Any]:
    config = bf.load_config()
    cleaned = bf.load_cleaned_data(config=config)
    train, val, test, feature_cols, meta = tag.build_active_glut_dataset(cleaned, config)
    return {
        "config": config,
        "cleaned": cleaned,
        "train": train,
        "val": val,
        "test": test,
        "feature_cols": feature_cols,
        "meta": meta,
    }


def test_1_chronological_non_overlap(active_glut_context: dict[str, Any]) -> None:
    train = active_glut_context["train"]
    val = active_glut_context["val"]
    test = active_glut_context["test"]

    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert train["target_date"].max() < val["date"].min()
    assert val["target_date"].max() < test["date"].min()
    assert val["date"].dt.dayofweek.nunique() == 7
    assert val["target_date"].dt.dayofweek.nunique() == 7


def test_2_zero_forbidden_columns(active_glut_context: dict[str, Any]) -> None:
    feature_cols = active_glut_context["feature_cols"]
    bad = sorted(set(feature_cols) & tag.FORBIDDEN_ACTIVE_GLUT_COLS)
    assert not bad, f"Forbidden leakage columns found: {bad}"


def test_3_future_drop_and_perturbation_invariance(active_glut_context: dict[str, Any]) -> None:
    """Dropping or wildly perturbing t+1 rows must leave all <= t features byte-identical."""
    config = active_glut_context["config"]
    cleaned = active_glut_context["cleaned"]
    ek = list(config.get("entity_keys", bf.ENTITY_KEYS))

    sample = cleaned[
        (cleaned["date"] >= pd.Timestamp("2025-11-01"))
        & (cleaned["date"] <= pd.Timestamp("2025-11-08"))
    ].copy()
    train_end = pd.Timestamp("2025-11-05")

    feat_base, feature_cols = _build_all_causal_features(sample, config, train_end)
    compare_cols = ek + ["date"] + feature_cols

    base_train = (
        feat_base[feat_base["date"] <= train_end][compare_cols]
        .sort_values(ek + ["date"], kind="mergesort")
        .reset_index(drop=True)
    )
    base_nov07 = (
        feat_base[feat_base["date"] <= pd.Timestamp("2025-11-07")][compare_cols]
        .sort_values(ek + ["date"], kind="mergesort")
        .reset_index(drop=True)
    )

    # Case A: Drop all rows after train_end
    sample_a = sample[sample["date"] <= train_end].copy()
    feat_a, _ = _build_all_causal_features(sample_a, config, train_end)
    got_a = (
        feat_a[compare_cols]
        .sort_values(ek + ["date"], kind="mergesort")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(base_train, got_a, check_exact=True)

    # Case B: Perturb future prices x500, arrivals x1000, drop half of Nov 6
    sample_b = sample.copy()
    fmask = sample_b["date"] > train_end
    sample_b.loc[fmask, "price_per_kg"] = sample_b.loc[fmask, "price_per_kg"] * np.float32(500.0)
    sample_b.loc[fmask, "arrival_tonnes"] = sample_b.loc[fmask, "arrival_tonnes"] * np.float32(1000.0)
    nov06_idx = sample_b.index[sample_b["date"] == pd.Timestamp("2025-11-06")]
    sample_b = sample_b.drop(index=nov06_idx[::2]).reset_index(drop=True)

    feat_b, _ = _build_all_causal_features(sample_b, config, train_end)
    got_b = (
        feat_b[feat_b["date"] <= train_end][compare_cols]
        .sort_values(ek + ["date"], kind="mergesort")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(base_train, got_b, check_exact=True)

    # Case C: Drop rows after Nov 7 (checks Val-window causality)
    sample_c = sample[sample["date"] <= pd.Timestamp("2025-11-07")].copy()
    feat_c, _ = _build_all_causal_features(sample_c, config, train_end)
    got_c = (
        feat_c[compare_cols]
        .sort_values(ek + ["date"], kind="mergesort")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(base_nov07, got_c, check_exact=True)


def test_4_shuffled_target_collapse(active_glut_context: dict[str, Any]) -> None:
    """Permuting training labels must collapse Test ROC-AUC to ~0.50 and PR-AUC near base rate."""
    train = active_glut_context["train"]
    test = active_glut_context["test"]
    feature_cols = active_glut_context["feature_cols"]

    y_tr = train["y_active_glut"].to_numpy(dtype=np.int32)
    y_te = test["y_active_glut"].to_numpy(dtype=np.int32)
    base_rate = float(np.mean(y_te))

    pr_aucs: list[float] = []
    roc_aucs: list[float] = []
    for seed in (42, 43, 44):
        rng = np.random.default_rng(seed)
        y_tr_shuf = rng.permutation(y_tr)
        clf = XGBClassifier(
            tree_method="hist",
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=12,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=8.0,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(train[feature_cols], y_tr_shuf)
        p_te = clf.predict_proba(test[feature_cols])[:, 1]
        pr_aucs.append(float(average_precision_score(y_te, p_te)))
        roc_aucs.append(float(roc_auc_score(y_te, p_te)))

    mean_roc = float(np.mean(roc_aucs))
    mean_pr = float(np.mean(pr_aucs))
    max_pr = float(np.max(pr_aucs))
    assert 0.45 <= mean_roc <= 0.55, (
        f"Mean shuffled ROC-AUC {mean_roc:.4f} (seeds={roc_aucs}) outside [0.45, 0.55]"
    )
    assert mean_pr <= base_rate + 0.05, (
        f"Mean shuffled PR-AUC {mean_pr:.4f} (seeds={pr_aucs}) exceeded base+0.05 ({base_rate + 0.05:.4f})"
    )
    assert max_pr <= 0.25, (
        f"Max shuffled PR-AUC {max_pr:.4f} (seeds={pr_aucs}) exceeded 0.25"
    )


def test_5_metrics_report_meets_80_and_beats_persistence() -> None:
    metrics_path = ROOT / "data/processed/active_glut_metrics.json"
    assert metrics_path.is_file(), f"Missing {metrics_path}. Run scripts/train_active_glut.py first."
    report = json.loads(metrics_path.read_text(encoding="utf-8"))

    summary = report["summary"]
    assert summary["test_precision"] >= 0.80, f"Test precision {summary['test_precision']:.4f} < 0.80"
    assert summary["test_recall"] >= 0.80, f"Test recall {summary['test_recall']:.4f} < 0.80"
    assert summary["test_f1"] >= 0.80, f"Test F1 {summary['test_f1']:.4f} < 0.80"
    assert summary["beats_persistence_f1"], "Ensemble did not beat Naive Persistence on Test F1"
    assert summary["meets_80_all"] is True
