"""Forecast crop-day incidence from all current reports and already resolved transitions.

Run with --work-dir pointing to the canonical March/April source cache, then
pass --crop-incidence <output parquet> to the March-selected blend benchmark.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

from scripts.onset_gate_thresholds import alert_thresholds, choose_gate_thresholds
from scripts.train_onset_f1 import f1_metrics

KEYS = ["commodity", "d"]
COMPOSITION = [
    "normal_count",
    "near_arrival",
    "near_price",
    "near_both",
    "high_arrival",
    "low_price",
]
CONTEXT = [
    "active",
    "weekday",
    "month",
    "markets",
    "today_glut",
    "arr_step",
    "price_step",
]
COUNTERS = ["origin_count", "resolved", "onsets"]


def crop_days(reports, arrival_cut, price_cut):
    active = reports.filter(pl.col("surplus").is_not_null())
    normal = active.filter(pl.col("surplus") == 0)
    # Anchor each transition on its resolution date. A missing next report has
    # unknown outcome and contributes only to the origin (report opportunity) count.
    previous = normal.select("entity", "commodity", (pl.col("d") + 1).alias("d"))
    origin = previous.group_by(KEYS).agg(pl.len().alias("origin_count"))
    resolved = (
        previous.join(active.select("entity", *KEYS, "surplus"), on=["entity", *KEYS])
        .group_by(KEYS)
        .agg(
            pl.len().alias("resolved"),
            pl.col("surplus").cast(pl.Int64).sum().alias("onsets"),
        )
    )
    a, p = pl.col("p_arr"), pl.col("p_price")
    composition = normal.group_by(KEYS).agg(
        pl.len().alias("normal_count"),
        ((a - arrival_cut).abs() <= 0.10).mean().alias("near_arrival"),
        ((p - price_cut).abs() <= 0.10).mean().alias("near_price"),
        ((a >= arrival_cut - 0.1) & (p <= price_cut + 0.1)).mean().alias("near_both"),
        (a >= arrival_cut).mean().alias("high_arrival"),
        (p <= price_cut).mean().alias("low_price"),
    )
    context = active.group_by(KEYS).agg(
        pl.len().alias("active"),
        pl.col("market").n_unique().alias("markets"),
        pl.col("surplus").mean().alias("today_glut"),
        (pl.col("log_arrival") - pl.col("log_arrival_mean_7")).mean().alias("arr_step"),
        (pl.col("log_price") - pl.col("log_price_mean_7")).mean().alias("price_step"),
    )
    # Include days without any reports so that rolling windows count calendar days.
    axis = reports.select("d").unique().collect()
    days = pl.DataFrame(
        {"d": np.arange(axis["d"].min(), axis["d"].max() + 1, dtype=np.int32)}
    ).lazy()
    daily = (
        days.join(reports.select("commodity").unique(), how="cross")
        .join(origin, on=KEYS, how="left")
        .join(resolved, on=KEYS, how="left")
        .join(context, on=KEYS, how="left")
        .join(composition, on=KEYS, how="left")
        .sort(KEYS)
        .with_columns(
            pl.col(COUNTERS).fill_null(0),
            weekday=pl.col("d").cast(pl.Date).dt.weekday(),
            month=pl.col("d").cast(pl.Date).dt.month(),
        )
    )
    summaries = []
    for n in (1, 7, 28):
        total = {
            k: pl.col(k).rolling_sum(n, min_samples=1).over("commodity")
            for k in COUNTERS
        }
        summaries.extend(
            [
                ((total["onsets"] + 0.5) / (total["resolved"] + 10)).alias(
                    f"past_rate_{n}"
                ),
                ((total["resolved"] + 1) / (total["origin_count"] + 2)).alias(
                    f"past_reporting_{n}"
                ),
            ]
        )
    return daily.with_columns(*summaries).collect()


def fit_rates(daily, first, last):
    from lightgbm import LGBMRegressor

    # Only training targets read resolution day t+1, which must be <= first.
    targets = daily.select(
        "commodity", (pl.col("d") - 1).alias("d"), "resolved", "onsets"
    )
    train = (
        daily.filter(pl.col("d") < first)
        .drop("resolved", "onsets")
        .join(targets, on=KEYS)
        .filter(pl.col("normal_count") > 0, pl.col("resolved") > 0)
    )
    forecast = daily.filter(
        pl.col("d").is_between(first + 1, last - 1), pl.col("normal_count") > 0
    )
    weights = train["resolved"].to_numpy()
    labels = train["onsets"].to_numpy() / weights
    features = (
        COMPOSITION + CONTEXT + [c for c in daily.columns if c.startswith("past_")]
    )
    preds = []
    for cols in (COMPOSITION, features):
        model = LGBMRegressor(
            n_estimators=90,
            num_leaves=15,
            min_child_samples=80,
            learning_rate=0.045,
            random_state=314,
            n_jobs=2,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(train.select(cols).to_pandas(), labels, sample_weight=weights)
        preds.append(
            np.clip(model.predict(forecast.select(cols).to_pandas()), 0.002, 0.35)
        )
    return forecast.select(KEYS).with_columns(
        pl.Series("composition", preds[0]),
        pl.Series("dynamic", preds[1]),
        pl.Series("incidence_log_odds_shift", logit(preds[1]) - logit(preds[0])),
    )


def build(directory, output, diagnostic=None):
    from scripts import benchmark_onset_cohort as cohort

    reports = pl.scan_parquet(directory / "peer_history.parquet").filter(
        pl.col("d").cast(pl.Date) < cohort.MAY_START
    )
    cut = cohort.prep.bf.load_config()["surplus_cs"]
    daily = crop_days(reports, cut["arrival_pct_min"], cut["price_pct_max"])
    starts = [
        (day - date(1970, 1, 1)).days
        for day in (cohort.MARCH_START, cohort.APRIL_START, cohort.MAY_START)
    ]
    rates = pl.concat([fit_rates(daily, a, b) for a, b in zip(starts, starts[1:])])
    # Broadcast to every normal day-t report, independent of next-day reporting.
    features = (
        reports.filter(pl.col("surplus") == 0)
        .join(rates.lazy(), on=KEYS, how="inner", validate="m:1")
        .select("entity", "d", "incidence_log_odds_shift")
        .sort("d", "entity")
        .collect()
    )
    features.write_parquet(output)
    if diagnostic:
        # Outcome join solely for retrospective evaluation, after forecasts are written.
        observed = (
            pl.scan_parquet(directory / "pairs.parquet")
            .filter(
                pl.col("d").is_between(starts[1] + 1, starts[2] - 1),
                pl.col("surplus") == 0,
            )
            .group_by(KEYS)
            .agg(pl.len().alias("n"), pl.col("y").sum().alias("hits"))
            .collect()
        )
        scored = observed.join(rates, on=KEYS, how="left", validate="1:1")
        if scored["dynamic"].null_count():
            raise ValueError("Missing forecast for evaluated crop-day")
        w = scored["n"].to_numpy()
        observed_rate = scored["hits"].to_numpy() / w
        report = {
            "evaluation": "April development crop-day incidence among resolved national rows",
            "rows": int(w.sum()),
            "onsets": int(scored["hits"].sum()),
            "evaluated_crop_days": scored.height,
            "forecast_population_march_and_april": features.height,
            "weighted_rate_rmse": {
                k: float(
                    np.sqrt(
                        np.average(
                            (scored[k].to_numpy() - observed_rate) ** 2, weights=w
                        )
                    )
                )
                for k in ("composition", "dynamic")
            },
        }
        diagnostic.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{rates.height} crop-days and {features.height} day-t forecasts")


def replay(cal, april, cal_scores, april_scores, path):
    expected = pl.scan_parquet(path)

    def shift(frame):
        joined = (
            frame.lazy()
            .select("entity", "d")
            .join(
                expected,
                on=["entity", "d"],
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            .collect()
        )
        if joined["incidence_log_odds_shift"].null_count():
            raise ValueError("Missing crop-day forecast")
        return joined["incidence_log_odds_shift"].to_numpy()

    def adjusted(scores, offset, w):
        return expit(logit(np.clip(scores, 1e-12, 1 - 1e-12)) + w * offset)

    cal_shift = shift(cal)
    candidates = []
    for weight in (0.25, 0.5, 1.0):
        value = adjusted(cal_scores, cal_shift, weight)
        cuts, f1 = choose_gate_thresholds(
            cal["y"].to_numpy(), value, cal["rule_state"].to_numpy()
        )
        candidates.append(dict(weight=weight, cuts=cuts, f1=f1))
    best = max(candidates, key=lambda v: v["f1"])
    values = adjusted(april_scores, shift(april), best["weight"])
    cuts = alert_thresholds(april["rule_state"].to_numpy(), best["cuts"])
    baseline_cuts, _ = choose_gate_thresholds(
        cal["y"].to_numpy(), cal_scores, cal["rule_state"].to_numpy()
    )
    baseline_cutoff = alert_thresholds(april["rule_state"].to_numpy(), baseline_cuts)
    return {
        "april_adjusted_average_precision": float(
            average_precision_score(april["y"].to_numpy(), values)
        ),
        "april_adjusted_with_original_march_thresholds": f1_metrics(
            april["y"].to_numpy(), values, baseline_cutoff
        ),
        "march_selection": best,
        "april": f1_metrics(april["y"].to_numpy(), values, cuts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--diagnostic",
        type=Path,
        help="Report aggregate April forecast error after writing predictions",
    )
    args = parser.parse_args()
    build(args.work_dir, args.output, args.diagnostic)
