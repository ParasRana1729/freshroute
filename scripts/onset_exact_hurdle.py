"""Predict onset by marginalizing the four exact local arrival/quote change cases."""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

IDS = ["entity", "d"]
LEVELS = ["amount", "quote"]
INPUT = [
    "state",
    "commodity",
    "weekday",
    "rule_state",
    "n_comm",
    "p_arr",
    "p_price",
    "log_arrival",
    "log_price",
    "price_spread",
    "p_arr_mean_7",
    "p_price_mean_7",
    "p_arr_std_7",
    "p_price_std_7",
    "days_since_glut",
    "entity_onset_rate",
    "mkt_comm_onset_rate",
    "state_comm_onset_rate",
    "arrival_cutoff",
    "price_cutoff",
    "forecast_rank_log_arrival",
    "forecast_rank_log_price",
]
EXTRA = [
    f"{x}_{s}"
    for x in LEVELS
    for s in ("run", "increment", "repeat_rate", "market_increment")
]


def history(rows):
    out = rows.sort(IDS)
    gap = pl.col("d").diff().over("entity")
    for name in LEVELS:
        change = pl.col(name).cast(pl.Float64).diff().over("entity")
        repeated = (gap.eq(1) & change.eq(0)).fill_null(False)
        out = (
            out.with_columns(
                repeated=repeated,
                step=pl.when((gap == 1) & (change != 0)).then(change.abs()),
            )
            .with_columns(
                pl.when(~pl.col("repeated"))
                .then(pl.col("d"))
                .forward_fill()
                .over("entity")
                .alias("start"),
                pl.col("step")
                .rolling_median(14, min_samples=1)
                .over("entity")
                .alias(name + "_increment"),
                pl.col("repeated")
                .cast(pl.Float32)
                .rolling_mean(14, min_samples=1)
                .over("entity")
                .alias(name + "_repeat_rate"),
            )
            .with_columns(
                (pl.col("d") - pl.col("start") + 1).alias(name + "_run"),
                pl.col(name + "_increment")
                .median()
                .over("mkt_comm", "d")
                .alias(name + "_market_increment"),
            )
            .drop("step", "start", "repeated")
        )
    return out


def cases(rows):
    later = rows.select(
        "entity",
        (pl.col("d") - 1).alias("d"),
        *[pl.col(x).alias("next_" + x) for x in LEVELS],
    )
    return rows.join(later, on=IDS, validate="1:1").select(
        *IDS,
        (
            (pl.col("amount") != pl.col("next_amount")).cast(pl.Int8)
            + 2 * (pl.col("quote") != pl.col("next_quote")).cast(pl.Int8)
        ).alias("case"),
    )


def build(source_dir, raw, start, end):
    from lightgbm import LGBMClassifier
    from scripts import benchmark_onset_cohort as cohort

    _, source = cohort.open_sources(source_dir)
    features = INPUT + EXTRA
    normal = source.filter(pl.col("surplus") == 0).join(
        raw.lazy().select(*IDS, *EXTRA), on=IDS, validate="1:1", how="left"
    )
    train = (
        normal.filter(pl.col("date") < start, pl.struct(IDS).hash(seed=912) % 4 == 0)
        .select(*IDS, *features, "y")
        .join(
            cases(raw.filter(pl.col("date") <= start)).lazy(),
            on=IDS,
            how="left",
            validate="1:1",
        )
        .sort("d", "entity")
        .collect()
    )
    if train["case"].null_count():
        raise ValueError("Unresolved raw movement outcome")
    forecast = (
        normal.filter(pl.col("date") > start, pl.col("date") < end)
        .select(*IDS, *features)
        .sort("d", "entity")
        .collect()
    )
    if forecast["quote_run"].null_count():
        raise ValueError("Eligible row lacks raw history")
    x = train.select(features).to_numpy()
    f = forecast.select(features).to_numpy()
    y = train["y"].to_numpy()
    regime = train["case"].to_numpy()
    params = dict(
        n_jobs=2,
        learning_rate=0.065,
        num_leaves=23,
        min_child_samples=100,
        random_state=912,
        verbosity=-1,
    )
    rounds = 60

    def model(n):
        return LGBMClassifier(n_estimators=n, **params)

    gate = model(rounds).fit(x, regime)
    if list(gate.classes_) != [0, 1, 2, 3]:
        raise ValueError("Missing transition class")
    probs = gate.predict_proba(f)
    mixture = np.zeros(len(f))
    for k in range(4):
        mask = regime == k
        expert = model(rounds).fit(x[mask], y[mask])
        mixture += probs[:, k] * expert.predict_proba(f)[:, 1]
    direct = model(8 * rounds).fit(x, y).predict_proba(f)[:, 1]
    return forecast.select(IDS).with_columns(
        hurdle_mixture=pl.Series(mixture), hurdle_direct=pl.Series(direct)
    )


if __name__ == "__main__":
    from scripts import prepare_onset_archive as prep

    p = argparse.ArgumentParser(description=__doc__)
    for k in ["work-dir", "february-dir", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    raw = (
        pl.scan_parquet(a.work_dir / "cleaned.parquet")
        .filter(pl.col("date") < pl.date(2026, 5, 1))
        .with_columns(
            pl.col("arrival").alias("amount"), pl.col("modal_price").alias("quote")
        )
    )
    keyed = (
        prep.cross_section(
            raw, date(2026, 1, 31), prep.bf.load_config(), stable_ids=True
        )
        .select(*IDS, "date", "mkt_comm", *LEVELS)
        .collect()
    )
    hist = history(keyed)
    ends = [date(2026, 1, 31), date(2026, 2, 28), date(2026, 3, 31), date(2026, 4, 30)]
    folds = [
        build(a.february_dir if i == 0 else a.work_dir, hist, x, y)
        for i, (x, y) in enumerate(zip(ends, ends[1:]))
    ]
    pl.concat(folds).write_parquet(a.output)
