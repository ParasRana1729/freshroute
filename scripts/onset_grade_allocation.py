"""Forecast reported market/crop volume and allocate it across currently visible grades."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from scripts import prepare_onset_archive as prep

GROUP = ["mkt_comm", "d"]
MARKET = [
    "total",
    "count",
    "median_price",
    "concentration",
    "previous_total",
    "previous_count",
    "weekday",
]
ENTITY = MARKET + [
    "amount",
    "quote",
    "share",
    "historical_share",
    "quote_gap",
    "report_gap",
    "historical_amount",
]


def design(rows):
    rows = (
        rows.sort("entity", "d")
        .with_columns(
            total=pl.col("amount").sum().over(GROUP),
            count=pl.len().over(GROUP),
            median_price=pl.col("quote").median().over(GROUP),
            weekday=pl.col("date").dt.weekday(),
            report_gap=pl.col("d").diff().over("entity"),
        )
        .with_columns(
            share=pl.when(pl.col("total") > 0)
            .then(pl.col("amount") / pl.col("total"))
            .otherwise(1 / pl.col("count")),
            quote_gap=pl.col("quote").log1p() - pl.col("median_price").log1p(),
        )
        .with_columns(
            concentration=pl.col("share").pow(2).sum().over(GROUP),
            historical_share=pl.col("share")
            .rolling_mean(7, min_samples=1)
            .over("entity"),
            historical_amount=pl.col("amount")
            .rolling_mean(7, min_samples=1)
            .over("entity"),
        )
    )
    markets = rows.select(*GROUP, "total", "count").unique().sort(GROUP)
    history = markets.with_columns(
        previous_total=pl.col("total").rolling_mean(7, min_samples=1).over("mkt_comm"),
        previous_count=pl.col("count").rolling_mean(7, min_samples=1).over("mkt_comm"),
    )
    return rows.join(
        history.select(*GROUP, "previous_total", "previous_count"),
        on=GROUP,
        validate="m:1",
    )


def resolved(rows):
    # Conditional on the market/crop reporting tomorrow. Missing grades have
    # zero observed allocation only within a known, positive-volume market report.
    markets = rows.select(*GROUP, "total").unique().filter(pl.col("total") > 0)
    tomorrow = markets.select(
        "mkt_comm", (pl.col("d") - 1).alias("d"), pl.col("total").alias("next_total")
    )
    quotes = rows.select(
        "entity", (pl.col("d") - 1).alias("d"), pl.col("amount").alias("next_amount")
    )
    return (
        rows.join(tomorrow, on=GROUP, validate="m:1")
        .join(quotes, on=["entity", "d"], how="left", validate="1:1")
        .with_columns(
            reports=pl.col("next_amount").is_not_null().cast(pl.Int8),
            next_share=pl.col("next_amount").fill_null(0) / pl.col("next_total"),
        )
        .with_columns(retained=pl.col("next_share").sum().over(GROUP))
    )


def allocate(frame, weights, retained, total):
    weighted = frame.select(*GROUP).with_columns(w=pl.Series(weights).clip(1e-10, 1))
    share = (
        weighted.select(pl.col("w") / pl.col("w").sum().over(GROUP))
        .to_series()
        .to_numpy()
        * retained
    )
    return share, np.log1p(share * total)


def forecast(rows, start, stop):
    from lightgbm import LGBMClassifier, LGBMRegressor

    train = resolved(rows.filter(pl.col("date") < start))
    future = rows.filter(pl.col("date").is_between(start, stop, closed="left"))
    groups = train.unique(subset=GROUP, keep="first").sort(GROUP)
    sample = train.filter(pl.struct("d", "entity").hash(seed=145) % 4 == 0).sort(
        "d", "entity"
    )
    options = dict(
        n_estimators=120,
        learning_rate=0.07,
        num_leaves=31,
        min_child_samples=70,
        n_jobs=2,
        verbosity=-1,
        random_state=145,
    )

    def fit(source, target, names, classification=False, log=False):
        model = (
            LGBMClassifier(**options) if classification else LGBMRegressor(**options)
        )
        y = source[target].to_numpy()
        model.fit(source.select(names).to_numpy(), np.log1p(y) if log else y)
        x = future.select(names).to_numpy()
        if classification:
            return model.predict_proba(x)[:, 1]
        pred = model.predict(x)
        return np.expm1(pred).clip(0, None) if log else pred.clip(0, 1)

    total = fit(groups, "next_total", MARKET, log=True)
    retained = fit(groups, "retained", MARKET)
    reporting = fit(sample, "reports", ENTITY, classification=True)
    share = fit(sample.filter(pl.col("reports") == 1), "next_share", ENTITY)
    control = allocate(future, future["historical_share"].to_numpy(), retained, total)
    model = allocate(future, reporting * share, retained, total)
    return future.select("entity", "d").with_columns(
        allocation_siblings=(future["count"] - 1),
        allocation_total=pl.Series(np.log1p(total)),
        allocation_retained=pl.Series(retained),
        allocation_base_share=pl.Series(control[0]),
        allocation_base_amount=pl.Series(control[1]),
        allocation_model_share=pl.Series(model[0]),
        allocation_model_amount=pl.Series(model[1]),
        allocation_model_reporting=pl.Series(reporting),
    )


def diagnostic(rows, heads):
    april = rows.filter(pl.col("date").is_between(date(2026, 4, 1), date(2026, 4, 30)))
    observed = resolved(april).join(heads, on=["entity", "d"], validate="1:1")
    siblings = observed.filter(pl.col("allocation_siblings") > 0)
    return {
        "scope": "April auxiliary share error on day-t entities with at least one sibling grade/variety and a positive reported market/crop total the next day",
        "rows": siblings.height,
        "observed_market_crop_transitions": siblings.select(GROUP).unique().height,
        **{
            name
            + "_mean_absolute_share_error": siblings.select(
                (pl.col("allocation_" + name + "_share") - pl.col("next_share"))
                .abs()
                .mean()
            ).item()
            for name in ("base", "model")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path)
    args = parser.parse_args()
    raw = (
        pl.scan_parquet(args.work_dir / "cleaned.parquet")
        .filter(pl.col("date") < pl.date(2026, 5, 1))
        .with_columns(
            pl.col("arrival").cast(pl.Float64).alias("amount"),
            pl.col("modal_price").cast(pl.Float64).alias("quote"),
        )
    )
    # Reuse stable identifiers only. Both quantity and price inputs are raw.
    keyed = (
        prep.cross_section(
            raw, date(2026, 1, 31), prep.bf.load_config(), stable_ids=True
        )
        .select("entity", "mkt_comm", "d", "date", "amount", "quote")
        .collect()
    )
    data = design(keyed)
    pred = [forecast(data, date(2026, m, 1), date(2026, m + 1, 1)) for m in (2, 3, 4)]
    heads = pl.concat(pred).sort("entity", "d")
    heads.write_parquet(args.output)
    if args.diagnostic:
        args.diagnostic.write_text(json.dumps(diagnostic(data, heads), indent=2) + "\n")
