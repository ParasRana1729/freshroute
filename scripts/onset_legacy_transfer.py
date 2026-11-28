"""Learn one-day market/crop transitions on earlier public records and project current reports."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, LGBMRegressor

from scripts import benchmark_onset_cohort as cohort
from scripts import onset_legacy_season as legacy

MARKET = legacy.MARKET
RANKS = legacy.RANKS
LEVELS = ["log_arrival", "log_price"]
TARGETS = {f"transfer_{col}_change": col for col in [*RANKS, *LEVELS]}
OUTPUTS = [*TARGETS, "transfer_joint"]


def predictors(history):
    frame = history.sort(*MARKET, "day")
    terms = {"gap": pl.col("day").diff().over(MARKET).dt.total_days()}
    for col in [*RANKS, *LEVELS]:
        for size in (3, 7, 28):
            terms[f"{col}_mean_{size}"] = (
                pl.col(col).rolling_mean(size, min_samples=1).over(MARKET)
            )
        terms[f"{col}_change"] = pl.col(col).diff().over(MARKET)
        terms[f"{col}_sd"] = pl.col(col).rolling_std(7, min_samples=2).over(MARKET)
    return frame.with_columns(**terms), [*RANKS, *LEVELS, "month", "weekday", *terms]


def current_market_days(cleaned):
    return (
        cleaned.filter(pl.col("date") < cohort.MAY_START)
        .with_columns(*legacy.normalized_names())
        .group_by(*MARKET, pl.col("date").alias("day"))
        .agg(
            pl.col("arrival").cast(pl.Float64).sum(),
            # clean_archive converts rupees per quintal to rupees per kg.
            (100 * pl.col("modal_price").cast(pl.Float64).median()).alias("price"),
        )
    )


def build(history_path, cleaned, output):
    conf = cohort.prep.bf.load_config()
    history = pl.scan_parquet(history_path)
    if history.select(pl.col("day").max()).collect().item() >= legacy.END:
        raise ValueError("Legacy observations extend past the historical cutoff")
    # Sample whole series after computing national ranks, retaining their consecutive dates.
    sample = history.filter(pl.struct(MARKET).hash(seed=153) % 8 == 0)
    old, features = predictors(sample)
    train = (
        old.with_columns(
            next_day=pl.col("day").shift(-1).over(MARKET),
            **{
                name: pl.col(col).shift(-1).over(MARKET) - pl.col(col)
                for name, col in TARGETS.items()
            },
            transfer_joint=pl.col("legacy_glut").shift(-1).over(MARKET),
        )
        .filter(pl.col("next_day") == pl.col("day") + pl.duration(days=1))
        .select(*features, *OUTPUTS)
        .collect()
    )
    current = current_market_days(pl.scan_parquet(cleaned))
    ranks = legacy.rank_market_days(
        current,
        conf["surplus_cs"],
        conf["cross_section"]["min_n_comm_day"],
        include_levels=True,
    )
    current, _ = predictors(ranks)
    current = current.select(*MARKET, "day", *features).collect()
    x, z = train.select(features).to_pandas(), current.select(features).to_pandas()
    preds = []
    for name in OUTPUTS:
        model = LGBMClassifier if name == "transfer_joint" else LGBMRegressor
        fitted = model(**cohort.stack.default_params(3)).fit(x, train[name].to_numpy())
        values = (
            fitted.predict_proba(z)[:, 1]
            if name == "transfer_joint"
            else fitted.predict(z)
        )
        preds.append(pl.Series(name, values.astype(np.float32)))
    current.select(*MARKET, pl.col("day").cast(pl.Int32).alias("d")).with_columns(
        preds
    ).write_parquet(output)
    print(
        "Legacy consecutive training pairs",
        train.height,
        "current market days",
        current.height,
        flush=True,
    )


def attach(frame, directory, scores):
    keys = (
        pl.scan_parquet(directory / "market_keys.parquet")
        .select(*cohort.IDENTITY, *MARKET)
        .with_columns(*legacy.normalized_names())
    )
    return (
        frame.lazy()
        .join(
            keys, on=cohort.IDENTITY, how="left", validate="1:1", maintain_order="left"
        )
        .join(
            pl.scan_parquet(scores),
            on=[*MARKET, "d"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .drop(*MARKET)
        .collect()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-archive",
        type=Path,
        help="Build prior-year market history including quantity and price levels",
    )
    for arg in ("history", "cleaned", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.legacy_archive:
        config = cohort.prep.bf.load_config()
        legacy.prepare_history(
            args.legacy_archive,
            args.history,
            config["surplus_cs"],
            config["cross_section"]["min_n_comm_day"],
            include_levels=True,
        )
    build(args.history, args.cleaned, args.output)
