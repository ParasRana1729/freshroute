"""Summarize other crops in the same yard from unpaired feature-day reports."""

import argparse
from pathlib import Path

import polars as pl

YARD = ["state_name", "market_center_name"]
CROP = [*YARD, "commodity_name"]
KEY = [*CROP, "d"]


def build(reports):
    daily = (
        reports.group_by(*CROP, "date")
        .agg(
            pl.col("arrival").cast(pl.Float64).sum(),
            pl.col("modal_price").cast(pl.Float64).median(),
        )
        .with_columns(pl.col("date").cast(pl.Int32).alias("d"))
        .drop("date")
    )
    # Reference the exact four earlier matching weekdays, never a future report.
    for days in (7, 14, 21, 28):
        past = daily.select(
            *CROP,
            (pl.col("d") + days).alias("d"),
            pl.col("arrival").alias(f"a{days}"),
            pl.col("modal_price").alias(f"p{days}"),
        )
        daily = daily.join(past, on=KEY, how="left", validate="1:1")
    a = pl.mean_horizontal([f"a{i}" for i in (7, 14, 21, 28)])
    p = pl.mean_horizontal([f"p{i}" for i in (7, 14, 21, 28)])
    daily = daily.with_columns(
        volume=(pl.col("arrival").log1p() - a.log1p()),
        price=pl.when((pl.col("modal_price") > 0) & (p > 0)).then(
            pl.col("modal_price").log() - p.log()
        ),
    )
    yard_day = [*YARD, "d"]

    def other_sum(expr):
        expr = expr.fill_null(0)
        return expr.sum().over(yard_day) - expr

    # One vote per other crop. Missing historical comparisons have zero weight.
    other = (pl.len().over(yard_day) - 1).alias("yard_other_crops")
    features = [other]
    for field, direction in [("volume", 1), ("price", -1)]:
        x = pl.col(field)
        count = other_sum(x.is_not_null().cast(pl.Int32))
        denom = pl.when(count > 0).then(count)
        features.extend(
            [
                (other_sum(x) / denom).round(8).alias(f"yard_{field}_deviation"),
                (other_sum(((direction * x) > 0).cast(pl.Int32)) / denom).alias(
                    f"yard_{field}_breadth"
                ),
                count.alias(f"yard_{field}_comparisons"),
            ]
        )
    result = daily.select(*KEY, *features)
    # Prior yard participation counts also exclude the focal commodity when present.
    totals = daily.group_by(yard_day).agg(pl.len().cast(pl.Int32).alias("total"))
    hist = []
    for lag in (7, 14, 21, 28):
        name = f"count{lag}"
        known = daily.select(
            *KEY, pl.col(f"a{lag}").is_not_null().cast(pl.Int32).alias("had_crop")
        )
        prev = totals.select(*YARD, (pl.col("d") + lag).alias("d"), "total")
        counts = known.join(prev, on=yard_day, how="left", validate="m:1").select(
            *KEY, (pl.col("total") - pl.col("had_crop")).alias(name)
        )
        result = result.join(counts, on=KEY, validate="1:1")
        hist.append(name)
    return result.with_columns(
        (pl.col("yard_other_crops").cast(pl.Float64) - pl.mean_horizontal(hist)).alias(
            "yard_crop_count_deviation"
        )
    ).drop(hist)


def attach(frame, directory, path):
    ids = ["entity", "d"]
    keys = pl.scan_parquet(directory / "market_keys.parquet").select(*ids, *CROP)
    design = (
        frame.lazy()
        .join(keys, on=ids, how="left", validate="1:1", maintain_order="left")
        .join(
            pl.scan_parquet(path),
            on=KEY,
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .drop(CROP)
        .collect()
    )
    if design["yard_other_crops"].null_count():
        raise ValueError("Missing market-day crop features")
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = pl.scan_parquet(args.work_dir / "cleaned.parquet").filter(
        pl.col("date") < pl.date(2026, 5, 1)
    )
    build(reports.collect()).sort(KEY).write_parquet(args.output)
