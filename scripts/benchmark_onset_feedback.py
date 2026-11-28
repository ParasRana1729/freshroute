"""Measure whether errors from previously resolved forecasts predict tomorrow's onset."""

import argparse
import json
from pathlib import Path

import polars as pl

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_fresh as fresh
from scripts import benchmark_onset_neural_stack as neural


def historical_errors(rows, group, window, prior):
    """Aggregate the preceding calendar days, excluding the current forecast's outcome."""
    daily = (
        rows.group_by(group, "d")
        .agg(
            (pl.col("y") - pl.col("cat_320").cast(pl.Float64)).sum().alias("error_sum"),
            pl.len().alias("count"),
        )
        .sort(group, "d")
    )
    prefix = f"feedback_{group}_{window}d"
    history = daily.rolling(
        "d", group_by=group, period=f"{window}i", closed="left"
    ).agg(
        pl.col("error_sum").sum().alias("error_sum"),
        pl.col("count").sum().alias("count"),
    )
    return history.select(
        group,
        "d",
        (pl.col("error_sum") / (pl.col("count") + prior))
        .cast(pl.Float32)
        .alias(prefix),
        pl.col("count").alias(prefix + "_count"),
    )


def run(directory, benchmark):
    months = [
        fresh.join_heads(
            pl.read_parquet(directory / f"incumbent_{end}.parquet"),
            pl.read_parquet(directory / f"neural_{end}.parquet"),
        )
        for _, end in neural.WINDOWS
    ]
    control = pl.concat(months)
    keys = ["state", "commodity"]
    source = pl.scan_parquet(directory / "peer_history.parquet").select(
        *cohort.IDENTITY, *keys
    )
    design = (
        control.lazy()
        .join(
            source,
            on=cohort.IDENTITY,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .collect()
    )
    if any(design[key].null_count() for key in keys):
        raise ValueError("Missing market context")
    design = design.with_columns(pl.struct(keys).alias("state_commodity"))
    for group, window, prior in [
        ("entity", 14, 5),
        ("state_commodity", 7, 20),
        ("commodity", 1, 20),
    ]:
        history = historical_errors(design, group, window, prior)
        design = design.join(
            history, on=[group, "d"], how="left", validate="m:1", maintain_order="left"
        )
    design = design.drop(*keys, "state_commodity")
    if not design.select(cohort.IDENTITY).equals(control.select(cohort.IDENTITY)):
        raise ValueError(
            "Historical features changed the national evaluation population"
        )
    training, validation = design.head(months[0].height), design.tail(months[1].height)
    chosen, _, _ = cohort.select_model("past_forecast_errors", training, validation, 3)
    baseline = json.loads(benchmark.read_text())
    if (validation.height, int(validation["y"].sum())) != (
        baseline["eligible_rows"],
        baseline["positives"],
    ):
        raise ValueError("Mismatched development archive")
    return {
        "task": baseline["task"],
        "stack_training": baseline["stacking_train"],
        "validation_and_selection": baseline["validation"],
        "eligible_rows": validation.height,
        "positives": int(validation["y"].sum()),
        "control": baseline["validation_results"][fresh.CANDIDATE],
        "candidate": chosen,
        "fresh_test": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.work_dir, args.benchmark)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"Historical forecast errors April validation F1 {report['candidate']['f1']:.4%}"
    )
