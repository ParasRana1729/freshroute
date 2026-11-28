"""Replay a neural stack with causal commodity reporting context."""

import argparse
from datetime import date
import json
from pathlib import Path

import polars as pl

from scripts import benchmark_onset_cohort as cohort

FIT_END = date(2026, 3, 21)
KEYS = ["d", "commodity"]


def reporting_context(history, cutoff):
    """Describe the feature day without using next-day reporting membership."""
    current = history.group_by(KEYS).agg(
        report_rows=pl.len().cast(pl.Int32),
        markets=pl.struct("state", "market").n_unique(),
        glut_rate=pl.col("surplus").mean(),
        borderline_arrival=(
            (pl.col("p_arr") - cutoff["arrival_pct_min"]).abs() <= 0.05
        ).mean(),
        borderline_price=(
            (pl.col("p_price") - cutoff["price_pct_max"]).abs() <= 0.05
        ).mean(),
        arrival_iqr=pl.col("log_arrival").quantile(0.75)
        - pl.col("log_arrival").quantile(0.25),
        price_iqr=pl.col("log_price").quantile(0.75)
        - pl.col("log_price").quantile(0.25),
    )
    result = current
    lags = ["report_rows", "glut_rate", "arrival_iqr", "price_iqr"]
    for days in (1, 7):
        earlier = current.select(
            (pl.col("d") + days).alias("d"),
            "commodity",
            *[pl.col(col).alias(f"{col}_lag_{days}") for col in lags],
        )
        result = result.join(earlier, on=KEYS, how="left", validate="1:1")
    return result.with_columns(
        *[
            (pl.col(col) - pl.col(f"{col}_lag_{days}")).alias(f"{col}_change_{days}")
            for days in (1, 7)
            for col in lags
        ]
    ).drop(*[f"{col}_lag_{days}" for days in (1, 7) for col in lags])


def run(directory):
    cutoff = cohort.prep.bf.load_config()["surplus_cs"]
    history = pl.scan_parquet(directory / "peer_history.parquet")
    context = reporting_context(history, cutoff)
    identities = history.select(*cohort.IDENTITY, "commodity")

    def read(end):
        incumbent = pl.scan_parquet(directory / f"incumbent_{end}.parquet")
        neural = pl.scan_parquet(directory / f"neural_{end}.parquet")
        return (
            incumbent.join(
                neural,
                on=cohort.IDENTITY,
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            .join(
                identities,
                on=cohort.IDENTITY,
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            .join(context, on=KEYS, how="left", validate="m:1", maintain_order="left")
            .drop("commodity")
            .collect()
        )

    march, april = read(cohort.APRIL_START), read(cohort.MAY_START)
    if sum(
        frame["report_rows"].null_count() + frame["neural_joint"].null_count()
        for frame in (march, april)
    ):
        raise ValueError("Missing historical context or neural forecasts")
    context_columns = [
        name for name in context.collect_schema().names() if name not in KEYS
    ]
    fit = march.filter(pl.col("date") < FIT_END)
    validation = march.filter(pl.col("date") >= FIT_END)
    report = {}
    for name, dropped in [("control", context_columns), ("reporting_context", [])]:
        frozen = cohort.select_model(
            name, fit.drop(*dropped), validation.drop(*dropped), 3
        )
        replay = cohort.test_report(april.drop(*dropped), frozen)
        replay.pop("by_target_date")
        report[name] = replay
    return {
        "task": "National Track 1A next-day glut onset",
        "stacking_train": "March 2–21, 2026",
        "threshold_and_model_selection": "March 22–31, 2026",
        "development_replay": "April 2–30, 2026",
        "calibration_rows": len(validation),
        "calibration_positives": validation["y"].sum(),
        "reporting_context_columns": context_columns,
        "models": report,
        "fresh_test": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.work_dir), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
