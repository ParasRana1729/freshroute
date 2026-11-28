"""Replay a neural stack with causal commodity reporting context."""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

import polars as pl

from scripts import benchmark_onset_cohort as cohort
from scripts import onset_legacy_season as legacy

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


def run(directory, legacy_archive=None, full_march=False):
    if legacy_archive is None:
        cutoff = cohort.prep.bf.load_config()["surplus_cs"]
        history = pl.scan_parquet(directory / "peer_history.parquet")
        context = reporting_context(history, cutoff)
        identities = history.select(*cohort.IDENTITY, "commodity")
        added_columns = [
            name for name in context.collect_schema().names() if name not in KEYS
        ]
        candidate = "reporting_context"
    else:
        config = cohort.prep.bf.load_config()
        legacy_output = directory / "legacy_season.parquet"
        legacy.prepare_history(
            legacy_archive,
            legacy_output,
            config["surplus_cs"],
            config["cross_section"]["min_n_comm_day"],
        )
        history = pl.scan_parquet(legacy_output)
        keys = pl.scan_parquet(directory / "market_keys.parquet")
        candidate = "prior_year_season"

    def read(end):
        incumbent = pl.scan_parquet(directory / f"incumbent_{end}.parquet")
        neural = pl.scan_parquet(directory / f"neural_{end}.parquet")
        rows = incumbent.join(
            neural,
            on=cohort.IDENTITY,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        if legacy_archive is not None:
            data, columns = legacy.add_prior_year_profiles(rows, keys, history)
        else:
            data = (
                rows.join(
                    identities,
                    on=cohort.IDENTITY,
                    how="left",
                    validate="1:1",
                    maintain_order="left",
                )
                .join(
                    context, on=KEYS, how="left", validate="m:1", maintain_order="left"
                )
                .drop("commodity")
            )
            columns = added_columns
        result = data.collect()
        if result["neural_joint"].null_count() or (
            legacy_archive is None and result["report_rows"].null_count()
        ):
            raise ValueError("Missing historical context or neural forecasts")
        return result, columns

    march, context_columns = read(cohort.APRIL_START)
    april, _ = read(cohort.MAY_START)
    if full_march:
        fit, validation = march, april
        window = {
            "stacking_train": "March 2–31, 2026",
            "threshold_and_model_selection": "April 2–30, 2026",
            "eligible_rows": april.height,
            "positives": int(april["y"].sum()),
        }
    else:
        fit = march.filter(pl.col("date") < FIT_END)
        validation = march.filter(pl.col("date") >= FIT_END)
        window = {
            "stacking_train": "March 2–21, 2026",
            "threshold_and_model_selection": "March 22–31, 2026",
            "development_replay": "April 2–30, 2026",
            "calibration_rows": len(validation),
            "calibration_positives": validation["y"].sum(),
        }
    report = {}
    for name, dropped in [("control", context_columns), (candidate, [])]:
        fitted = cohort.select_model(
            name, fit.drop(*dropped), validation.drop(*dropped), 3
        )
        if full_march:
            report[name] = fitted[0]
        else:
            replay = cohort.test_report(april.drop(*dropped), fitted)
            replay.pop("by_target_date")
            report[name] = replay
    metrics = {
        "task": "National Track 1A next-day glut onset",
        **window,
        f"{candidate}_columns": context_columns,
        "models": report,
        "fresh_test": None,
    }
    if legacy_archive is not None:
        with legacy_archive.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        first, last = (
            history.select(
                pl.col("day").min().alias("first"), pl.col("day").max().alias("last")
            )
            .collect()
            .row(0)
        )
        metrics["legacy_archive"] = {
            "input_sha256": digest,
            "first_date": first.isoformat(),
            "last_date": last.isoformat(),
            "april_rows_with_monthly_baseline": april["season_rows"].count(),
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-archive", type=Path)
    parser.add_argument(
        "--full-march",
        action="store_true",
        help="Train on all of March and select on April",
    )
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            run(args.work_dir, args.legacy_archive, args.full_march),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
