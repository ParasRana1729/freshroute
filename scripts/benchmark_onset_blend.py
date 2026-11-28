"""Select a blend of two tree learners on March and replay it across April."""

import argparse
import json
from pathlib import Path

import polars as pl
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_fresh as fresh
from scripts import onset_legacy_season as legacy
from scripts.benchmark_onset_reporting_regime import FIT_END
from scripts.onset_gate_thresholds import alert_thresholds, choose_gate_thresholds
from scripts.train_onset_f1 import f1_metrics


def run(
    directory, benchmark, seasonal=False, full_march=False, market_categories=False
):
    categories = (
        ["state", "market", "commodity", "variety_id", "grade_id"]
        if market_categories
        else []
    )

    def read(end):
        frame = fresh.join_heads(
            pl.read_parquet(directory / f"incumbent_{end}.parquet"),
            pl.read_parquet(directory / f"neural_{end}.parquet"),
        )

        if categories:
            # These columns describe the feature-day row. Do not read any outcome columns.
            metadata = pl.scan_parquet(directory / "pairs.parquet").select(
                *cohort.IDENTITY, *categories
            )
            frame = (
                frame.lazy()
                .join(
                    metadata,
                    on=cohort.IDENTITY,
                    how="left",
                    validate="1:1",
                    maintain_order="left",
                )
                .collect()
            )
            if any(frame[key].null_count() for key in categories):
                raise ValueError("Missing feature-day market category")
        if seasonal:
            design, _ = legacy.add_prior_year_profiles(
                frame.lazy(),
                pl.scan_parquet(directory / "market_keys.parquet"),
                pl.scan_parquet(directory / "legacy_season.parquet"),
            )
            return design.collect()
        return frame

    march = read(cohort.APRIL_START)
    april = read(cohort.MAY_START)
    if full_march:
        fit, calibration = march, april
    else:
        fit = march.filter(pl.col("date") < FIT_END)
        calibration = march.filter(pl.col("date") >= FIT_END)
    features = [c for c in fit.columns if c not in ("date", "y", *cohort.IDENTITY)]
    numeric = [name for name in features if name not in categories]
    x = fit.select(features).to_pandas()
    y = fit["y"].to_numpy()
    published = json.loads(benchmark.read_text())["models"][
        "prior_year_season" if seasonal else "control"
    ]
    fixed = published if full_march else published["selected"]
    light = LGBMClassifier(
        **{
            **cohort.stack.default_params(3),
            "num_leaves": fixed["num_leaves"],
            "n_estimators": 180,
            "min_child_samples": 250,
        }
    ).fit(x[numeric], y, categorical_feature=["rule_state", "weekday"])
    cat = CatBoostClassifier(
        iterations=360,
        depth=6,
        learning_rate=0.06,
        random_seed=124,
        thread_count=3,
        verbose=False,
        allow_writing_files=False,
    ).fit(x, y, cat_features=categories)

    def scores(frame):
        values = frame.select(features).to_pandas()
        light_scores = light.predict_proba(
            values[numeric], num_iteration=fixed["trees"]
        )[:, 1]
        return light_scores, {
            trees: cat.predict_proba(values, ntree_end=trees, thread_count=3)[:, 1]
            for trees in (120, 240, 360)
        }

    light_cal, cat_cal = scores(calibration)
    candidates = []
    for trees in cat_cal:
        for share in (0.25, 0.5, 0.75, 1.0):
            score = (1 - share) * light_cal + share * cat_cal[trees]
            cuts, f1 = choose_gate_thresholds(
                calibration["y"].to_numpy(), score, calibration["rule_state"].to_numpy()
            )
            candidates.append(dict(trees=trees, share=share, cuts=cuts, f1=f1))
    candidate = max(candidates, key=lambda x: x["f1"])

    control, alternative = (light_cal, cat_cal) if full_march else scores(april)
    score = (1 - candidate["share"]) * control + candidate["share"] * alternative[
        candidate["trees"]
    ]
    results = {}
    for name, values, cuts in [
        ("control", control, fixed["gate_thresholds"]),
        ("blend", score, candidate["cuts"]),
    ]:
        cutoff = alert_thresholds(april["rule_state"].to_numpy(), cuts)
        labels = april["y"].to_numpy()
        results[name] = f1_metrics(labels, values, cutoff)
        results[name]["pr_auc"] = float(average_precision_score(labels, values))
    if (
        fixed["mode"] != "gate"
        or abs(results["control"]["f1"] - published["f1"]) > 1e-12
    ):
        raise ValueError(
            "The April comparison failed to reproduce its published matched control"
        )
    return {
        "task": "National Track 1A next-day glut onset",
        "stack_training": "March 2–31, 2026" if full_march else "March 2–21, 2026",
        "selection": "April 2–30, 2026" if full_march else "March 22–31, 2026",
        "development_replay": "April 2–30, 2026",
        "selected_blend": candidate,
        "selection_control_f1": fixed["f1"],
        "selection_prefers_blend": candidate["f1"] > fixed["f1"],
        "april_results": results,
        **({"catboost_categories": categories} if categories else {}),
        "fresh_test": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seasonal",
        action="store_true",
        help="Use prior-year profiles built by the seasonal benchmark",
    )
    parser.add_argument(
        "--full-march",
        action="store_true",
        help="Train on all March dates and select settings on April",
    )
    parser.add_argument(
        "--market-categories",
        action="store_true",
        help="Include the day-of-report market and commodity categories in CatBoost",
    )
    args = parser.parse_args()
    output = run(
        args.work_dir,
        args.benchmark,
        args.seasonal,
        args.full_march,
        args.market_categories,
    )
    args.output.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n")
    print(output["april_results"])
