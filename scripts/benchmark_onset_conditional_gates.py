"""Compare conditional gates and reporting-change mixtures against the neural onset stack."""

import argparse
import json
from pathlib import Path

from lightgbm import LGBMClassifier
import numpy as np
import polars as pl

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_neural_stack as neural


def conditional_forecasts(projected, start, end, incumbent):
    """Fit on resolved outcomes and return scores for every eligible normal row."""
    features = cohort.feature_columns(projected)
    normal = projected.filter(pl.col("surplus") == 0)
    training = cohort.read_frame(normal, features, start).to_pandas()
    cutoff = cohort.prep.bf.load_config()["surplus_cs"]
    arrival = training["y_arr_rank"].to_numpy() >= cutoff["arrival_pct_min"]
    price = training["y_price_rank"].to_numpy() <= cutoff["price_pct_max"]

    rows = cohort.read_frame(projected, features, end, start=start)
    marginals = rows.select(*cohort.IDENTITY).join(
        incumbent.select(*cohort.IDENTITY, "arrival", "price"),
        on=cohort.IDENTITY,
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    if marginals["arrival"].null_count() or marginals["price"].null_count():
        raise ValueError("Every prediction row needs both marginal gate scores")
    matrix = rows.select(features).to_pandas()
    options = {
        **cohort.stack.default_params(3),
        "num_leaves": 32,
        "min_child_samples": 160,
    }
    forecasts = {}
    for name, conditioned_on, label, marginal in [
        ("price_given_arrival", arrival, price, "arrival"),
        ("arrival_given_price", price, arrival, "price"),
    ]:
        model = LGBMClassifier(**options).fit(
            training.loc[conditioned_on, features],
            label[conditioned_on],
            categorical_feature=cohort.stack.CATEGORIES,
        )
        prob = model.predict_proba(matrix)[:, 1].astype(np.float32)
        forecasts[name] = prob
        forecasts[f"joint_via_{name}"] = prob * marginals[marginal].to_numpy()
    return rows.select(*cohort.IDENTITY).with_columns(
        [pl.Series(name, pred) for name, pred in forecasts.items()]
    )


def revision_forecasts(projected, start, end, _incumbent):
    """Estimate onset as a mixture over which reported values change."""
    features = cohort.feature_columns(projected)
    normal = projected.filter(pl.col("surplus") == 0)
    train = cohort.read_frame(normal, features, start).to_pandas()
    arrival_moves = train["y_arr_level"].to_numpy() != train["log_arrival"].to_numpy()
    price_moves = train["y_price_level"].to_numpy() != train["log_price"].to_numpy()
    state = arrival_moves.astype(np.int8) + 2 * price_moves
    rows = cohort.read_frame(normal, features, end, start=start)
    matrix = rows.select(features).to_pandas()
    options = {
        **cohort.stack.default_params(3),
        "num_leaves": 32,
        "min_child_samples": 160,
    }
    revision_model = LGBMClassifier(**options).fit(
        train[features], state, categorical_feature=cohort.stack.CATEGORIES
    )
    if list(revision_model.classes_) != [0, 1, 2, 3]:
        raise ValueError("Every reporting change pattern must occur in training")
    probabilities = revision_model.predict_proba(matrix)
    forecasts = {}
    joint = np.zeros(len(rows), dtype=np.float64)
    labels = train["y"].to_numpy()
    for group, name in enumerate(("neither", "arrival_only", "price_only", "both")):
        mask = state == group
        expert = LGBMClassifier(**options).fit(
            train.loc[mask, features],
            labels[mask],
            categorical_feature=cohort.stack.CATEGORIES,
        )
        prob = expert.predict_proba(matrix)[:, 1]
        contribution = probabilities[:, group] * prob
        forecasts[f"reported_change_{name}"] = probabilities[:, group]
        forecasts[f"onset_via_{name}"] = contribution
        joint += contribution
    return rows.select(*cohort.IDENTITY).with_columns(
        [pl.Series(name, pred.astype(np.float32)) for name, pred in forecasts.items()],
        pl.Series("mixture_onset", joint.astype(np.float32)),
    )


def run(directory, experiment):
    forecaster = {
        "conditional_gates": conditional_forecasts,
        "reporting_changes": revision_forecasts,
    }[experiment]
    _, projected = cohort.open_sources(directory)
    controls, candidates = [], []
    for start, end in neural.WINDOWS:
        ordinary = pl.read_parquet(directory / f"incumbent_{end}.parquet")
        scores = pl.read_parquet(directory / f"neural_{end}.parquet")
        control = ordinary.join(
            scores,
            on=cohort.IDENTITY,
            validate="1:1",
            how="left",
            maintain_order="left",
        )
        additional = forecaster(projected, start, end, ordinary)
        candidate = control.join(
            additional,
            on=cohort.IDENTITY,
            validate="1:1",
            how="left",
            maintain_order="left",
        )
        forecast_names = [
            name for name in additional.columns if name not in cohort.IDENTITY
        ]
        if any(
            candidate.select(pl.col("neural_joint", *forecast_names).null_count()).row(
                0
            )
        ):
            raise ValueError("Every eligible row needs forecasts from all methods")
        controls.append(control)
        candidates.append(candidate)
        print(f"Finished {experiment} forecasts through {end}", flush=True)

    results = {}
    for name, (train, valid) in [
        ("neural_control", controls),
        (experiment, candidates),
    ]:
        settings, _, _ = cohort.select_model(name, train, valid, 3)
        results[name] = settings
        print(f"{name} April validation F1 {settings['f1']:.4%}", flush=True)
    population = controls[-1]
    return {
        "task": "National Track 1A next-day glut onset",
        "stack_training": "March 2–31, 2026",
        "validation_and_selection": "April 2–30, 2026",
        "eligible_rows": population.height,
        "positives": population["y"].sum(),
        "source_availability": "Archived reports assumed available at day end",
        "validation_results": results,
        "fresh_test": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experiment",
        choices=["conditional_gates", "reporting_changes"],
        default="conditional_gates",
    )
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.work_dir, args.experiment), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
