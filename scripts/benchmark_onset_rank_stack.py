"""Compare state-day ranking loss with binary classification on identical onset rows."""

import argparse
import json
from pathlib import Path

from lightgbm import LGBMRanker
import polars as pl
from sklearn.metrics import average_precision_score

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_fresh as fresh
from scripts import benchmark_onset_neural_stack as neural


def compare(directory, published):
    train, valid = [
        fresh.join_heads(
            pl.read_parquet(directory / f"incumbent_{end}.parquet"),
            pl.read_parquet(directory / f"neural_{end}.parquet"),
        )
        for _, end in neural.WINDOWS
    ]
    features = [
        name for name in train.columns if name not in {"date", "y", *cohort.IDENTITY}
    ]
    states = (
        pl.scan_parquet(directory / "peer_history.parquet")
        .select(*cohort.IDENTITY, "state")
        .collect()
    )
    train = train.join(states, on=cohort.IDENTITY, how="left", validate="1:1")
    if train["state"].null_count():
        raise ValueError("Every training row needs a state for its query group")
    # The ranker has a maximum group size of 10,000. States define stable
    # groups within each date without partitioning the inference population.
    train = train.sort("date", "state", *cohort.IDENTITY)
    groups = (
        train.group_by("date", "state", maintain_order=True).len()["len"].to_numpy()
    )
    train_x = train.select(features).to_pandas()
    valid_x = valid.select(features).to_pandas()
    labels = valid["y"].to_numpy()
    gates = valid["rule_state"].to_numpy()
    control = json.loads(published.read_text())["validation_results"][fresh.CANDIDATE]

    trials = []
    for truncation_level in (40, 120):
        options = {
            **cohort.stack.default_params(3),
            "objective": "lambdarank",
            "lambdarank_truncation_level": truncation_level,
            "num_leaves": 32,
            "n_estimators": 120,
            "min_child_samples": 250,
        }
        ranker = LGBMRanker(**options).fit(
            train_x,
            train["y"].to_numpy(),
            group=groups,
            categorical_feature=["rule_state", "weekday"],
        )
        for trees in (40, 80, 120):
            scores = ranker.predict(valid_x, num_iteration=trees)
            cuts, f1 = cohort.choose_gate_thresholds(labels, scores, gates)
            trials.append(
                {
                    "lambdarank_truncation_level": truncation_level,
                    "trees": trees,
                    "f1": f1,
                    "pr_auc": float(average_precision_score(labels, scores)),
                    "gate_thresholds": cuts,
                }
            )
    selected = max(trials, key=cohort.validation_order)
    return {
        "task": "National Track 1A next-day glut onset",
        "objective": "LambdaRank grouped by state and target date during training",
        "stack_training": "March 2–31, 2026",
        "validation_and_threshold_selection": "April 2–30, 2026",
        "eligible_rows": len(valid),
        "positives": int(labels.sum()),
        "control": control,
        "candidate": selected,
        "trials": trials,
        "fresh_test": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = compare(args.work_dir, args.benchmark)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"State-day ranker April validation F1 {results['candidate']['f1']:.4%}")


if __name__ == "__main__":
    main()
