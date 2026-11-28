"""Forecast whether local changes, peer changes, or their combination trigger onset."""

import argparse
from pathlib import Path

from lightgbm import LGBMClassifier
import numpy as np
import polars as pl

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_neural_stack as neural
from scripts.diagnose_onset_mechanism import resolved_components


def build(directory, cleaned, destination):
    _, source = cohort.open_sources(directory)
    features = cohort.feature_columns(source)
    keys = cohort.IDENTITY
    last_training_day = cohort.APRIL_START
    eligible = (
        source.filter(
            pl.col("date") < last_training_day,
            pl.col("surplus") == 0,
            pl.col("d") % 3 == 0,
        )
        .select(*keys, "y")
        .collect()
    )
    labels = resolved_components(eligible, cleaned, last_training_day).drop("y")
    destination.mkdir(exist_ok=True, parents=True)
    for start, end in neural.WINDOWS:
        # A transition issued on feature day t resolves on t+1.
        train = (
            source.filter(
                pl.col("date") < start, pl.col("surplus") == 0, pl.col("d") % 3 == 0
            )
            .select(*keys, *features)
            .join(labels.lazy(), on=keys, how="left", validate="1:1")
            .sort("d", *cohort.prep.INT_KEYS)
            .collect()
        )
        forecast = (
            source.filter(
                pl.col("date") > start, pl.col("date") < end, pl.col("surplus") == 0
            )
            .select(*keys, *features)
            .sort("d", *cohort.prep.INT_KEYS)
            .collect()
        )
        x = train.select(features).to_pandas()
        prediction = forecast.select(features).to_pandas()
        heads = []
        for name in ("local", "peers", "interaction"):
            label = train["y_" + name]
            if label.null_count():
                raise ValueError("Missing resolved auxiliary outcome in training")
            model = LGBMClassifier(**cohort.stack.default_params(3))
            model.fit(x, label.to_numpy(), categorical_feature=cohort.stack.CATEGORIES)
            prob = model.predict_proba(prediction)[:, 1].astype(np.float32)
            heads.append(pl.Series("component_" + name, prob))
        forecast.select(keys).with_columns(heads).write_parquet(
            destination / f"components_{end}.parquet"
        )
        print("Completed component forecasts", end, forecast.height, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cleaned-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.work_dir, args.cleaned_source, args.output_dir)
