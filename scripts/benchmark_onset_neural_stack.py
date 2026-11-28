"""Compare neural rank forecasts inside the incumbent stack on chronological validation."""

import argparse
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_multitask as neural

WINDOWS = [
    (cohort.MARCH_START, cohort.APRIL_START),
    (cohort.APRIL_START, cohort.MAY_START),
]


def incumbent(base, projected, start, end, directory, resume):
    # Each part is independent and may be expensive on a CPU-only host.
    # A fresh run regenerates all parts. Resume only within the same work dir.
    def cached(name, build):
        path = directory / f"{name}_{end}.parquet"
        if resume and path.exists():
            return pl.read_parquet(path)
        frame = build()
        tmp = path.with_suffix(".partial")
        frame.write_parquet(tmp, compression="zstd")
        tmp.replace(path)
        print(name, "heads complete", end, flush=True)
        return frame

    baseline = cached(
        "base",
        lambda: cohort.score_window(base, start, end, projected=False, threads=3),
    )
    rich = cached(
        "projected",
        lambda: cohort.score_window(projected, start, end, projected=True, threads=3),
    )

    def cat_forecasts():
        cat = cohort.fit_catboost(projected, start, 3)
        return cohort.forecast_catboost(projected, cat, start, end)

    scored = cached("cat", cat_forecasts)
    return cohort.design("cohort+ensemble+catboost", baseline, rich, scored)


def rank_forecasts(projected, start, end, *, training_end=None, calibrate_epochs=False):
    training_end = start if training_end is None else training_end
    names = cohort.feature_columns(projected)
    normal = projected.filter(pl.col("surplus") == 0)
    train = (
        normal.filter(
            pl.col("date") < training_end,
            (pl.col("y") == 1) | (pl.struct("entity", "d").hash(seed=31) % 4 == 0),
        )
        .sort("d", *cohort.prep.INT_KEYS)
        .select("date", *names, "y", "y_arr_rank", "y_price_rank")
        .collect()
        .to_pandas()
    )
    dates = train.pop("date")
    epochs = 10
    if calibrate_epochs:
        # Choose the extra fold's checkpoint using outcomes resolved before February.
        validation = dates.dt.date >= training_end - timedelta(days=7)
        fit = train.loc[~validation].copy()
        targets = neural.rank_targets(fit)
        encode_fold = neural.numeric_encoder(fit, names)
        validation_x = encode_fold(train.loc[validation, names])
        best = -1.0
        for epoch, net in neural.train_epochs(encode_fold(fit), targets, 12):
            score = average_precision_score(
                train.loc[validation, "y"], net.predict_proba(validation_x)[:, 0]
            )
            if score > best:
                epochs, best = epoch, score
        print("Prior-week checkpoint selection:", epochs, flush=True)
    labels = neural.rank_targets(train)
    encode = neural.numeric_encoder(train, names)
    x = encode(train)
    del train
    # Existing folds retain the published ten-epoch checkpoint by default.
    for _, net in neural.train_epochs(x, labels, epochs):
        pass
    del x
    forecast = (
        normal.filter(pl.col("date") > start, pl.col("date") < end)
        .select(*cohort.IDENTITY, *names)
        .collect()
    )
    pred = net.predict_proba(encode(forecast.select(names).to_pandas()))
    outputs = [
        "joint",
        "arr50",
        "arr70",
        "arr85",
        "price15",
        "price30",
        "price50",
        "joint60_40",
        "joint80_20",
    ]
    return forecast.select(*cohort.IDENTITY).with_columns(
        [
            pl.Series("neural_" + label, pred[:, i].astype(np.float32))
            for i, label in enumerate(outputs)
        ]
    )


def compare(directory, output):
    fit_frames, eval_frames = [], []
    for (start, end), frames in zip(WINDOWS, [fit_frames, eval_frames]):
        control = pl.read_parquet(directory / f"incumbent_{end}.parquet")
        heads = pl.read_parquet(directory / f"neural_{end}.parquet")
        joined = control.join(
            heads, on=cohort.IDENTITY, how="left", validate="1:1", maintain_order="left"
        )
        if joined["neural_joint"].null_count():
            raise ValueError("Expected a neural score for every incumbent prediction")
        frames.extend([control, joined])
    results = {}
    for label, train, validation in zip(
        ["incumbent", "incumbent_plus_neural"], fit_frames, eval_frames
    ):
        result, _, _ = cohort.select_model(label, train, validation, 3)
        results[label] = result
        print(label, "April validation", result["f1"], flush=True)
    report = dict(
        task="National Track 1A next-day glut onset",
        stacking_train="March 2–31, 2026",
        validation="April 2–30, 2026",
        eligible_rows=eval_frames[0].height,
        positives=int(eval_frames[0]["y"].sum()),
        source_availability="Archived reports assumed available at day end",
        validation_results=results,
        fresh_test=None,
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--heads-only", action="store_true")
    parser.add_argument(
        "--reuse-heads",
        action="store_true",
        help="Reuse both sets of scores from this same work directory",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed component files from this exact source build",
    )
    args = parser.parse_args()
    if not args.heads_only and args.output is None:
        parser.error("--output is required for a comparison")
    base, projected = cohort.open_sources(args.work_dir)
    for start, end in WINDOWS:
        if args.reuse_heads:
            continue
        forecast = incumbent(base, projected, start, end, args.work_dir, args.resume)
        forecast.write_parquet(
            args.work_dir / f"incumbent_{end}.parquet", compression="zstd"
        )
        print("Saved incumbent out-of-sample scores through", end, flush=True)
        rank_forecasts(projected, start, end).write_parquet(
            args.work_dir / f"neural_{end}.parquet", compression="zstd"
        )
        print("Saved neural out-of-sample scores through", end, flush=True)
    if not args.heads_only:
        compare(args.work_dir, args.output)


if __name__ == "__main__":
    main()
