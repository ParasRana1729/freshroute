"""Forecast the joint distribution of next-day rank movements before each stack month.

Run --month 2 using the January-clipped February work directory, then months
3 and 4 using the canonical March/April work directory. Use one --output-dir
for all folds. Pass it to the March-selected seasonal blend via --movement-dir.
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

EDGES = [-0.12, -0.025, 0.025, 0.12]
WIDTH = len(EDGES) + 1
OUTPUT = ["movement_joint", "movement_arrival", "movement_price"]


def cells(motion):
    a, p = np.searchsorted(EDGES, motion.T, side="right")
    return a * WIDTH + p


class CrossingTable:
    """Empirical two-dimensional survival function for one joint movement cell."""

    def __init__(self, samples):
        self.arrival, ai = np.unique(samples[:, 0], return_inverse=True)
        self.price, pi = np.unique(samples[:, 1], return_inverse=True)
        counts = np.zeros((len(self.arrival) + 1, len(self.price) + 1), dtype=float)
        np.add.at(counts, (ai, pi), 1)
        self.probs = counts[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1] / len(samples)

    def crossings(self, a, p):
        i = self.arrival.searchsorted(a)
        j = self.price.searchsorted(p)
        return self.probs[i, j], self.probs[i, 0], self.probs[0, j]


def build(directory, out, first, last):
    from sklearn.neural_network import MLPClassifier
    from scripts import benchmark_onset_cohort as cohort
    from scripts.benchmark_onset_multitask import numeric_encoder

    _, source = cohort.open_sources(directory)
    names = cohort.feature_columns(source)
    normal = source.filter(pl.col("surplus") == 0)
    # Sampling is independent of future outcomes, preserving the natural distribution.
    train = (
        normal.filter(
            pl.col("date") < first, pl.struct("entity", "d").hash(seed=174) % 4 == 0
        )
        .sort("d", *cohort.prep.INT_KEYS)
        .select(*names, "y_arr_rank", "y_price_rank")
        .collect()
        .to_pandas()
    )
    # Orient the two changes towards high arrivals and low prices, respectively.
    motion = np.column_stack(
        (
            train["y_arr_rank"].astype(float) - train["p_arr"].astype(float),
            train["p_price"].astype(float) - train["y_price_rank"].astype(float),
        )
    )
    labels = cells(motion)
    rng = np.random.default_rng(174)
    tables = {}
    for k in np.unique(labels):
        rows = np.flatnonzero(labels == k)
        tables[k] = CrossingTable(
            motion[rng.choice(rows, min(512, len(rows)), replace=False)]
        )
    encode = numeric_encoder(train, names)
    x = encode(train)
    model = MLPClassifier(
        hidden_layer_sizes=(96, 48),
        batch_size=1024,
        alpha=0.02,
        learning_rate_init=0.001,
        random_state=174,
        shuffle=False,
    )
    for _ in range(8):
        order = rng.permutation(len(x))
        for batch in np.array_split(order, max(1, len(order) // 16384)):
            model.partial_fit(x[batch], labels[batch], classes=np.arange(WIDTH**2))
    del x, train
    forecast = (
        normal.filter(pl.col("date") > first, pl.col("date") < last)
        .select(*cohort.IDENTITY, *names)
        .sort("d", "entity")
        .collect()
    )
    cut = cohort.prep.bf.load_config()["surplus_cs"]
    outputs = []
    for block in forecast.iter_slices(16384):
        probs = model.predict_proba(encode(block.select(names).to_pandas()))
        allowed = list(tables)
        probs = probs[:, allowed]
        probs /= probs.sum(axis=1, keepdims=True)
        a = float(np.float32(cut["arrival_pct_min"])) - block[
            "p_arr"
        ].to_numpy().astype(float)
        p = block["p_price"].to_numpy().astype(float) - float(
            np.float32(cut["price_pct_max"])
        )
        total = np.zeros((block.height, 3))
        for i, k in enumerate(allowed):
            total += probs[:, i, None] * np.column_stack(tables[k].crossings(a, p))
        outputs.append(total.astype(np.float32))
    scores = np.concatenate(outputs)
    out.mkdir(parents=True, exist_ok=True)
    forecast.select(*cohort.IDENTITY).with_columns(
        [pl.Series(c, scores[:, i]) for i, c in enumerate(OUTPUT)]
    ).write_parquet(out / f"movement_{last}.parquet")
    print(first, last, len(labels), forecast.height, len(tables), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--month", type=int, choices=[2, 3, 4], required=True)
    args = parser.parse_args()
    ends = [date(2026, 1, 31), date(2026, 2, 28), date(2026, 3, 31), date(2026, 4, 30)]
    build(args.work_dir, args.output_dir, ends[args.month - 2], ends[args.month - 1])
