"""Pre-month directed market links for next-day same-crop price and volume shocks."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from scripts.onset_yard_activity import CROP, KEY, YARD

ID = "market_index"
CHANNELS = ["arrival", "price"]


def shocks(reports):
    levels = reports.group_by(*CROP, "d").agg(
        pl.col("arrival").cast(pl.Float64).sum().log1p(),
        pl.col("modal_price").cast(pl.Float64).median().log1p().alias("price"),
    )
    prev = levels.select(
        *CROP,
        (pl.col("d") + 7).alias("d"),
        *[pl.col(c).alias("old_" + c) for c in CHANNELS],
    )
    diffs = levels.join(prev, on=KEY, how="left", validate="1:1").with_columns(
        [(pl.col(c) - pl.col("old_" + c)).alias(c) for c in CHANNELS]
    )
    return diffs.select(
        *KEY,
        *[
            (pl.col(c) - pl.col(c).median().over(["commodity_name", "d"])).alias(c)
            for c in CHANNELS
        ],
    )


def edges(history, sources, rng):
    # Rows are calendar days. Columns are markets. Each pair gets its own
    # means and variances over jointly reported source-t and destination-t+1.
    x, y = history[:-1, sources], history[1:]
    mx, my = np.isfinite(x).astype(float), np.isfinite(y).astype(float)
    x, y = np.nan_to_num(x), np.nan_to_num(y)
    n = mx.T @ my
    safe = np.maximum(1, n)
    sx, sy = x.T @ my, mx.T @ y
    vx = np.maximum(0, (x * x).T @ my - sx * sx / safe)
    vy = np.maximum(0, mx.T @ (y * y) - sy * sy / safe)
    scale = np.sqrt(vx * vy)
    corr = np.divide(
        x.T @ y - sx * sy / safe, scale, out=np.zeros_like(n), where=scale > 1e-9
    )
    score = corr * n / (n + 30)
    valid = (n >= 30) & (scale > 1e-9)
    valid[np.arange(len(sources)), sources] = False
    learned, shuffled, weights = [], [], []
    for j in range(y.shape[1]):
        pool = np.flatnonzero(valid[:, j])
        order = pool[np.argsort(-abs(score[pool, j]), kind="stable")[:4]]
        # Same candidate pool, edge count and signed weights for the control.
        null = rng.choice(pool, len(order), replace=False)
        learned.append(sources[order])
        shuffled.append(sources[null])
        weights.append(score[order, j])
    return learned, shuffled, weights


def fold(frame, start, stop):
    train = frame.filter(pl.col("d") < start)
    cohort = frame.filter(pl.col("d").is_between(start, stop - 1))
    markets = train.select(YARD).unique().sort(YARD).with_row_index(ID)
    if train.is_empty() or cohort.is_empty():
        return None
    earliest = train["d"].min()
    known = frame.filter(pl.col("d") < stop).join(markets, on=YARD, validate="m:1")
    days, market = known["d"].to_numpy() - earliest, known[ID].to_numpy()
    row = cohort.join(
        markets, on=YARD, how="left", validate="m:1", maintain_order="left"
    )[ID]
    ok = row.is_not_null().to_numpy()
    pieces = []
    rng = np.random.default_rng(1459)
    for c in CHANNELS:
        mat = np.full((stop - earliest, markets.height), np.nan)
        mat[days, market] = known[c].to_numpy()
        history = mat[: start - earliest]
        counts = np.isfinite(history).sum(axis=0)
        sources = np.argsort(-counts, kind="stable")[:128]
        sources = sources[counts[sources] >= 30]
        real, null, weights = edges(history, sources, rng)
        for kind, links in [("learned", real), ("shuffled", null)]:
            prediction = np.full((stop - start, markets.height), np.nan)
            for j, (idx, w) in enumerate(zip(links, weights)):
                if not len(idx):
                    continue
                x = mat[start - earliest :, idx]
                denom = np.isfinite(x) @ abs(w)
                prediction[:, j] = np.divide(
                    np.nan_to_num(x) @ w,
                    denom,
                    out=np.full(stop - start, np.nan),
                    where=denom > 0,
                )
            out = np.full(cohort.height, np.nan, dtype=np.float32)
            out[ok] = prediction[
                cohort["d"].to_numpy()[ok] - start, row.fill_null(0).to_numpy()[ok]
            ]
            pieces.append(pl.Series(f"link_{kind}_{c}", out).fill_nan(None))
    return cohort.select(KEY).with_columns(pieces)


def build(reports):
    import datetime

    boundaries = [
        (datetime.date(2026, m, 1) - datetime.date(1970, 1, 1)).days
        for m in (2, 3, 4, 5)
    ]
    rows = shocks(reports).sort(KEY)
    out = []
    for crop in rows.partition_by("commodity_name"):
        for a, b in zip(boundaries, boundaries[1:]):
            part = fold(crop, a, b)
            if part is not None:
                out.append(part)
    return pl.concat(out).sort(KEY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = (
        pl.scan_parquet(args.work_dir / "cleaned.parquet")
        .filter(pl.col("date") < pl.date(2026, 5, 1))
        .with_columns(pl.col("date").cast(pl.Int32).alias("d"))
    )
    build(reports.collect()).write_parquet(args.output)
