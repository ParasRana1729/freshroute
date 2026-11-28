"""Evaluate same-day neighboring-market context for the national onset stack."""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_fresh as fresh
from scripts import benchmark_onset_neural_stack as neural

MARKET = ["d", "commodity", "state", "market"]
LOCATION = ["d", "state_name", "market_center_name"]
MEASURES = ["log_arrival", "log_price", "p_arr", "p_price", "surplus"]
EARTH_RADIUS_KM = 6371
MAX_PEERS = 8
RADIUS_KM = 125


def neighborhood(features, coordinates):
    """Compute weighted peer features from active markets in a single crop-day."""
    rows = len(features)
    if rows < 2:
        return (
            np.zeros(rows, dtype=np.int8),
            np.full(rows, np.nan),
            np.full_like(features, np.nan),
        )

    lat, lon = np.radians(coordinates).T
    points = np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )
    chord, indices = cKDTree(points).query(points, k=min(MAX_PEERS + 1, rows))
    position = np.arange(rows)[:, None]
    km = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1))
    usable = (indices != position) & (km <= RADIUS_KM)
    # Tied coordinates can leave the market itself outside the query results.
    # Keep no more than eight distinct other markets regardless.
    usable &= np.cumsum(usable, axis=1) <= MAX_PEERS
    weights = np.where(usable, 1 / (km + 25), 0.0)
    neighbor_values = features[indices]
    valid = np.isfinite(neighbor_values)
    den = (weights[:, :, None] * valid).sum(axis=1)
    num = (weights[:, :, None] * np.where(valid, neighbor_values, 0)).sum(axis=1)
    means = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    counts = usable.sum(axis=1).astype(np.int8)
    nearest = np.where(counts > 0, np.where(usable, km, np.inf).min(axis=1), np.nan)
    return counts, nearest, means


def daily_markets(directory, cleaned_path):
    first_day = (cohort.MARCH_START - date(1970, 1, 1)).days
    last_day = (cohort.MAY_START - date(1970, 1, 1)).days

    def in_window(source):
        return source.filter((pl.col("d") > first_day) & (pl.col("d") < last_day))

    locations = (
        in_window(
            pl.scan_parquet(cleaned_path)
            .select(
                pl.col("date").cast(pl.Int32).alias("d"),
                *LOCATION[1:],
                "latitude",
                "longitude",
            )
            .filter(
                pl.col("latitude").is_between(6, 38),
                pl.col("longitude").is_between(67, 98),
            )
        )
        .group_by(LOCATION)
        .agg(pl.col("latitude", "longitude").median())
    )
    names = in_window(pl.scan_parquet(directory / "market_keys.parquet")).select(
        *cohort.IDENTITY, *LOCATION[1:]
    )
    observations = in_window(
        pl.scan_parquet(directory / "peer_history.parquet")
    ).select(*MARKET, "entity", *MEASURES)
    return (
        observations.join(names, on=cohort.IDENTITY, how="left", validate="1:1")
        .join(locations, on=LOCATION, how="inner", validate="m:1")
        .group_by(MARKET)
        .agg(
            pl.col("latitude", "longitude").first(),
            pl.col(MEASURES).cast(pl.Float64).mean(),
        )
        .sort(MARKET)
        .collect()
    )


def build_context(markets):
    keys = markets.select(MARKET)
    values = markets.select(MEASURES).to_numpy()
    locations = markets.select("latitude", "longitude").to_numpy()
    counts = np.zeros(len(markets), dtype=np.int8)
    nearest = np.full(len(markets), np.nan)
    mean = np.full_like(values, np.nan)
    groups = keys.select("d", "commodity").to_numpy()
    bounds = np.r_[
        0, np.flatnonzero(np.any(groups[1:] != groups[:-1], axis=1)) + 1, len(markets)
    ]
    for first, last in zip(bounds[:-1], bounds[1:]):
        rows = slice(first, last)
        counts[rows], nearest[rows], mean[rows] = neighborhood(
            values[rows], locations[rows]
        )
    return keys.with_columns(
        pl.Series("nearby_market_count", counts),
        pl.Series("nearby_distance_km", nearest).fill_nan(None),
        *[
            pl.Series(f"nearby_{name}", mean[:, index].astype(np.float32)).fill_nan(
                None
            )
            for index, name in enumerate(MEASURES)
        ],
    )


def run(directory, cleaned_path, benchmark):
    markets = daily_markets(directory, cleaned_path)
    context = build_context(markets)
    reports = pl.scan_parquet(directory / "peer_history.parquet").select(
        *cohort.IDENTITY, "commodity", "state", "market", "log_arrival", "log_price"
    )
    inputs = []
    for _, end in neural.WINDOWS:
        control = fresh.join_heads(
            pl.read_parquet(directory / f"incumbent_{end}.parquet"),
            pl.read_parquet(directory / f"neural_{end}.parquet"),
        )
        features = (
            control.lazy()
            .join(
                reports,
                on=cohort.IDENTITY,
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            .join(
                context.lazy(),
                on=MARKET,
                how="left",
                validate="m:1",
                maintain_order="left",
            )
            .with_columns(
                (pl.col("log_arrival") - pl.col("nearby_log_arrival")).alias(
                    "nearby_arrival_gap"
                ),
                (pl.col("log_price") - pl.col("nearby_log_price")).alias(
                    "nearby_price_gap"
                ),
                (pl.col("p_arr") - pl.col("nearby_p_arr")).alias(
                    "nearby_arrival_rank_gap"
                ),
                (pl.col("p_price") - pl.col("nearby_p_price")).alias(
                    "nearby_price_rank_gap"
                ),
            )
            .drop("commodity", "state", "market", "log_arrival", "log_price")
            .collect()
        )
        if features.height != control.height or not features.select(
            cohort.IDENTITY
        ).equals(control.select(cohort.IDENTITY)):
            raise ValueError(
                "Spatial context changed the national evaluation population"
            )
        inputs.append(features)

    training, validation = inputs
    selected, _, _ = cohort.select_model("spatial_context", training, validation, 3)
    published = json.loads(benchmark.read_text())
    if (validation.height, int(validation["y"].sum())) != (
        published["eligible_rows"],
        published["positives"],
    ):
        raise ValueError("The published and current validation populations differ")
    return {
        "task": "National Track 1A next-day glut onset",
        "stack_training": "March 2–31, 2026",
        "validation_and_selection": "April 2–30, 2026",
        "eligible_rows": validation.height,
        "positives": int(validation["y"].sum()),
        "rows_with_nearby_market": validation.filter(
            pl.col("nearby_market_count") > 0
        ).height,
        "positives_with_nearby_market": int(
            validation.filter(pl.col("nearby_market_count") > 0)["y"].sum()
        ),
        "radius_km": RADIUS_KM,
        "max_peers": MAX_PEERS,
        "control": published["validation_results"][fresh.CANDIDATE],
        "candidate": selected,
        "fresh_test": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cleaned-source", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = run(args.work_dir, args.cleaned_source, args.benchmark)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(
        f"Spatial context April validation F1 {results['candidate']['f1']:.4%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
