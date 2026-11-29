"""Aggregate pre-issued morning rain at other reporting markets for the same crop."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from scripts import onset_issued_weather as weather
from scripts import onset_legacy_season as legacy

KEYS = legacy.MARKET
BIN = ["iy", "ix"]
VALUES = ["weather_peer_rain_mean", "weather_peer_rain_max", "weather_peer_wet_share"]


def nearby(cells):
    # Each distinct 0.25-degree cell contributes once. Use great-circle distances.
    lat, lon = np.radians(cells.select(pl.col("iy") / 4, pl.col("ix") / 4).to_numpy().T)
    xyz = np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )
    pair = cKDTree(xyz).query_pairs(2 * np.sin(150 / (2 * 6371)), output_type="ndarray")
    pair = pair[
        np.linalg.norm(xyz[pair[:, 0]] - xyz[pair[:, 1]], axis=1)
        >= 2 * np.sin(30 / (2 * 6371))
    ]
    i, j = np.vstack((pair, pair[:, ::-1])).T
    return pl.concat(
        [cells[i], cells[j].rename({k: "peer_" + k for k in BIN})], how="horizontal"
    )


def build(cleaned, forecast, output):
    raw = pl.scan_parquet(cleaned)
    locations = weather.locations(raw).lazy()
    past = (
        raw.filter(pl.col("date") <= weather.LAST)
        .with_columns(*legacy.normalized_names())
        .group_by(*KEYS, "date")
        .agg(pl.col("arrival").cast(pl.Float64).sum())
        .sort(*KEYS, "date")
        .with_columns(
            weight=pl.col("arrival")
            .rolling_sum_by("date", window_size="28d", closed="left")
            .over(KEYS)
        )
        .filter(pl.col("date") >= weather.FIRST)
        .with_columns(pl.col("date").cast(pl.Int32).alias("d"))
        .join(locations, on=[*weather.PLACE, "d"], how="left", validate="m:1")
        .join(
            pl.scan_parquet(forecast).select(
                *weather.PLACE, "d", "weather_morning_rain"
            ),
            on=[*weather.PLACE, "d"],
            how="left",
            validate="m:1",
        )
        .with_columns(
            *[
                (pl.col(c) * 4).round().cast(pl.Int16).alias(b)
                for c, b in zip(("latitude", "longitude"), BIN)
            ]
        )
        .select(
            *KEYS,
            "d",
            *BIN,
            "weight",
            "weather_market_coordinates",
            "weather_morning_rain"
        )
        .collect()
    )
    cells = past.select(BIN).drop_nulls().unique().sort(BIN)
    links = nearby(cells)
    blocks = []
    for day in past.partition_by("d"):
        peers = (
            day.filter(
                pl.col("weather_market_coordinates"),
                pl.col("weight") > 0,
                pl.col("weather_morning_rain").is_not_null(),
            )
            .group_by("commodity_name", *BIN)
            .agg(pl.col("weight").sum(), pl.col("weather_morning_rain").first())
            .rename({k: "peer_" + k for k in BIN})
        )
        rain = pl.col("weather_morning_rain")
        w = pl.col("weight")
        stats = (
            peers.join(links, on=["peer_" + k for k in BIN])
            .group_by("commodity_name", *BIN)
            .agg(
                pl.len().alias("weather_peer_cells"),
                ((w * rain).sum() / w.sum()).alias(VALUES[0]),
                rain.max().alias(VALUES[1]),
                ((w * (rain >= 5)).sum() / w.sum()).alias(VALUES[2]),
            )
        )
        blocks.append(
            day.join(
                stats, on=["commodity_name", *BIN], how="left", validate="m:1"
            ).select(*KEYS, "d", pl.col("weather_peer_cells").fill_null(0), *VALUES)
        )
    pl.concat(blocks).sort("d", *KEYS).write_parquet(output)


def attach(frame, directory, path, count_only):
    from scripts.benchmark_onset_cohort import IDENTITY

    keys = (
        pl.scan_parquet(directory / "market_keys.parquet")
        .select(*IDENTITY, *KEYS)
        .with_columns(*legacy.normalized_names())
    )
    values = pl.scan_parquet(path)
    if count_only:
        values = values.drop(*VALUES)
    return (
        frame.lazy()
        .join(keys, on=IDENTITY, how="left", maintain_order="left", validate="1:1")
        .join(
            values, on=[*KEYS, "d"], how="left", maintain_order="left", validate="m:1"
        )
        .drop(*KEYS)
        .collect()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cleaned", "weather", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    build(args.cleaned, args.weather, args.output)
