"""Attach prior-issued vegetation composites to markets in the six pilot cells."""

import argparse
from datetime import date
import json
from pathlib import Path

import polars as pl

from scripts.onset_cropland_pilot import SITES
from scripts.onset_issued_weather import locations, PLACE


def timeline(source):
    blocks = []
    for state, payload in source.items():
        rows = sorted(payload["records"], key=lambda r: r["granule"])
        for day in pl.date_range(date(2026, 2, 1), date(2026, 4, 29), eager=True):
            seen = [r for r in rows if r["available"][:10] <= day.isoformat()]
            if len(seen) < 2:
                continue
            previous, current = seen[-2:]
            if current["ndvi"] is None or previous["ndvi"] is None:
                continue
            lat, lon = SITES[state]
            blocks.append(
                dict(
                    state_name=state,
                    lat=lat,
                    lon=lon,
                    d=(day - date(1970, 1, 1)).days,
                    vegetation_site=list(SITES).index(state),
                    vegetation_good_fraction=current["good"] / current["pixels"],
                    vegetation_age=(
                        day - date.fromisoformat(current["available"][:10])
                    ).days,
                    vegetation_level=current["ndvi"],
                    vegetation_change=current["ndvi"] - previous["ndvi"],
                )
            )
    return pl.DataFrame(blocks)


def build(cleaned, source):
    sites = timeline(source)
    market = locations(pl.scan_parquet(cleaned)).filter(
        pl.col("weather_market_coordinates")
    )
    market = market.with_columns(
        (pl.col("latitude") * 4).round().cast(pl.Int64).alias("lat"),
        (pl.col("longitude") * 4).round().cast(pl.Int64).alias("lon"),
        pl.col("d").cast(pl.Int64),
    )
    return (
        market.join(sites, on=["state_name", "lat", "lon", "d"], validate="m:1")
        .select(
            *PLACE, pl.col("d").cast(pl.Int32), pl.selectors.starts_with("vegetation_")
        )
        .sort(*PLACE, "d")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cleaned", "sources", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    build(args.cleaned, json.loads(args.sources.read_text())).write_parquet(args.output)
