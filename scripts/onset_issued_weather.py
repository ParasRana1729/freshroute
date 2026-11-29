"""Read operational GFS forecasts published before the market reporting day closed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import requests
from urllib3.util.retry import Retry

from scripts import benchmark_onset_cohort as cohort
from scripts import onset_legacy_season as legacy

IST = timezone(timedelta(hours=5, minutes=30))
FIELDS = {
    "weather_morning_rain": ":APCP:surface:24-30 hour acc fcst:",
    "weather_morning_temp": ":TMP:2 m above ground:30 hour fcst:",
}
PLACE = ["state_name", "market_center_name"]
FIRST = date(2026, 2, 1)
LAST = date(2026, 4, 29)


def issued(response, day):
    stamp = parsedate_to_datetime(response.headers["Last-Modified"])
    cutoff = datetime.combine(day + timedelta(days=1), time.min, IST)
    if not datetime.combine(day, time.min, timezone.utc) <= stamp < cutoff:
        raise ValueError(
            f"Forecast for {day} lacks a pre-decision publication timestamp"
        )
    return stamp.isoformat()


def india_grid(raw, day):
    import eccodes as ec

    handle = ec.codes_new_from_message(raw)
    try:
        checks = {
            "dataDate": int(day.strftime("%Y%m%d")),
            "dataTime": 0,
            "endStep": 30,
            "gridType": "regular_ll",
            "Ni": 1440,
            "Nj": 721,
            "latitudeOfFirstGridPointInDegrees": 90,
            "longitudeOfFirstGridPointInDegrees": 0,
            "iDirectionIncrementInDegrees": 0.25,
            "jDirectionIncrementInDegrees": 0.25,
            "scanningMode": 0,
        }
        if any(ec.codes_get(handle, key) != value for key, value in checks.items()):
            raise ValueError(f"Unexpected GFS message for {day}")
        grid = ec.codes_get_values(handle).reshape(721, 1440)
        # Inclusive bounds 6–38 N, 67–99 E. Store the northern row first.
        return grid[208:337, 268:397].astype(np.float32)
    finally:
        ec.codes_release(handle)


def fetch_day(day, directory):
    stamp = day.strftime("%Y%m%d")
    base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{stamp}/00/atmos/gfs.t00z.pgrb2.0p25.f030"
    record = {"day": day.isoformat(), "url": base, "fields": {}}
    with requests.Session() as session:
        adapter = requests.adapters.HTTPAdapter(
            max_retries=Retry(
                total=5, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504)
            )
        )
        session.mount("https://", adapter)
        index = session.get(base + ".idx", timeout=30)
        index.raise_for_status()
        record["index_published"] = issued(index, day)
        lines = index.text.splitlines()
        grids = {}
        for name, pattern in FIELDS.items():
            (i,) = [i for i, line in enumerate(lines) if pattern in line]
            first, after = [int(line.split(":")[1]) for line in lines[i : i + 2]]
            res = session.get(
                base,
                headers={"Range": f"bytes={first}-{after-1}"},
                params={"field": name},
                timeout=45,
                stream=True,
            )
            with res:
                expected = f"bytes {first}-{after-1}/"
                if res.status_code != 206 or not res.headers.get(
                    "Content-Range", ""
                ).startswith(expected):
                    raise ValueError(
                        f"Bad GRIB range for {day} {name}: {res.status_code}"
                    )
                published = issued(res, day)
                raw = res.content
            if (
                len(raw) != after - first
                or not raw.startswith(b"GRIB")
                or not raw.endswith(b"7777")
            ):
                raise ValueError(f"Incomplete GRIB message for {day} {name}")
            record["fields"][name] = {
                "range": [first, after - 1],
                "published": published,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            grids[name] = india_grid(raw, day)
    np.savez_compressed(directory / f"{stamp}.npz", **grids)
    record["grid_sha256"] = hashlib.sha256(
        (directory / f"{stamp}.npz").read_bytes()
    ).hexdigest()
    (directory / f"{stamp}.json").write_text(json.dumps(record) + "\n")
    return record


def download(directory, manifest, first=FIRST, last=LAST):
    directory.mkdir(parents=True, exist_ok=True)
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]

    def one(day):
        path = directory / f"{day:%Y%m%d}.json"
        if path.exists() and path.with_suffix(".npz").exists():
            record = json.loads(path.read_text())
            if (
                record.get("grid_sha256")
                == hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest()
            ):
                return record
        return fetch_day(day, directory)

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(one, days))
    # The source manifest covers the original GRIB bytes, independent of local compression.
    manifest.write_text(
        json.dumps(
            [{k: v for k, v in item.items() if k != "grid_sha256"} for item in records],
            indent=2,
        )
        + "\n"
    )


def locations(cleaned):
    keys = [*PLACE, "d"]
    daily = (
        cleaned.filter(pl.col("date").is_between(FIRST, LAST))
        .with_columns(
            *legacy.normalized_names(), pl.col("date").cast(pl.Int32).alias("d")
        )
        .with_columns(
            valid=pl.col("latitude").is_between(6, 38)
            & pl.col("longitude").is_between(67, 99)
        )
    )
    known = [
        pl.col(c).filter(pl.col("valid")).median().alias(c)
        for c in ("latitude", "longitude")
    ]
    market = daily.group_by(keys).agg(*known, pl.col("district_name").sort().first())
    # Only reports dated the same day can supply a substitute location.
    district = (
        daily.filter(pl.col("district_name") != "UNKNOWN")
        .group_by("state_name", "district_name", "d")
        .agg(*known)
    )
    return (
        market.join(
            district,
            on=["state_name", "district_name", "d"],
            how="left",
            validate="m:1",
            suffix="_district",
        )
        .with_columns(
            weather_market_coordinates=pl.col("latitude").is_not_null(),
            **{c: pl.coalesce(c, c + "_district") for c in ("latitude", "longitude")},
        )
        .select(*keys, "latitude", "longitude", "weather_market_coordinates")
        .sort("d", *PLACE)
        .collect()
    )


def map_forecasts(directory, cleaned, output):
    loc = locations(pl.scan_parquet(cleaned))
    blocks = []
    for day_frame in loc.partition_by("d", maintain_order=True):
        day = day_frame["d"].cast(pl.Date)[0]
        lat = day_frame["latitude"].to_numpy()
        lon = day_frame["longitude"].to_numpy()
        ok = np.isfinite(lat) & np.isfinite(lon)
        iy = np.rint(4 * (38 - lat[ok])).astype(int)
        ix = np.rint(4 * (lon[ok] - 67)).astype(int)
        with np.load(directory / f"{day:%Y%m%d}.npz") as grids:
            columns = []
            for name in FIELDS:
                values = np.full(len(lat), np.nan, dtype=np.float32)
                values[ok] = grids[name][iy, ix]
                columns.append(pl.Series(name, values, nan_to_null=True))
        blocks.append(day_frame.drop("latitude", "longitude").with_columns(columns))
    pl.concat(blocks).write_parquet(output)


def attach(frame, directory, scores):
    keys = (
        pl.scan_parquet(directory / "market_keys.parquet")
        .select(*cohort.IDENTITY, *legacy.MARKET)
        .with_columns(*legacy.normalized_names())
        .drop("commodity_name")
    )
    return (
        frame.lazy()
        .join(
            keys, on=cohort.IDENTITY, how="left", validate="1:1", maintain_order="left"
        )
        .join(
            pl.scan_parquet(scores),
            on=[*PLACE, "d"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .drop(*PLACE)
        .collect()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("directory", "manifest", "cleaned", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--expected-manifest-sha256", help="Require the benchmark archive fingerprint"
    )
    args = parser.parse_args()
    download(args.directory, args.manifest)
    if (
        args.expected_manifest_sha256
        and hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        != args.expected_manifest_sha256
    ):
        raise ValueError("GFS archive fingerprint changed")
    map_forecasts(args.directory, args.cleaned, args.output)
