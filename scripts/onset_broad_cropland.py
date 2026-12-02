"""Sample agricultural land cover and prior-issued Terra observations around directly located yards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
import requests
import tifffile

from scripts.onset_issued_weather import PLACE, locations

BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
BANDS = ("250m_16_days_NDVI", "250m_16_days_pixel_reliability")


def geometry(coords):
    # Eight bearings on each of three rings, fixed independently of outcomes.
    bearings = np.tile(np.arange(8) * np.pi / 4, 3)
    radii = np.repeat([8, 16, 24], 8)
    lat, lon = coords[:, 0, None], coords[:, 1, None]
    return lat + radii * np.cos(bearings) / 111.195, lon + radii * np.sin(bearings) / (
        111.195 * np.cos(np.deg2rad(lat))
    )


def mask_tile(job):
    (south, west), cache = job
    name = f"ESA_WorldCover_10m_2021_v200_N{south:02}E{west:03}_Map.tif"
    path = cache / (name + ".prefix")
    meta = path.with_suffix(".json")
    if not (path.exists() and meta.exists()):
        for attempt in range(3):
            try:
                r = requests.get(
                    BASE + name, headers={"Range": "bytes=0-1048575"}, timeout=30
                )
                if r.status_code == 404:
                    return (south, west), None, dict(tile=name, status=404)
                r.raise_for_status()
                if r.status_code != 206 or not r.headers["Content-Range"].startswith(
                    "bytes 0-"
                ):
                    raise ValueError("Missing byte-range identity")
                stamp = r.headers["Last-Modified"]
                if parsedate_to_datetime(stamp).date() >= date(2026, 2, 1):
                    raise ValueError("WorldCover mask not verified before development")
                path.write_bytes(r.content)
                meta.write_text(
                    json.dumps(
                        dict(
                            tile=name,
                            last_modified=stamp,
                            sha256=sha256(r.content).hexdigest(),
                        )
                    )
                )
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
    raw = path.read_bytes()
    record = json.loads(meta.read_text())
    if sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Mask cache changed")
    with tifffile.TiffFile(BytesIO(raw)) as f:
        page = next(p for p in f.pages if p.shape == (1125, 1125))
        return (south, west), page.asarray(), record


def prepare(cleaned, cache):
    cache.mkdir(parents=True, exist_ok=True)
    loc = locations(pl.scan_parquet(cleaned)).filter(
        pl.col("weather_market_coordinates")
    )
    coords = (
        loc.select("latitude", "longitude")
        .unique()
        .sort("latitude", "longitude")
        .with_row_index("cell")
    )
    sites = coords.select("latitude", "longitude").to_numpy().astype(float)
    lat, lon = geometry(sites)
    sy = (np.floor(lat / 3) * 3).astype(int)
    wx = (np.floor(lon / 3) * 3).astype(int)
    keys = sorted(set(zip(sy.ravel().tolist(), wx.ravel().tolist())))
    crop = np.zeros(lat.shape, dtype=bool)
    manifest = []
    with ThreadPoolExecutor(8) as pool:
        for (y, x), values, record in pool.map(
            mask_tile, [(key, cache) for key in keys]
        ):
            manifest.append(record)
            if values is None:
                continue
            select = (sy == y) & (wx == x)
            # TIFF rows are north to south. Tile boundaries use the half-open
            # ownership above; clip centres at the exact southern boundary.
            iy = np.clip(np.floor((y + 3 - lat[select]) * 375).astype(int), 0, 1124)
            ix = np.clip(np.floor((lon[select] - x) * 375).astype(int), 0, 1124)
            crop[select] = values[iy, ix] == 40
    return (
        loc.join(coords, on=["latitude", "longitude"], validate="m:1"),
        lat,
        lon,
        crop,
        manifest,
    )


def observations(loc, lat, lon, crop, sources, audit, cache):
    index = {(r["granule"], r["band"]): r for r in audit}
    records = {r["granule"]: r for site in sources.values() for r in site["records"]}
    snapshots = {}
    for uid, r in sorted(records.items()):
        arrays = []
        for band in BANDS:
            proof = index[uid, band]
            if proof["differences"] or proof["pixels"] != 625:
                raise ValueError("Mirror failed original pixel audit")
            tile = cache / (uid + "_" + band + ".tif")
            if sha256(tile.read_bytes()).hexdigest() != proof["tile_sha256"]:
                raise ValueError("Granule bytes changed")
            with rasterio.open(tile) as raster:
                # MODIS sinusoidal sphere coordinates, metres.
                x = 6371007.181 * np.deg2rad(lon) * np.cos(np.deg2rad(lat))
                y = 6371007.181 * np.deg2rad(lat)
                col, row = (~raster.transform) * (x, y)
                iy, ix = np.floor(row).astype(int), np.floor(col).astype(int)
                inside = (
                    (iy >= 0)
                    & (iy < raster.height)
                    & (ix >= 0)
                    & (ix < raster.width)
                    & crop
                )
                a = np.full(lat.shape, np.nan)
                a[inside] = raster.read(1)[iy[inside], ix[inside]]
                arrays.append(a)
        a, q = arrays
        good = (q == 0) & (a >= -2000) & (a <= 10000)
        obs = uid.split(".")[1]
        snapshots.setdefault(obs, []).append(
            (date.fromisoformat(r["available"][:10]), np.where(good, a / 10000, np.nan))
        )
    return map_days(loc, crop, snapshots)


def map_days(loc, crop, snapshots):
    blocks = []
    # Conservative common issue day across tiles for each composite.
    merged = {}
    for obs, parts in sorted(snapshots.items()):
        values = np.full(crop.shape, np.nan)
        for _, part in parts:
            values = np.where(np.isfinite(part), part, values)
        merged[obs] = (max(t for t, _ in parts), values)
    for d in sorted(loc["d"].unique()):
        day = date(1970, 1, 1) + timedelta(days=d)
        known = [k for k, (stamp, _) in merged.items() if stamp <= day]
        if len(known) < 2:
            continue
        previous, current = known[-2:]
        prev, now = merged[previous][1], merged[current][1]
        valid = np.isfinite(prev) & np.isfinite(now)
        n = valid.sum(axis=1)
        cells = np.flatnonzero(n >= 4)
        if not len(cells):
            continue
        fields = pl.DataFrame(
            dict(
                cell=cells.astype(np.uint32),
                vegetation_count=n[cells],
                vegetation_crop=crop.sum(axis=1)[cells],
                vegetation_age=(day - merged[current][0]).days,
                vegetation_level=np.nanmedian(
                    np.where(valid, now, np.nan)[cells], axis=1
                ),
                vegetation_change=np.nanmedian((now - prev)[cells], axis=1),
            )
        )
        blocks.append(
            loc.filter(pl.col("d") == d).join(fields, on="cell", validate="m:1")
        )
    return (
        pl.concat(blocks)
        .select(
            *PLACE,
            "d",
            pl.col("latitude").alias("vegetation_site"),
            pl.col("longitude").alias("vegetation_lon"),
            pl.selectors.starts_with("vegetation_"),
        )
        .sort(*PLACE, "d")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cleaned",
        "cache",
        "mask-manifest",
        "footprint",
        "sources",
        "audit",
        "output",
    ):
        p.add_argument(
            "--" + name,
            type=Path,
            required=name in ("cleaned", "cache", "mask-manifest", "footprint"),
        )
    args = p.parse_args()
    loc, lat, lon, crop, manifest = prepare(args.cleaned, args.cache)
    args.mask_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    cell_ids = np.flatnonzero(crop.sum(axis=1) >= 4)
    loc.filter(pl.col("cell").is_in(cell_ids)).select(
        *PLACE, "d", pl.lit(1).alias("vegetation_site")
    ).write_parquet(args.footprint)
    if args.output:
        observations(
            loc,
            lat,
            lon,
            crop,
            json.loads(args.sources.read_text()),
            json.loads(args.audit.read_text()),
            args.cache,
        ).write_parquet(args.output)
