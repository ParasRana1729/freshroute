"""Compare a converted public MODIS tile window with original ORNL pixel values."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import rasterio
from rasterio.windows import Window
import requests

from scripts.onset_cropland_pilot import SITES


def compare(job):
    site, cache, band = job
    product = "MOD13Q1"
    original = json.loads(
        (cache / site.replace(" ", "_") / (band + ".json")).read_bytes()
    )
    row = next(x for x in original["subset"] if x["modis_date"] == "A2026065")
    uid = ".".join([product, row["modis_date"], row["tile"], "061", row["proc_date"]])
    collection = "modis-13Q1-061"
    base = "https://planetarycomputer.microsoft.com/api"
    item = requests.get(
        f"{base}/stac/v1/collections/{collection}/items/{uid}", timeout=25
    )
    item.raise_for_status()
    href = item.json()["assets"][band]["href"]
    tile = cache / (uid + "_" + band + ".tif")
    if not tile.exists():
        sign = requests.get(
            base + "/sas/v1/sign",
            params={"href": href, "cache": time.time_ns()},
            timeout=30,
        )
        sign.raise_for_status()
        response = requests.get(sign.json()["href"], timeout=60)
        if not response.ok:
            raise ValueError(f"Mirror download failed with HTTP {response.status_code}")
        tile.write_bytes(response.content)
    with rasterio.open(tile) as raster:
        nrows, ncols = original["nrows"], original["ncols"]
        size = float(original["cellsize"])
        left, bottom = float(original["xllcorner"]), float(original["yllcorner"])
        col, top = (~raster.transform) * (left, bottom + size * nrows)
        if max(abs(col - round(col)), abs(top - round(top))) > 0.001:
            raise ValueError("Window grid does not coincide")
        pixels = raster.read(
            1, window=Window(round(col), round(top), ncols, nrows)
        ).ravel()
        values = np.asarray(row["data"])
        return dict(
            state=site,
            granule=uid,
            band=band,
            pixels=len(values),
            differences=int(np.count_nonzero(pixels != values)),
            tile_sha256=sha256(tile.read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Process sites serially so overlapping sites reuse the same cached tiles.
    checks = []
    for site in SITES:
        jobs = [
            (site, args.cache, band)
            for band in ("250m_16_days_NDVI", "250m_16_days_pixel_reliability")
        ]
        with ThreadPoolExecutor(3) as pool:
            checks.extend(pool.map(compare, jobs))
    args.output.write_text(json.dumps(checks, indent=2) + "\n")
