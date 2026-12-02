"""As-issued MODIS vegetation in six high-reporting market grid cells."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

# Most pre-February cleaned reports in each state's quarter-degree cell,
# breaking ties by ascending latitude, longitude. Cell centres, degrees x 4.
SITES = {
    "UTTAR PRADESH": (109, 318),
    "MADHYA PRADESH": (98, 299),
    "TAMIL NADU": (52, 317),
    "MAHARASHTRA": (74, 295),
    "HARYANA": (121, 308),
    "GUJARAT": (91, 297),
}
IST = ZoneInfo("Asia/Kolkata")


def get(url, params, path):
    if not path.exists():
        for attempt in range(3):
            try:
                response = requests.get(url, params=params, timeout=70)
                response.raise_for_status()
                result = response.json()
                if not ("subset" in result or "items" in result):
                    raise ValueError(str(result)[:160])
                path.write_bytes(response.content)
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
    return json.loads(path.read_bytes())


def issued(item):
    g = item["umm"]
    stamps = [
        item["meta"]["revision-date"],
        g["TemporalExtent"]["RangeDateTime"]["EndingDateTime"],
    ]
    stamps += [
        v["Date"] for v in g["ProviderDates"] if v["Type"] in ("Insert", "Update")
    ]
    return max(datetime.fromisoformat(s.replace("Z", "+00:00")) for s in stamps)


def fetch_site(site, cache):
    lat, lon = [v / 4 for v in SITES[site]]
    path = cache / site.replace(" ", "_")
    path.mkdir(parents=True, exist_ok=True)

    def subset(product, band, first, last, radius):
        return get(
            f"https://modis.ornl.gov/rst/api/v1/{product}/subset",
            dict(
                latitude=lat,
                longitude=lon,
                startDate=first,
                endDate=last,
                kmAboveBelow=radius,
                kmLeftRight=radius,
                band=band,
            ),
            path / (band + ".json"),
        )

    def catalog(product, temporal):
        j = get(
            "https://cmr.earthdata.nasa.gov/search/granules.umm_json",
            dict(
                short_name=product,
                version="061",
                temporal=temporal,
                point=f"{lon},{lat}",
                page_size=200,
            ),
            path / (product + ".json"),
        )
        if j["hits"] != len(j["items"]):
            raise ValueError("Incomplete granule catalog")
        return {x["umm"]["GranuleUR"]: issued(x) for x in j["items"]}

    mask = subset("MCD12Q1", "LC_Type1", "A2023001", "A2023001", 4)
    cover = mask["subset"][0]

    def identifier(product, row):
        return ".".join(
            (product, row["modis_date"], row["tile"], "061", row["proc_date"])
        )

    mask_id = identifier("MCD12Q1", cover)
    mask_issued = catalog("MCD12Q1", "2023-02-01T00:00:00Z,2023-02-02T00:00:00Z")[
        mask_id
    ]
    dates = catalog("MOD13Q1", "2025-12-01T00:00:00Z,2026-04-25T00:00:00Z")
    bands = [
        subset("MOD13Q1", b, "A2025353", "A2026097", 3)
        for b in ("250m_16_days_NDVI", "250m_16_days_pixel_reliability")
    ]
    vi, qa = bands
    grid = ("nrows", "ncols", "cellsize", "xllcorner", "yllcorner")
    if any(vi[k] != qa[k] for k in grid):
        raise ValueError("Inconsistent vegetation grids")

    def centres(h):
        rows, cols, size, x, y = [float(h[k]) for k in grid]
        return (
            x + (np.arange(int(cols)) + 0.5) * size,
            y + (rows - 0.5 - np.arange(int(rows))) * size,
        )

    x, y = centres(vi)
    size = float(mask["cellsize"])
    col = np.floor((x - float(mask["xllcorner"])) / size).astype(int)
    row = (
        int(mask["nrows"])
        - 1
        - np.floor((y - float(mask["yllcorner"])) / size).astype(int)
    )
    if (
        min(col) < 0
        or max(col) >= int(mask["ncols"])
        or min(row) < 0
        or max(row) >= int(mask["nrows"])
    ):
        raise ValueError("Mask does not contain requested box")
    crop = (
        np.asarray(cover["data"])
        .reshape(int(mask["nrows"]), int(mask["ncols"]))[np.ix_(row, col)]
        .ravel()
        == 12
    )
    flags = {identifier("MOD13Q1", r): r for r in qa["subset"]}
    out = []
    for record in vi["subset"]:
        uid = identifier("MOD13Q1", record)
        stamp = max(mask_issued, dates[uid])
        a = np.asarray(record["data"])
        ok = crop & (np.asarray(flags[uid]["data"]) == 0) & (a >= -2000) & (a <= 10000)
        out.append(
            dict(
                state=site,
                granule=uid,
                mask=mask_id,
                available=stamp.astimezone(IST).isoformat(),
                mask_available=mask_issued.isoformat(),
                crop_pixels=int(crop.sum()),
                pixels=len(a),
                good=int(ok.sum()),
                ndvi=float(np.median(a[ok])) / 10000 if ok.sum() >= 10 else None,
            )
        )
    return dict(
        records=out,
        hashes={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.glob("*.json"))
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(4) as pool:
        sites = dict(zip(SITES, pool.map(lambda s: fetch_site(s, args.cache), SITES)))
    args.output.write_text(json.dumps(sites, indent=2) + "\n")
