"""Check six IMD district archives and their national April development footprint."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests

DISTRICTS = [
    ("Uttar Pradesh", "Agra"),
    ("Madhya Pradesh", "Indore"),
    ("Tamil Nadu", "Coimbatore"),
    ("Maharashtra", "Pune"),
    ("Haryana", "Karnal"),
    ("Gujarat", "Rajkot"),
]
UNIVERSITY = "https://www.jau.in/storage/document/dynamic_document/ne_08_04_2026_to_12_04_2026_20260407_1338.pdf"


def check(item):
    (state, district), day = item
    response = requests.get(
        "https://imdagrimet.gov.in/Services/DistrictBulletin.php",
        params=dict(state=state, district=district, date=day, language="English"),
        timeout=20,
    )
    pdf = response.content.startswith(b"%PDF")
    row = dict(
        state=state,
        district=district,
        date=day,
        url=response.url,
        status=response.status_code,
        pdf=pdf,
        last_modified=response.headers.get("Last-Modified"),
    )
    if pdf:
        row["sha256"] = hashlib.sha256(response.content).hexdigest()
    return row


def footprint(directory, decisions, places, reference):
    district = pl.struct("state_name", "district_name").is_in(
        [dict(state_name=s.upper(), district_name=d.upper()) for s, d in places]
    )
    keys = ["state_name", "market_center_name", "commodity_name", "d"]
    hits = (
        pl.scan_parquet(directory / "cleaned.parquet")
        .filter(district)
        .with_columns(pl.col("date").cast(pl.Int32).alias("d"))
        .select(keys)
        .unique()
    )
    ids = ["entity", "d"]
    labels = pl.read_parquet(directory / "incumbent_2026-04-30.parquet").select(
        *ids, "y"
    )
    base = labels.join(
        pl.read_parquet(decisions).select(*ids, "alert"),
        on=ids,
        how="left",
        validate="1:1",
    )
    grouped = base.lazy().join(
        pl.scan_parquet(directory / "market_keys.parquet"),
        on=ids,
        how="left",
        validate="1:1",
    )
    subset = grouped.join(hits, on=keys, how="semi").collect()

    def errors(frame):
        return [
            int(((frame["y"] == i) & (frame["alert"] == v)).sum())
            for i, v in [(1, True), (1, False), (0, True)]
        ]

    tp, fn, fp = errors(base)
    expected = json.loads(reference.read_text())["april_results"]["blend"]
    if base["alert"].null_count() or (base.height, tp + fn, tp + fp, tp) != tuple(
        expected[k]
        for k in ("rows", "positives", "predicted_positives", "true_positives")
    ):
        raise ValueError("National baseline differs from frozen control")
    _, miss, false = errors(subset)
    return dict(
        national_rows=base.height,
        baseline_f1=expected["f1"],
        sample_district_rows=subset.height,
        covered_missed_onsets=miss,
        covered_false_alerts=false,
        perfect_correction_f1=2 * (tp + miss) / (2 * tp + fn + fp + miss - false),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["work-dir", "decisions", "reference", "output"]:
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(
            pool.map(
                check, [(p, d) for p in DISTRICTS for d in ["2026-03-24", "2026-04-07"]]
            )
        )
    unique = {(r["state"], r["district"]) for r in rows if r["pdf"]}
    copy = requests.get(UNIVERSITY, timeout=20)
    copy.raise_for_status()
    if not copy.content.startswith(b"%PDF"):
        raise ValueError("Missing university PDF")
    out = dict(
        pilot=rows,
        university_copy=dict(
            url=UNIVERSITY,
            sha256=hashlib.sha256(copy.content).hexdigest(),
            last_modified=copy.headers.get("Last-Modified"),
        ),
        scope="All market-crop-date keys in sampled districts that returned a PDF, all April dates and crops, regardless of the actual content or timing. All other decisions frozen.",
        footprint=footprint(a.work_dir, a.decisions, sorted(unique), a.reference),
    )
    a.output.write_text(json.dumps(out, indent=2) + "\n")
