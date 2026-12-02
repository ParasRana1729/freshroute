"""Perfect-correction sensitivity on April development for the January 30 Kathal order."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


def screen(directory, decisions, reference):
    ids = ["entity", "d"]
    places = ["state_name", "market_center_name"]
    crop = "JACK FRUIT(RIPE)"
    azadpur = (pl.col("state_name") == "DELHI") & (
        pl.col("market_center_name") == "AZADPUR APMC"
    )
    # All geography is fixed before April; only a market's own valid coordinates count.
    coordinates = (
        pl.scan_parquet(directory / "cleaned.parquet")
        .filter(
            pl.col("date") < pl.date(2026, 4, 1),
            pl.col("latitude").is_between(6, 38),
            pl.col("longitude").is_between(67, 99),
        )
        .group_by(places)
        .agg(pl.col("latitude").median(), pl.col("longitude").median())
        .collect()
    )
    lat, lon = coordinates.filter(azadpur).select("latitude", "longitude").row(0)
    rad = np.pi / 180
    a = ((pl.col("latitude") - lat) * rad / 2).sin() ** 2 + np.cos(lat * rad) * (
        pl.col("latitude") * rad
    ).cos() * ((pl.col("longitude") - lon) * rad / 2).sin() ** 2
    coordinates = coordinates.with_columns(
        distance_km=12742 * a.clip(0, 1).sqrt().arcsin()
    )
    base = pl.read_parquet(directory / "incumbent_2026-04-30.parquet").select(*ids, "y")
    frame = (
        pl.read_parquet(decisions)
        .join(base, on=ids, how="left", validate="1:1")
        .join(
            pl.read_parquet(directory / "market_keys.parquet").select(
                *ids, *places, "commodity_name"
            ),
            on=ids,
            how="left",
            validate="1:1",
        )
        .join(coordinates, on=places, how="left", validate="m:1")
    )
    if (
        frame.height != base.height
        or frame["y"].null_count()
        or frame["commodity_name"].null_count()
    ):
        raise ValueError("Incomplete national replay")
    tp = int((frame["alert"] & (frame["y"] == 1)).sum())
    alerts = int(frame["alert"].sum())
    positives = int(frame["y"].sum())
    expected = json.loads(reference.read_text())["april_results"]["blend"]
    if (frame.height, positives, alerts, tp) != tuple(
        expected[k]
        for k in ("rows", "positives", "predicted_positives", "true_positives")
    ):
        raise ValueError("Baseline differs from frozen reference")

    def check(mask):
        group = frame.filter(mask)
        fn = int((~group["alert"] & (group["y"] == 1)).sum())
        fp = int((group["alert"] & (group["y"] == 0)).sum())
        return dict(
            rows=group.height,
            missed_onsets=fn,
            false_alerts=fp,
            perfect_correction_f1=2 * (tp + fn) / (alerts + positives + fn - fp),
        )

    source = (
        "https://apmcazadpurdelhi.com/assets/uploads/circular/Order%2030.01.2026.pdf"
    )
    sunday = (pl.col("date") + pl.duration(days=1)).dt.weekday() == 7
    fruit = pl.col("commodity_name") == crop
    near = azadpur | (pl.col("distance_km") <= 150)
    return dict(
        scope="April national development sensitivity; all other alerts fixed",
        source=source,
        source_pdf_sha256="c07192c07a81d60922c72866941db2ac998427b0b3c2b3d3867e20f990327fda",
        timing="Order dated 2026-01-30; 08:00 gate pass and 10:00 auction cutoff on Sundays/holidays. No explicit expiry or archived first-publication timestamp verified. Sunday sensitivity only.",
        geography="Azadpur APMC, Delhi, and markets with pre-April coordinates within 150 km. National crop bounds include unlocated markets.",

        crop=crop,
        baseline_rows=frame.height,
        baseline_f1=expected["f1"],
        decision_sha256=hashlib.sha256(decisions.read_bytes()).hexdigest(),
        direct_sunday=check(fruit & sunday & azadpur),
        direct_and_near_sunday=check(fruit & sunday & near),
        other_weekdays_same_geography=check(fruit & ~sunday & near),
        national_sunday_same_crop=check(fruit & sunday),
        all_dates_national_same_crop=check(fruit),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work-dir", "decisions", "reference", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(screen(args.work_dir, args.decisions, args.reference), indent=2)
        + "\n"
    )
