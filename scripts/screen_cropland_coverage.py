"""Measure the coverage of the pilot and of market coordinates on frozen April alerts."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import f1_score

from scripts.onset_issued_weather import attach


def screen(rows, covered):
    y = rows["y"].to_numpy().astype(bool)
    alert = rows["alert"].to_numpy()
    return dict(
        rows=rows.height,
        onsets=int(y.sum()),
        covered=int(covered.sum()),
        covered_misses=int((y & ~alert & covered).sum()),
        covered_false_alerts=int((~y & alert & covered).sum()),
        baseline_f1=float(f1_score(y, alert)),
        perfect_correction_f1=float(f1_score(y, np.where(covered, y, alert))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "decisions", "weather", "vegetation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = pl.read_parquet(
        args.work_dir / "incumbent_2026-04-30.parquet", columns=["entity", "d", "y"]
    )
    rows = rows.join(
        pl.read_parquet(args.decisions), on=["entity", "d"], how="left", validate="1:1"
    )
    if rows["alert"].null_count():
        raise ValueError("Incomplete April decisions")
    rows = attach(
        attach(rows, args.work_dir, args.weather), args.work_dir, args.vegetation
    )
    result = {
        name: screen(rows, mask.to_numpy())
        for name, mask in [
            ("pilot", rows["vegetation_site"].is_not_null()),
            (
                "all_direct_coordinates_before_satellite_quality",
                rows["weather_market_coordinates"].fill_null(False),
            ),
        ]
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
