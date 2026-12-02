"""Screen the March 29 warehouse crop families against frozen national April decisions."""

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from scripts.onset_error_coverage import screen

# Deliberately broad family mapping, including raw, processed and fresh relatives.
# The repository commodity names come from the pre-April national market archive.
FAMILIES = {
    "CASTORSEED5": ["CASTOR SEED"],
    "CORIANDER": ["CORRIANDER SEED"],
    "COTTONSEEDOILCAKE": ["COTTON", "COTTON SEED", "LINT"],
    "GUARGUM5/GUARSEED10": ["GUAR", "GUAR SEED(CLUSTER BEANS SEED)", "CLUSTER BEANS"],
    "JEERA": ["CUMMIN SEED(JEERA)"],
    "MAIZEKF": ["MAIZE", "SWEET CORN", "BABY CORN"],
    "TURMERIC (all contracts)": ["TURMERIC", "TURMERIC(RAW)"],
}


def inventory_screen(directory, decisions, reference):
    ids = ["entity", "d"]
    alerts = pl.read_parquet(decisions).select(*ids, "alert")
    rows = pl.read_parquet(directory / "incumbent_2026-04-30.parquet").select(*ids, "y")
    replay = rows.join(alerts, on=ids, how="left", validate="1:1")
    if alerts.height != rows.height or replay["alert"].null_count():
        raise ValueError("Frozen decisions differ from national population")
    keys = pl.scan_parquet(directory / "market_keys.parquet")
    crops = [item for values in FAMILIES.values() for item in values]
    grouped = keys.with_columns(
        pl.when(pl.col("commodity_name").is_null())
        .then(None)
        .when(pl.col("commodity_name").is_in(crops))
        .then(pl.lit("included"))
        .otherwise(pl.lit("other"))
        .alias("commodity_name")
    )
    result = screen(replay, replay["alert"].to_numpy(), grouped)
    expected = json.loads(reference.read_text())["april_results"]["blend"]
    for name, ref in [
        ("eligible_rows", "rows"),
        ("alerts", "predicted_positives"),
        ("positives", "positives"),
        ("true_positives", "true_positives"),
    ]:
        if result[name] != expected[ref]:
            raise ValueError("Frozen geographic control failed to reproduce")
    covered = next(
        g
        for g in result["commodity_name"]["largest_groups"]
        if g["commodity_name"] == "included"
    )
    return {
        "scope": "National April development sensitivity, March-locked geographic control. Perfect correction on every included family in every market and on every date, all other decisions fixed.",
        "source": "https://www.nccl.co.in/public/api/getData/assets/warehousing/warehouse-data/Comm_wise_stock_position_29032026.pdf",
        "source_sha256": "74504498b7a802ed0f56cfea5cb53949953d59013d0d33e419de12cd83af3606",
        "timing": "Dated February 3, March 29 and April 1 inventories were retrievable. All three PDFs had a July 26 HTTP Last-Modified timestamp. Historical day-end availability unverified.",
        "semantics": "Location and commodity stock in tonnes, including pledged, unencumbered and in-process stock. Holders may never deliver. No warehouse values entered the forecast.",
        "families": FAMILIES,
        "decision_sha256": hashlib.sha256(decisions.read_bytes()).hexdigest(),
        "national_rows": result["eligible_rows"],
        "baseline_f1": result["base_f1"],
        "covered_rows": covered["rows"],
        "covered_misses": covered["missed"],
        "covered_false_alerts": covered["false_alerts"],
        "perfect_correction_national_f1": covered["perfect_group_national_f1"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work-dir", "decisions", "reference", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            inventory_screen(args.work_dir, args.decisions, args.reference), indent=2
        )
        + "\n"
    )
