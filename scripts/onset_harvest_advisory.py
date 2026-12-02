"""Match explicit statewide IMD harvest instructions to same-day national records."""

import argparse
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

# Explicit crop names only. A general warning covering vegetables has no crop key.
CROPS = {
    "wheat": ["WHEAT"],
    "maize": ["MAIZE"],
    "potato(?:es)?": ["POTATO"],
    "onions?": ["ONION"],
    "mustard": ["MUSTARD"],
    "lentils?": ["LENTIL(MASUR)(WHOLE)"],
    "field peas?": ["FIELD PEA"],
    "cabbage": ["CABBAGE"],
    "linseed": ["LINSEED"],
    "chickpea|gram": ["BENGAL GRAM(GRAM)(WHOLE)"],
    "paddy": ["PADDY(COMMON)", "PADDY(BASMATI)"],
    "sorghum": ["JOWAR(SORGHUM)"],
    "safflower": ["SAFFLOWER"],
    "groundnut": ["GROUNDNUT"],
    "tomato(?:es)?": ["TOMATO"],
    "turmeric": ["TURMERIC", "TURMERIC(RAW)"],
    "garlic": ["GARLIC"],
    "barley": ["BARLEY(JAU)"],
    "banana": ["BANANA"],
    "mango": ["MANGO"],
}
STATES = set(
    "ANDHRA PRADESH|ARUNACHAL PRADESH|ASSAM|BIHAR|CHHATTISGARH|GOA|GUJARAT|HARYANA|HIMACHAL PRADESH|JHARKHAND|KARNATAKA|KERALA|MADHYA PRADESH|MAHARASHTRA|MANIPUR|MEGHALAYA|MIZORAM|NAGALAND|ODISHA|PUNJAB|RAJASTHAN|SIKKIM|TAMIL NADU|TELANGANA|TRIPURA|UTTAR PRADESH|UTTARAKHAND|WEST BENGAL".split(
        "|"
    )
)
ACTION = re.compile(
    r"^In ([^,]+),\s*(?:undertake (?:the )?harvesting (?:of )?|harvest\s+|complete (?:the )?harvesting (?:of )?)([^.;]+)",
    re.I,
)


def instructions(text):
    hits = set()
    for block in re.split(r"[➢❖•]", text):
        m = ACTION.match(" ".join(block.split()))
        if not m:
            continue
        places = m[1].upper().replace("TAMILNADU", "TAMIL NADU")
        states = set(re.split(r" AND | & ", places)) & STATES
        crops = re.split(
            r"\b(?:and (?:keep|store|shift|drain|maintain|thresh)|before|after|during|to avoid)\b",
            m[2],
            flags=re.I,
        )[0].lower()
        # A generic 'gram' can also mean black/green/red gram.
        crops = re.sub(r"\b(?:black|green|red|horse)\s+gram\b", "", crops)
        for pattern, names in CROPS.items():
            if re.search(r"\b(?:" + pattern + r")\b", crops):
                hits.update((s, c) for s in states for c in names)
    return hits


def extract(inventory, cache):
    events = []
    for record in json.loads(inventory.read_text()):
        if not record.get("same_day_server_timestamp") or not record.get(
            "mentions_harvest"
        ):
            continue
        day = date.fromisoformat(record["date"])
        text = (cache / (str(day) + ".txt")).read_text()
        first = " ".join(text.split("\f", 1)[0].split())
        datepat = (
            rf"\b0?{day.day}(?:st|nd|rd|th)?\s+{day.strftime('%B')}\s*,?\s*{day.year}\b"
        )
        if not re.search(r"Date(?: of Issue)?\s*:\s*" + datepat, first, re.I):
            continue
        if not re.search(
            r"Time of Issue\s*:\s*(?:[01]\d|2[0-3])[:.]?[0-5]\d\s*(?:hours|hrs)",
            first,
            re.I,
        ):
            continue
        for state, crop in sorted(instructions(text)):
            events.append(dict(date=str(day), state_name=state, commodity_name=crop))
    return events


def replay(cal, april, cal_scores, scores, cuts, directory, event_file):
    from scripts.onset_gate_thresholds import alert_thresholds
    from scripts.train_onset_f1 import f1_metrics

    events = pl.read_json(event_file).with_columns(
        pl.col("date").str.to_date().cast(pl.Int32).alias("d"), flag=pl.lit(True)
    )
    keys = pl.scan_parquet(directory / "market_keys.parquet")

    def flag(frame):
        return (
            frame.select("entity", "d")
            .lazy()
            .join(
                keys,
                on=["entity", "d"],
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            .join(
                events.drop("date").lazy(),
                on=["state_name", "commodity_name", "d"],
                how="left",
                validate="m:1",
                maintain_order="left",
            )
            .select(pl.col("flag").fill_null(False))
            .collect()
            .to_series()
            .to_numpy()
        )

    def adjust(p, mask, factor):
        return np.where(mask, p * factor / (1 - p + p * factor), p)

    flags = flag(cal)
    threshold = alert_thresholds(cal["rule_state"].to_numpy(), cuts)
    factors = [1.0, 2 / 3, 1.5]
    selected = max(
        factors,
        key=lambda f: f1_metrics(
            cal["y"].to_numpy(), adjust(cal_scores, flags, f), threshold
        )["f1"],
    )
    mask = flag(april)
    y = april["y"].to_numpy()
    cut = alert_thresholds(april["rule_state"].to_numpy(), cuts)
    pred = scores >= cut
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1) & mask).sum())
    fp = int((pred & (y == 0) & mask).sum())
    return dict(
        march_rows=int(flags.sum()),
        march_selected_odds_multiplier=selected,
        april_rows=int(mask.sum()),
        covered_false_negatives=fn,
        covered_false_positives=fp,
        perfect_correction_f1=2 * (tp + fn) / (int(pred.sum() + y.sum()) + fn - fp),
        april=f1_metrics(y, adjust(scores, mask, selected), cut),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inventory", "cache", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(extract(a.inventory, a.cache), indent=2) + "\n")
