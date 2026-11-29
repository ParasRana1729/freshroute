"""Audit source compatibility without generating onset labels or model predictions."""

from datetime import date, timedelta
import hashlib
import json

import polars as pl

from scripts.prepare_onset_archive import KEYS

DEVELOPMENT_SHA256 = "f8a4372f3c4d532cc0a1a584933b9cfded8f71a6648e4724497976bcbc0025e3"


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


START = date(2026, 5, 25)
END = date(2026, 5, 31)
GRAIN = ["date", *KEYS]
NUMBERS = ["arrival_quantity", "modal_price", "min_price", "max_price"]
UNITS = [
    ("METRIC TONNES", "RS./QUINTAL"),
    ("BUNDLE", "RS./BUNDLE"),
    ("NOS", "RS./UNIT"),
]
SEMANTICS = [
    "source_url",
    "quantity_units",
    "native_arrival_grain",
    "grade_and_variety",
    "report_time_and_revisions",
    "national_coverage",
]


def dates(first, last):
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def read(path, window=None):
    frame = pl.scan_csv(path, infer_schema=False)
    if window:
        frame = frame.filter(
            pl.col("date").is_between(
                pl.lit(window[0].isoformat()), pl.lit(window[1].isoformat())
            )
        )
    return frame.select(
        *GRAIN,
        "district_name",
        "price_unit",
        "arrival_units",
        *NUMBERS,
        "latitude",
        "longitude",
    ).collect()


def canonical(frame):
    # Keep multiplicity. Invalid numeric text stays visible in the raw quality audit.
    return frame.with_columns(
        pl.col("date").str.to_date("%Y-%m-%d", strict=False),
        pl.col(*KEYS, "district_name", "arrival_units", "price_unit")
        .str.strip_chars()
        .str.to_uppercase(),
        pl.col(*NUMBERS, "latitude", "longitude").cast(pl.Float64, strict=False),
    )


def overlap_counts(a, b):
    def counts(frame):
        return frame.group_by(frame.columns).len()

    shared = counts(a).join(
        counts(b), on=a.columns, how="full", coalesce=True, nulls_equal=True
    )
    diff = shared["len"].fill_null(0).cast(pl.Int64) - shared["len_right"].fill_null(0)
    return {
        "reference_rows_missing": int(diff.clip(lower_bound=0).sum()),
        "candidate_rows_extra": int((-diff).clip(lower_bound=0).sum()),
    }


def inspect(frame, first, last, baseline=None):
    problems = []
    flags = []
    supported = pl.any_horizontal(
        [(pl.col("arrival_units") == q) & (pl.col("price_unit") == p) for q, p in UNITS]
    )
    relevant = pl.col("price_unit").str.contains("QUINTAL").fill_null(False)
    missing = [(pl.col(k).is_null() | (pl.col(k) == "")).alias(k) for k in KEYS]
    invalid = [
        ((~pl.col(k).is_finite()).fill_null(True) | (pl.col(k) < 0)).alias(k)
        for k in NUMBERS
    ]
    issues = frame.select(
        (~supported.fill_null(False)).alias("unsupported_unit_pair"),
        *[(relevant & e).alias(e.meta.output_name()) for e in [*missing, *invalid]],
    )
    for k, v in issues.sum().row(0, named=True).items():
        if v:
            problems.append(f"{k}: {v} rows")
    if set(frame["date"].to_list()) != set(dates(first, last)):
        problems.append("Date coverage differs from the required window")
    # Track the frozen cleaner's population even when the stricter source audit fails.
    kept = frame.filter(
        relevant,
        pl.col("arrival_quantity") >= 0,
        pl.col("modal_price") >= 0,
        pl.all_horizontal(
            pl.col("state_name", "market_center_name", "commodity_name").is_not_null()
        ),
    )
    kept = kept.with_columns(
        pl.col("grade", "variety").fill_null("UNKNOWN").replace("", "UNKNOWN")
    )
    grouped = kept.group_by(GRAIN).agg(
        pl.len().alias("n"), pl.col("arrival_quantity").sum()
    )
    keys = ["state_name", "date"]
    grains = grouped.group_by(keys).agg(
        pl.len().alias("cleaned_entity_date_keys"),
        (pl.col("n") - 1).sum().alias("duplicate_rows"),
        pl.col("market_center_name").n_unique().alias("markets"),
    )
    totals = (
        grouped.group_by(*keys, "market_center_name", "commodity_name")
        .agg(
            pl.len().alias("n"), pl.col("arrival_quantity").n_unique().alias("distinct")
        )
        .filter(pl.col("n") > 1)
        .group_by(keys)
        .agg(
            pl.len().alias("multi_entity_groups"),
            (pl.col("distinct") == 1).sum().alias("repeated_quantities"),
        )
    )
    daily = (
        frame.group_by(keys)
        .len(name="raw_rows")
        .join(kept.group_by(keys).len(name="kept_rows"), on=keys, how="left")
        .join(
            frame.select(keys)
            .hstack(issues.rename({c: "invalid_" + c for c in issues.columns}))
            .group_by(keys)
            .sum(),
            on=keys,
            how="left",
        )
        .join(grains, on=keys, how="left")
        .join(totals, on=keys, how="left")
        .fill_null(0)
    )
    by_key = {(r.pop("state_name"), r.pop("date")): r for r in daily.to_dicts()}
    states = set(frame["state_name"].drop_nulls().to_list())
    if baseline:
        states.update(state for state, _ in baseline)
    zeros = dict.fromkeys(daily.drop(keys).columns, 0)
    rows = []
    for state in sorted(states):
        for day in dates(first, last):
            v = by_key.get((state, day), zeros)
            row = {"state": state, "date": day.isoformat(), **v}
            if baseline:
                ref = baseline.get((state, day.weekday()), zeros)
                row["reference_weekday_keys"] = ref["cleaned_entity_date_keys"]
                row["reference_weekday_markets"] = ref["markets"]
                if (
                    ref["cleaned_entity_date_keys"]
                    and not v["cleaned_entity_date_keys"]
                ):
                    flags.append(f"Missing state/day: {state} {day}")
                for metric in ("markets", "cleaned_entity_date_keys"):
                    lower = ref.get("minimum_" + metric, 0)
                    row["reference_weekday_minimum_" + metric] = lower
                    if 0 < v[metric] < lower:
                        flags.append(
                            f"Below May weekday minimum {metric}: {state} {day}"
                        )
                if v["duplicate_rows"]:
                    flags.append(f"Duplicate entity/date grain: {state} {day}")
                if (
                    v["multi_entity_groups"]
                    and v["multi_entity_groups"] == v["repeated_quantities"]
                    and (
                        not ref["multi_entity_groups"]
                        or ref["multi_entity_groups"] > ref["repeated_quantities"]
                    )
                ):
                    flags.append(f"All multi-entity quantities repeat: {state} {day}")
            rows.append(row)
    return {
        "raw_rows": frame.height,
        "kept_rows": kept.height,
        "cleaned_entity_date_keys": grouped.height,
        "problems": problems,
        "review_flags": flags,
        "state_days": rows,
    }


def run(development, overlap, extension, review, first, last, output):
    if sha256(development) != DEVELOPMENT_SHA256:
        raise ValueError("Development archive fingerprint differs")
    reference_month = canonical(read(development, (START - timedelta(days=21), END)))
    ref = reference_month.filter(pl.col("date") >= START)
    old = canonical(read(overlap))
    new = canonical(read(extension))
    history = inspect(ref, START, END)
    expected = {
        (r["state"], date.fromisoformat(r["date"]).weekday()): dict(r)
        for r in history["state_days"]
    }
    month_stats = inspect(reference_month, reference_month["date"].min(), END)
    for item in month_stats["state_days"]:
        key = (item["state"], date.fromisoformat(item["date"]).weekday())
        entry = expected.setdefault(
            key,
            dict.fromkeys(
                (
                    "markets",
                    "cleaned_entity_date_keys",
                    "multi_entity_groups",
                    "repeated_quantities",
                ),
                0,
            ),
        )
        for metric in ("markets", "cleaned_entity_date_keys"):
            name = "minimum_" + metric
            entry[name] = min(entry.get(name, item[metric]), item[metric])
    overlap_result = inspect(old, START, END)
    agreement = overlap_counts(ref, old)
    extension_result = inspect(new, first, last, expected)
    evidence = json.loads(review.read_text())
    hashes = {"overlap_sha256": sha256(overlap), "extension_sha256": sha256(extension)}
    problems = [*overlap_result["problems"], *extension_result["problems"]]
    explanations = evidence.get("reviewed_anomalies", {})
    for flag in extension_result["review_flags"]:
        if (
            not isinstance(explanations, dict)
            or not isinstance(explanations.get(flag), str)
            or not explanations[flag].strip()
        ):
            problems.append(flag)
    if any(agreement.values()):
        problems.append("May overlap differs from pinned source")
    if any(evidence.get(k) != v for k, v in hashes.items()) or any(
        not isinstance(evidence.get(k), str) or not evidence[k].strip()
        for k in SEMANTICS
    ):
        problems.append("Missing documented source review bound to both input files")
    report = {
        **hashes,
        "source_review": evidence,
        "reference": history,
        "overlap": overlap_result,
        "overlap_agreement": agreement,
        "extension": extension_result,
        "problems": problems,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if problems:
        raise ValueError(f"Export preflight failed; inspect {output}")
    return hashes


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "overlap", "extension", "review", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--first", type=date.fromisoformat, default=date(2026, 6, 1))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2026, 6, 30))
    args = parser.parse_args()
    run(
        args.development,
        args.overlap,
        args.extension,
        args.review,
        args.first,
        args.last,
        args.output,
    )
