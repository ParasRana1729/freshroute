"""Attribute observed April onsets to changes in a market or its national peers.

The command audits April outcomes and outputs aggregate counts. The training
benchmark reuses the decomposition only for previously resolved training rows.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from scripts import benchmark_onset_cohort as cohort
from scripts import onset_market_scenarios as scenarios


def resolved_components(eligible, cleaned, through):
    """Reconstruct completed transitions for diagnostics or auxiliary training labels."""
    first, last = eligible["d"].min(), eligible["d"].max()
    config = cohort.prep.bf.load_config()
    source = pl.scan_parquet(cleaned).filter(pl.col("date") <= through)
    reports = (
        cohort.prep.cross_section(source, cohort.MARCH_START, config, stable_ids=True)
        .filter(pl.col("d").is_between(first, last + 1))
        .select(*cohort.IDENTITY, "commodity", "arrival", "modal_price")
        .collect()
    )
    population = eligible.join(
        reports.select(*cohort.IDENTITY, "commodity"),
        on=cohort.IDENTITY,
        how="left",
        validate="1:1",
    )
    days = scenarios.index_days(reports, ["arrival", "modal_price"])
    cutoff = cohort.prep.bf.load_config()["surplus_cs"]

    def gate(day, ids, values):
        ranks = day.replacement_ranks(ids, values)
        return (ranks[:, 0] >= cutoff["arrival_pct_min"]) & (
            ranks[:, 1] <= cutoff["price_pct_max"]
        )

    components = []
    for (d, crop), rows in population.group_by(["d", "commodity"]):
        today, tomorrow = days[d, crop], days[d + 1, crop]
        ids, y = rows["entity"].to_numpy(), rows["y"].to_numpy()
        now, seen = today.locate(ids)
        later, returned = tomorrow.locate(ids)
        if not np.all(seen & returned):
            raise ValueError("Missing consecutive report from the specified population")
        current, future = today.values[now], tomorrow.values[later]
        if gate(today, ids, current).any() or not np.array_equal(
            gate(tomorrow, ids, future), y
        ):
            raise ValueError(
                "Counterfactual calculation failed to reconstruct original label"
            )
        local = gate(today, ids, future)
        peers = gate(tomorrow, ids, current)
        components.append(
            rows.select(*cohort.IDENTITY, "y").with_columns(
                pl.Series("y_local", local),
                pl.Series("y_peers", peers),
                pl.Series("y_interaction", (y == 1) & ~local & ~peers),
            )
        )
    return pl.concat(components)


def diagnose(directory, cleaned):
    eligible = pl.read_parquet(
        directory / f"incumbent_{cohort.MAY_START}.parquet",
        columns=[*cohort.IDENTITY, "y"],
    )
    rows = resolved_components(eligible, cleaned, cohort.MAY_START)
    counts = np.zeros((2, 2, 2), dtype=np.int64)
    np.add.at(
        counts,
        tuple(rows[k].to_numpy().astype(int) for k in ("y", "y_local", "y_peers")),
        1,
    )
    return {
        "use": "Retrospective April development diagnostic using observed next-day values",
        "eligible_rows": int(counts.sum()),
        "onsets": int(counts[1].sum()),
        "conditions": {
            "local": "Next day's focal report replaces today's, holding peers fixed",
            "peers": "Today's focal report replaces next day's, holding tomorrow's peers fixed",
        },
        "counts": [
            {
                "actual_onset": bool(y),
                "local": bool(a),
                "peers": bool(b),
                "rows": int(counts[y, a, b]),
            }
            for y, a, b in np.ndindex(2, 2, 2)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cleaned-source", required=True, type=Path)
    args = parser.parse_args()
    stats = diagnose(args.work_dir, args.cleaned_source)
    args.output.write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
