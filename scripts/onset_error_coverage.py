"""Screen coverage of potential new signals against national development errors."""

import numpy as np
import polars as pl


def screen(april, predicted, market_keys):
    audit = (
        april.select("entity", "d", "y")
        .with_columns(pl.Series("predicted", predicted))
        .lazy()
        .join(
            market_keys.select("entity", "d", "state_name", "commodity_name"),
            on=["entity", "d"],
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .collect()
        .with_columns(
            ((pl.col("y") == 1) & ~pl.col("predicted")).alias("missed"),
            ((pl.col("y") == 0) & pl.col("predicted")).alias("false_alerts"),
        )
    )
    for key in ("state_name", "commodity_name"):
        if audit[key].null_count():
            raise ValueError("Missing development market name")
    y = audit["y"].to_numpy()
    tp = int(np.sum((y == 1) & predicted))
    positives, alerts = int(y.sum()), int(np.sum(predicted))

    def ideal(misses, false_alerts):
        return 2 * (tp + misses) / (positives + alerts + misses - false_alerts)

    report = {
        "scope": "April 2–30 full national development population",
        "assumption": "Hypothetically correct every error inside covered groups and hold all other decisions fixed",
        "eligible_rows": audit.height,
        "positives": positives,
        "true_positives": tp,
        "alerts": alerts,
        "base_f1": ideal(0, 0),
    }
    for key in ("state_name", "commodity_name"):
        # At F1=0.8, a corrected miss contributes three units and a corrected
        # false alert contributes two to the inequality 3*FN + 2*FP >= deficit.
        groups = (
            audit.group_by(key)
            .agg(
                pl.len().alias("rows"),
                pl.col("missed").sum(),
                pl.col("false_alerts").sum(),
            )
            .with_columns(
                (3 * pl.col("missed") + 2 * pl.col("false_alerts")).alias("weight")
            )
            .sort(["weight", key], descending=[True, False])
        ).to_dicts()
        misses = false_alerts = 0
        minimum = None
        for i, group in enumerate(groups):
            group["perfect_group_national_f1"] = ideal(
                group["missed"], group["false_alerts"]
            )
            misses += group["missed"]
            false_alerts += group["false_alerts"]
            if minimum is None and ideal(misses, false_alerts) >= 0.80:
                minimum = i + 1
        report[key] = {
            "largest_groups": groups[:15],
            "minimum_perfect_groups_for_80": minimum,
            "groups_at_minimum": [g[key] for g in groups[:minimum]],
        }
    return report
