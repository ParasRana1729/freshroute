"""Build prior-year seasonal market features from the legacy Agmarknet archive."""

from datetime import date

import polars as pl

MARKET = ["state_name", "market_center_name", "commodity_name"]
RANKS = ["legacy_arrival_rank", "legacy_price_rank"]
FIRST = date(2024, 1, 1)
END = date(2025, 10, 1)


def normalized_names():
    return [
        pl.col("state_name")
        .str.strip_chars()
        .str.to_uppercase()
        .str.replace_all(r"\s+", " "),
        pl.col("commodity_name")
        .str.strip_chars()
        .str.to_uppercase()
        .str.replace_all(r"\s*([()/])\s*", "$1"),
        pl.col("market_center_name")
        .str.strip_chars()
        .str.to_uppercase()
        .str.replace_all(r"\s+", " ")
        .str.replace(r"\s+APMC$", ""),
    ]


def prepare_history(archive, output, cutoff, minimum_peers, *, include_levels=False):
    """Aggregate prior data only. The legacy source's grain is market and crop."""
    historical = (
        pl.scan_csv(
            archive,
            infer_schema=False,
            encoding="utf8-lossy",
        )
        .select(
            pl.col("report_date").str.to_date("%Y-%m-%d", strict=False).alias("day"),
            pl.col("arrival_quantity").cast(pl.Float64, strict=False).alias("arrival"),
            pl.col("modal_price").cast(pl.Float64, strict=False).alias("price"),
            pl.col("market_center").alias("market_center_name"),
            "state_name",
            "commodity_name",
            "arrivals_unit",
            "price_unit",
        )
        .filter(
            pl.col("day").is_between(FIRST, END, closed="left"),
            pl.col("arrivals_unit")
            .str.strip_chars()
            .str.to_lowercase()
            .is_in(["tonnes", "metric tonnes", "tonne"]),
            pl.col("price_unit").str.to_lowercase().str.contains("quintal"),
            pl.col("arrival").is_finite() & (pl.col("arrival") >= 0),
            pl.col("price").is_finite() & (pl.col("price") > 0),
            pl.all_horizontal(pl.col(MARKET).str.strip_chars().str.len_chars() > 0),
        )
        .with_columns(*normalized_names())
        .group_by(*MARKET, "day")
        .agg(pl.col("arrival").sum(), pl.col("price").median())
    )
    rank_market_days(
        historical, cutoff, minimum_peers, include_levels=include_levels
    ).sink_parquet(output, compression="zstd")


def rank_market_days(historical, cutoff, minimum_peers, *, include_levels=False):
    peers = ["commodity_name", "day"]
    return (
        historical.with_columns(peer_count=pl.len().over(peers))
        .filter(pl.col("peer_count") >= minimum_peers)
        .with_columns(
            *[
                (pl.col(name).rank("average").over(peers) / pl.col("peer_count"))
                .cast(pl.Float32)
                .alias(out)
                for name, out in zip(["arrival", "price"], RANKS)
            ],
            month=pl.col("day").dt.month(),
            weekday=pl.col("day").dt.weekday(),
        )
        .with_columns(
            legacy_glut=(pl.col(RANKS[0]) >= cutoff["arrival_pct_min"])
            & (pl.col(RANKS[1]) <= cutoff["price_pct_max"])
        )
        .select(
            *MARKET,
            "day",
            "month",
            "weekday",
            *RANKS,
            "legacy_glut",
            *(
                [
                    pl.col("arrival").log1p().cast(pl.Float32).alias("log_arrival"),
                    pl.col("price").log1p().cast(pl.Float32).alias("log_price"),
                ]
                if include_levels
                else []
            ),
        )
        .sort(*MARKET, "day")
    )


def add_prior_year_profiles(frame, market_keys, history):
    # Monthly gives the seasonal level. Weekday estimates use a wider pool.
    dimensions = {"season": "month", "weekday": "weekday"}
    target = pl.col("date") + pl.duration(days=1)
    rows = frame.join(
        market_keys.select(*MARKET, "entity", "d"),
        on=["entity", "d"],
        how="left",
        validate="1:1",
        maintain_order="left",
    ).with_columns(
        *normalized_names(), month=target.dt.month(), target_weekday=target.dt.weekday()
    )

    names = []
    for label, dim in dimensions.items():
        aggregates = [
            ("rows", pl.len()),
            *[(x, pl.col(x).cast(pl.Float64).mean()) for x in [*RANKS, "legacy_glut"]],
        ]
        columns = [f"{label}_{name}" for name, _ in aggregates]
        profiles = (
            history.group_by(*MARKET, dim)
            .agg(
                *[expr.alias(column) for column, (_, expr) in zip(columns, aggregates)],
            )
            .filter(pl.col(columns[0]) >= 5)
        )
        if dim == "weekday":
            profiles = profiles.rename({"weekday": "target_weekday"})
            dim = "target_weekday"
        rows = rows.join(
            profiles,
            on=[*MARKET, dim],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        names.extend(columns)
        for observed, rank in zip(("p_arr", "p_price"), RANKS):
            difference = f"{label}_{rank}_difference"
            rows = rows.with_columns(
                (pl.col(observed) - pl.col(f"{label}_{rank}")).alias(difference)
            )
            names.append(difference)
    return rows.drop(*MARKET, "month", "target_weekday"), names
