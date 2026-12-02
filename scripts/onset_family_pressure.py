"""Relative price and volume changes of named alternative crops in the same yard."""

import argparse
from pathlib import Path

import polars as pl

from scripts.onset_yard_activity import CROP, KEY, YARD

# Hypotheses about wholesale alternatives, fixed before the April comparison.
FAMILIES = [
    ("CABBAGE", "CAULIFLOWER", "KNOOL KHOL"),
    (
        "ASHGOURD",
        "BOTTLE GOURD",
        "ROUND GOURD",
        "RIDGEGUARD(TORI)",
        "SPONGE GOURD",
        "SNAKEGUARD",
    ),
    ("CARROT", "BEETROOT", "RADDISH", "TURNIP"),
    ("POTATO", "SWEET POTATO", "TAPIOCA", "YAM"),
    ("SPINACH", "AMARANTHUS", "AMRANTHAS RED", "METHI(LEAVES)"),
    ("ORANGE", "KINNOW", "MOUSAMBI(SWEET LIME)"),
    ("WATER MELON", "KARBUJA(MUSK MELON)"),
    (
        "BAJRA(PEARL MILLET/CUMBU)",
        "JOWAR(SORGHUM)",
        "RAGI(FINGER MILLET)",
        "FOXTAIL MILLET(NAVANE)",
    ),
    (
        "BENGAL GRAM DAL(CHANA DAL)",
        "BLACK GRAM DAL(URD DAL)",
        "GREEN GRAM DAL(MOONG DAL)",
        "MASUR DAL",
        "RED GRAM SPLIT/ARHAR DAL/TUR DAL",
    ),
    (
        "BENGAL GRAM(GRAM)(WHOLE)",
        "BLACK GRAM(URD BEANS)(WHOLE)",
        "GREEN GRAM(MOONG)(WHOLE)",
        "LENTIL(MASUR)(WHOLE)",
        "RED GRAM/ARHAR/TUR(WHOLE)",
    ),
]


def build(reports, permuted):
    mapping = {crop: i for i, family in enumerate(FAMILIES) for crop in family}
    daily = (
        reports.filter(pl.col("commodity_name").is_in(list(mapping)))
        .group_by(*CROP, "date")
        .agg(
            volume=pl.col("arrival").cast(pl.Float64).sum().log1p(),
            price=pl.col("modal_price").cast(pl.Float64).median().log(),
        )
        .with_columns(pl.col("date").cast(pl.Int32).alias("d"))
    )
    if permuted:
        # Rotate labels within four-crop blocks ordered by pre-February yard-day frequency.
        frequencies = (
            daily.filter(pl.col("date") < pl.date(2026, 2, 1))
            .group_by("commodity_name")
            .len()
        )
        counts = dict(frequencies.iter_rows())
        order = sorted(mapping, key=lambda crop: (counts.get(crop, 0), crop))
        for start in range(0, len(order), 4):
            block = order[start : start + 4]
            labels = [mapping[crop] for crop in block]
            mapping.update(zip(block, labels[1:] + labels[:1]))
    daily = daily.with_columns(family=pl.col("commodity_name").replace_strict(mapping))
    for lag in (7, 14, 21, 28):
        reference = daily.select(
            *CROP,
            (pl.col("d") + lag).alias("d"),
            *[pl.col(k).alias(f"{k}_{lag}") for k in ("price", "volume")],
        )
        daily = daily.join(reference, on=KEY, how="left", validate="1:1")
    features = []
    for field in ("price", "volume"):
        x = pl.col(field) - pl.mean_horizontal(
            [f"{field}_{lag}" for lag in (7, 14, 21, 28)]
        )
        groups = [*YARD, "d", "family"]
        count = x.count().over(groups).cast(pl.Int32) - x.is_not_null().cast(pl.Int32)
        peers = (x.sum().over(groups) - x.fill_null(0)) / pl.when(count > 0).then(count)
        features.append((x - peers).round(7).alias("family_relative_" + field))
    return daily.select(*KEY, *features).sort(KEY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--permuted", action="store_true")
    args = parser.parse_args()
    reports = pl.scan_parquet(args.work_dir / "cleaned.parquet").filter(
        pl.col("date") < pl.date(2026, 5, 1)
    )
    build(reports.collect(), args.permuted).write_parquet(args.output)
