from datetime import date, timedelta

import numpy as np
import polars as pl

from scripts.onset_family_pressure import build


def test_relative_change_uses_other_family_members_and_only_past_reports():
    start = date(2026, 2, 1)
    rows = [
        (start + timedelta(days=7 * week), "S", "Y", crop, float(price), 10.0)
        for week, prices in enumerate([(10, 20, 3), (20, 20, 300), (999, 1, 3)])
        for crop, price in zip(["CABBAGE", "CAULIFLOWER", "POTATO"], prices)
    ]
    df = pl.DataFrame(
        rows,
        schema=[
            "date",
            "state_name",
            "market_center_name",
            "commodity_name",
            "modal_price",
            "arrival",
        ],
        orient="row",
    )
    end = start + timedelta(days=7)
    cutoff = (end - date(1970, 1, 1)).days
    expected = build(df.filter(pl.col("date") <= end), False)
    full = build(df, False).filter(pl.col("d") <= cutoff)
    assert full.equals(expected)
    observed = dict(
        full.filter(pl.col("d") == cutoff)
        .select("commodity_name", "family_relative_price")
        .iter_rows()
    )
    assert np.isclose(observed["CABBAGE"], np.log(2))
    assert np.isclose(observed["CAULIFLOWER"], -np.log(2))
    assert observed["POTATO"] is None
