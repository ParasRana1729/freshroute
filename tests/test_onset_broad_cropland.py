from datetime import date

import numpy as np
import polars as pl
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("tifffile")
from scripts.onset_broad_cropland import geometry, map_days


def test_three_fixed_rings():
    centres = np.array([[23.0, 75.0]])
    lat, lon = geometry(centres)
    r = np.hypot((lat - 23) * 111.195, (lon - 75) * 111.195 * np.cos(np.deg2rad(23)))
    np.testing.assert_allclose(r[0], np.repeat([8.0, 16.0, 24.0], 8))


def test_latest_issue_and_paired_quality():
    first = date(2026, 3, 1)
    d = (first - date(1970, 1, 1)).days
    loc = pl.DataFrame(
        dict(
            state_name=["S"] * 3,
            market_center_name=["M"] * 3,
            d=[d, d + 1, d + 2],
            cell=np.zeros(3, dtype=np.uint32),
            latitude=[23.0] * 3,
            longitude=[75.0] * 3,
        )
    )
    snapshots = {
        "a": [(first, np.array([[0.4, 0.4, 0.5, 0.5, np.nan]]))],
        "b": [
            (first, np.array([[0.3, 0.3, np.nan, np.nan, 1.0]])),
            (date(2026, 3, 2), np.array([[np.nan, np.nan, 0.4, 0.4, np.nan]])),
        ],
        "c": [(date(2026, 3, 3), np.array([[np.nan, np.nan, 0.6, 0.6, np.nan]]))],
    }
    out = map_days(loc, np.ones((1, 5), bool), snapshots)
    assert out["d"].to_list() == [d + 1]
    assert out["vegetation_count"].to_list() == [4]
    assert np.isclose(out["vegetation_change"][0], -0.1)
