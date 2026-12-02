from datetime import date
import polars as pl
from scripts.onset_cropland_features import timeline
from scripts.onset_cropland_pilot import issued


def test_catalog_update_after_midnight_ist_sets_next_day():
    item = {
        "meta": {"revision-date": "2026-02-12T19:00:00Z"},
        "umm": {
            "TemporalExtent": {
                "RangeDateTime": {"EndingDateTime": "2026-02-10T23:59:59Z"}
            },
            "ProviderDates": [{"Date": "2026-02-12T17:00:00Z", "Type": "Insert"}],
        },
    }
    from scripts.onset_cropland_pilot import IST

    assert issued(item).astimezone(IST).date() == date(2026, 2, 13)


def test_two_available_quality_composites_required():
    def record(day, value):
        return dict(
            available=day + "T19:00:00+05:30",
            granule=day,
            ndvi=value,
            good=19,
            pixels=25,
        )

    data = {
        "GUJARAT": {
            "records": [
                record("2026-02-10", 0.7),
                record("2026-02-26", 0.5),
                record("2026-03-14", None),
            ]
        }
    }
    rows = timeline(data).with_columns(pl.col("d").cast(pl.Date))
    assert rows["d"].min() == date(2026, 2, 26)
    assert rows["d"].max() == date(2026, 3, 13)
    assert abs(rows["vegetation_change"][0] + 0.2) < 1e-8
