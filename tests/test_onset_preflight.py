from datetime import date, timedelta
import json

import polars as pl
import pytest

from scripts import benchmark_onset_fresh as frozen
from scripts import onset_export_preflight as audit


def rows(first, n):
    return [
        dict(
            date=str(first + timedelta(days=i)),
            state_name=state,
            market_center_name="MARKET",
            commodity_name="CROP",
            variety=variety,
            grade="FAQ",
            district_name="DISTRICT",
            arrival_units="Metric Tonnes",
            price_unit="Rs./Quintal",
            latitude="24",
            longitude="78",
            min_price="900",
            modal_price="1000",
            max_price="1100",
            arrival_quantity=str(q),
        )
        for i in range(n)
        for state in ["A", "B"]
        for q, variety in [(10, "I"), (20, "II")]
    ]


@pytest.fixture
def source(tmp_path, monkeypatch):
    first = date(2026, 6, 1)
    paths = [
        tmp_path / name
        for name in [
            "reference.csv",
            "overlap.csv",
            "new.csv",
            "review.json",
            "audit.json",
        ]
    ]
    reference, overlap, new, review, output = paths
    for path, data in [
        (reference, rows(audit.START, 7)),
        (overlap, rows(audit.START, 7)),
        (new, rows(first, 2)),
    ]:
        pl.DataFrame(data).write_csv(path)
    monkeypatch.setattr(frozen, "DEVELOPMENT_SHA256", frozen.sha256(reference))

    def run():
        review.write_text(
            json.dumps(
                {
                    **dict.fromkeys(audit.SEMANTICS, "Test fixture definition"),
                    "overlap_sha256": frozen.sha256(overlap),
                    "extension_sha256": frozen.sha256(new),
                }
            )
        )
        audit.run(
            reference, overlap, new, review, first, first + timedelta(days=1), output
        )

    return paths, run


def test_compatible_export(source):
    paths, run = source
    run()
    report = json.loads(paths[-1].read_text())
    assert report["extension"]["cleaned_entity_date_keys"] == 8
    assert report["overlap_agreement"] == {
        "reference_rows_missing": 0,
        "candidate_rows_extra": 0,
    }
    assert len(report["extension"]["state_days"]) == 4


@pytest.mark.parametrize(
    "key,value",
    [
        ("arrival_units", "kg"),
        ("arrival_quantity", ""),
        ("arrival_quantity", "NaN"),
        ("modal_price", "bad"),
        ("min_price", ""),
        ("variety", ""),
        ("grade", ""),
    ],
)
def test_invalid_source_values(source, key, value):
    paths, run = source
    items = rows(date(2026, 6, 1), 2)
    items[0][key] = value
    pl.DataFrame(items).write_csv(paths[2])
    with pytest.raises(ValueError, match="preflight failed"):
        run()


@pytest.mark.parametrize("case", ["duplicate", "repeat", "coverage", "overlap"])
def test_source_mismatches(source, case):
    paths, run = source
    path = paths[1 if case == "overlap" else 2]
    data = pl.read_csv(path).to_dicts()
    if case == "duplicate":
        data.append(data[0])
    if case == "repeat":
        data[1]["arrival_quantity"] = data[0]["arrival_quantity"]
    if case == "coverage":
        del data[:2]
    if case == "overlap":
        data[0]["modal_price"] += 1
    pl.DataFrame(data).write_csv(path)
    with pytest.raises(ValueError, match="preflight failed"):
        run()
