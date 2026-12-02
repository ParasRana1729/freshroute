from datetime import date

import pytest

pl = pytest.importorskip("polars")


def test_notice_snapshot_respects_local_midnight_and_keeps_uncovered_rows(tmp_path):
    from scripts.advance_market_signal import attach

    keys = pl.DataFrame(
        dict(
            entity=[1, 2, 3],
            d=[10, 10, 10],
            state_name=["STATE"] * 3,
            market_center_name=["A", "A", "B"],
            commodity_name=["CROP"] * 3,
        )
    )
    keys.write_parquet(tmp_path / "market_keys.parquet")
    source = keys.select("entity", "d").with_columns(
        pl.lit(date(2026, 3, 1)).alias("date")
    )
    notices = pl.DataFrame(
        dict(
            state_name=["State"] * 3,
            market_center_name=["A"] * 3,
            commodity_name=["Crop"] * 3,
            target_date=["2026-03-02"] * 3,
            issued_at=[
                "2026-03-01T07:00:00Z",
                "2026-03-01T18:29:59Z",
                "2026-03-01T18:30:00Z",
            ],
            expected_arrival_tonnes=[10, 12, 95],
            buyer_demand_tonnes=[None, None, 90],
        )
    )
    path = tmp_path / "notices.csv"
    notices.write_csv(path)
    result = attach(source.lazy(), tmp_path, path).collect()
    assert result["entity"].to_list() == [1, 2, 3]
    assert result["expected_arrival_tonnes"].to_list() == [12, 12, None]
    assert result["buyer_demand_tonnes"].null_count() == 3


@pytest.mark.parametrize("stable_ids", [False, True])
def test_archive_features_use_only_reports_through_feature_day(stable_ids):
    from polars.testing import assert_frame_equal
    from scripts import prepare_onset_archive as prep

    start = date(2026, 1, 1)
    cutoff = date(2026, 1, 4)
    rows = []
    for day in range(1, 7):
        for market in range(12):
            rows.append(
                {
                    "date": start.replace(day=day),
                    "state_name": "STATE",
                    "district_name": "DISTRICT",
                    "market_center_name": f"MARKET {market:02d}",
                    "source_market": market,
                    "commodity_name": "TOMATO",
                    "variety": "LOCAL",
                    "grade": "FAQ",
                    "arrival": float((market + day * 2) % 12),
                    "modal_price": float(13 - market),
                    "min_price": float(12 - market),
                    "max_price": float(14 - market),
                    "latitude": 10.0,
                    "longitude": 78.0,
                }
            )
    config = prep.bf.load_config()
    reports = pl.DataFrame(rows).lazy()

    def features(source):
        return prep.peers(
            prep.history(
                prep.cross_section(
                    source, start, config, stable_ids=stable_ids
                ).collect()
            ),
            config["surplus_cs"],
        )

    if stable_ids:
        # Crossing Enum's 255-category boundary after the forecast must not
        # change hashes used in earlier joins and training-row sampling.
        future = pl.DataFrame(
            [
                {
                    **rows[0],
                    "date": date(2026, 1, 15),
                    "market_center_name": f"NEW-{i}",
                }
                for i in range(300)
            ]
        ).lazy()
        reports = pl.concat([reports, future])
    full = features(reports)
    prefix = features(reports.filter(pl.col("date") <= cutoff))
    # Compare rows by source identity. Polars may assign different categorical
    # codes during independent collections, even for the same market names.
    encoded = [
        *prep.INT_KEYS,
        "district",
        "entity",
        "mkt_comm",
        "district_comm",
        "state_comm",
    ]
    if stable_ids:
        encoded = []
    keys = ["source_market", "date"]
    assert_frame_equal(
        full.filter(pl.col("date") <= cutoff).drop(encoded).sort(keys),
        prefix.drop(encoded).sort(keys),
    )
    pairs = prep.pair(full)
    assert pairs.height == 60
    assert pairs.filter(
        (pl.col("y") == 1)
        != ((pl.col("y_arr_rank") >= 0.7) & (pl.col("y_price_rank") <= 0.3))
    ).is_empty()


def test_projected_peer_ranks_do_not_use_future_reports():
    from polars.testing import assert_frame_equal
    from scripts.forecast_reporting_cohort import expected_peer_ranks

    reports = pl.DataFrame(
        [
            dict(
                d=day,
                commodity=0,
                entity=market,
                log_arrival=float(day + market),
                log_price=float(day - market),
                log_arrival_mean_7=float(day + market - 1),
                log_price_mean_7=float(day - market + 1),
            )
            for day in range(1, 35)
            for market in range(12)
            if (day + market) % 4 != 0
        ],
        schema_overrides={
            column: pl.Float32
            for column in (
                "log_arrival",
                "log_price",
                "log_arrival_mean_7",
                "log_price_mean_7",
            )
        },
    )
    cutoff = 25
    full = expected_peer_ranks(reports.lazy()).filter(pl.col("d") <= cutoff)
    prefix = expected_peer_ranks(reports.lazy().filter(pl.col("d") <= cutoff))
    assert_frame_equal(full, prefix, check_exact=False)
    assert len(prefix) == reports.filter(pl.col("d") <= cutoff).height
    assert prefix.filter(pl.col("d") == cutoff)["weekly_weight"].max() > 0


def test_analog_features_use_only_resolved_same_entity_outcomes():
    import math

    from polars.testing import assert_frame_equal
    from scripts.analog_onset import estimate_transitions

    reports = pl.DataFrame(
        {
            "entity": [2, 1, 1, 1],
            "d": [9, 10, 11, 13],
            "p_arr": [0.6, 0.6, 0.6, 0.6],
            "p_price": [0.2, 0.2, 0.2, 0.2],
            "log_arrival": [2.0, 2.0, 2.0, 2.0],
            "log_price": [4.0, 4.0, 4.0, 4.0],
            "weekday": [1, 2, 3, 5],
            "rule_state": [2, 2, 2, 2],
            "y": [1, 1, 0, 0],
            "y_arr_level": [2.8, 3.0, 1.2, 2.4],
            "y_price_level": [3.5, 3.0, 4.2, 4.1],
        }
    )
    result = estimate_transitions(reports)
    first = result.filter(pl.col("entity") == 1, pl.col("d") == 10).row(0, named=True)
    assert first["analog_near_weight"] == 0
    assert math.isnan(first["analog_near_onset_rate"])

    next_day = result.filter(pl.col("entity") == 1, pl.col("d") == 11).row(
        0, named=True
    )
    assert next_day["analog_near_onset_rate"] == 1
    assert next_day["analog_near_arrival_step"] == 1
    assert next_day["analog_near_price_step"] == -1

    prefix = reports.filter(pl.col("d") <= 11).with_columns(
        pl.when(pl.col("d") == 11).then(1).otherwise(pl.col("y")).alias("y"),
        pl.when(pl.col("d") == 11)
        .then(8.0)
        .otherwise(pl.col("y_arr_level"))
        .alias("y_arr_level"),
        pl.when(pl.col("d") == 11)
        .then(1.0)
        .otherwise(pl.col("y_price_level"))
        .alias("y_price_level"),
    )
    assert_frame_equal(result.filter(pl.col("d") <= 11), estimate_transitions(prefix))


def test_announced_price_units_dates_and_uncovered_produce():
    from scripts.onset_support_reference import price_reference

    frame = pl.DataFrame(
        {
            "date": [
                date(2025, 9, 30),
                date(2025, 10, 1),
                date(2025, 5, 28),
                date(2026, 4, 1),
            ],
            "commodity_name": ["WHEAT", "WHEAT", "MAIZE", "TOMATO"],
        }
    )
    assert frame.select(price_reference()).to_series().to_list() == [
        None,
        pytest.approx(25.85),
        24.0,
        None,
    ]


def test_market_leads_use_only_past_fits_and_current_peer_reports():
    import numpy as np
    from polars.testing import assert_frame_equal
    from scripts.onset_market_leads import FEATURES, KEYS, estimates

    rng = np.random.default_rng(99)
    first = (date(2025, 10, 1) - date(1970, 1, 1)).days
    shocks = rng.uniform(0.1, 0.9, 140)
    rows = []
    for i in range(140):
        for market, rank in [(1, shocks[i]), (2, shocks[max(i - 1, 0)]), (3, 0.5)]:
            rows.append(
                dict(
                    state=0,
                    commodity=1,
                    market=market,
                    d=first + i,
                    p_arr=rank,
                    p_price=1 - rank,
                )
            )
    df = pl.DataFrame(rows)
    end = first + 110
    full = estimates(df).filter(pl.col("d") <= end).sort(KEYS)
    prefix = estimates(df.filter(pl.col("d") <= end)).sort(KEYS)
    assert_frame_equal(full, prefix)
    assert np.isfinite(
        full.filter((pl.col("d") == end) & (pl.col("market") == 2))[FEATURES[0]].item()
    )
    # With one observed market only, the model has no independent peer.
    solo = estimates(df.filter(pl.col("market") == 1))
    assert solo["peer_change_p_arr"].is_nan().all()


def test_retail_profiles_use_published_history_and_wrap_december():
    from scripts.onset_retail_season import profiles

    rows = []
    for year in [2018, 2019, 2020]:
        for month in range(1, 13):
            for d in (5, 20):
                for crop in ["Onion", "Tomato", "Potato"]:
                    rows.append(
                        dict(
                            date=date(year, month, d),
                            commodity=crop,
                            state_name="State",
                            price=float(month + 10),
                        )
                    )
    historical = pl.DataFrame(rows)
    newer = pl.DataFrame([{**rows[0], "date": date(2025, 1, 5), "price": 50000.0}])
    from polars.testing import assert_frame_equal

    exact, basket = profiles(historical)
    extra, extra_basket = profiles(pl.concat([historical, newer]))
    assert_frame_equal(
        exact.sort("retail_crop", "fortnight"), extra.sort("retail_crop", "fortnight")
    )
    assert_frame_equal(basket.sort("fortnight"), extra_basket.sort("fortnight"))
    assert basket.height == 24
    assert basket.filter(pl.col("fortnight") == 0)["produce_season_change"].item() < 0


def test_stable_projected_ranks_preserve_ties_when_input_order_changes():
    import numpy as np
    from polars.testing import assert_frame_equal
    from scripts.forecast_reporting_cohort import expected_peer_ranks

    rng = np.random.default_rng(33)
    days, markets = 32, 24
    day = np.repeat(np.arange(days, dtype="int32"), markets)
    ids = np.tile(np.arange(markets, dtype="uint32"), days)
    values = rng.choice([1.123456, 2.456789, 3.076543], size=(days, 4)).astype(
        "float32"
    )
    x = values[day, ids % 4]
    frame = pl.DataFrame(
        dict(
            d=day,
            commodity=np.zeros_like(day),
            entity=ids,
            log_arrival=x,
            log_price=x,
            log_arrival_mean_7=x,
            log_price_mean_7=x,
        )
    )
    expected = expected_peer_ranks(frame.lazy(), stable_reductions=True)
    shuffled = expected_peer_ranks(
        frame.sample(fraction=1, shuffle=True, seed=42).lazy(), stable_reductions=True
    )
    assert_frame_equal(expected, shuffled, check_exact=True)


def test_legacy_season_uses_history_and_keeps_unmatched_forecasts(tmp_path):
    from scripts import onset_legacy_season as legacy

    raw = tmp_path / "legacy.csv"
    dates = [date(2024, 4, day).isoformat() for day in range(1, 7)] + ["2026-04-01"]
    pl.DataFrame(
        {
            "report_date": dates,
            "state_name": ["MY STATE"] * len(dates),
            "market_center": ["Sample"] * len(dates),
            "commodity_name": ["Pear ( Green )"] * len(dates),
            "arrival_quantity": [10] * len(dates),
            "modal_price": [500] * len(dates),
            "arrivals_unit": ["Tonnes"] * len(dates),
            "price_unit": ["Rs/Quintal"] * len(dates),
        }
    ).write_csv(raw)
    history = tmp_path / "legacy.parquet"
    legacy.prepare_history(
        raw, history, {"arrival_pct_min": 0.7, "price_pct_max": 0.3}, 1
    )
    rows = pl.DataFrame(
        {
            "entity": [10, 20],
            "d": [100, 100],
            "date": [date(2026, 3, 31)] * 2,
            "p_arr": [0.5, 0.7],
            "p_price": [0.1, 0.3],
        }
    )
    names = pl.DataFrame(
        {
            "entity": [10, 20],
            "d": [100, 100],
            "state_name": ["MY STATE", "MY STATE"],
            "market_center_name": ["Sample APMC", "Another APMC"],
            "commodity_name": ["PEAR(GREEN)"] * 2,
        }
    )
    result, _ = legacy.add_prior_year_profiles(
        rows.lazy(), names.lazy(), pl.scan_parquet(history)
    )
    scored = result.collect()
    assert scored["entity"].to_list() == [10, 20]
    assert scored["season_rows"].to_list() == [6, None]
    assert scored["season_legacy_arrival_rank_difference"].to_list() == [-0.5, None]


def test_fresh_export_requires_original_fields_and_complete_later_dates(
    tmp_path, monkeypatch
):
    pytest.importorskip("lightgbm")
    from scripts import benchmark_onset_fresh as fresh

    development = tmp_path / "development.csv"
    extension = tmp_path / "new.csv"
    combined = tmp_path / "combined.csv"
    development.write_text("date,arrival_quantity,modal_price\n2026-05-31,10,2500\n")
    monkeypatch.setattr(fresh, "DEVELOPMENT_SHA256", fresh.sha256(development))
    start, end = date(2026, 6, 2), date(2026, 6, 3)
    extension.write_text("date,modal_price\n2026-06-01,2900\n")
    with pytest.raises(ValueError, match="original national archive schema"):
        fresh.merge_archive(development, extension, combined, start, end)
    extension.write_text(
        "date,arrival_quantity,modal_price\n2026-06-02,40,3000\n2026-06-03,30,4000\n"
    )
    with pytest.raises(ValueError, match="cover every date"):
        fresh.merge_archive(development, extension, combined, start, end)
    extension.write_text(
        "date,arrival_quantity,modal_price\n2026-06-01,20,2900\n2026-06-02,40,3000\n2026-06-03,30,4000\n"
    )
    fresh.merge_archive(development, extension, combined, start, end)
    assert pl.read_csv(combined)["arrival_quantity"].to_list() == [10, 20, 40, 30]


def test_spatial_neighbors_use_other_markets_and_same_day_only():
    pytest.importorskip("lightgbm")
    from scripts.benchmark_onset_spatial import MARKET, MEASURES, build_context

    data = pl.DataFrame(
        {
            "d": [1, 1, 1, 2, 2],
            "commodity": [7, 7, 7, 7, 7],
            "state": [1, 1, 1, 1, 1],
            "market": [1, 2, 3, 1, 2],
            "latitude": [25.0] * 5,
            "longitude": [70.0, 70.4, 72.0, 70.0, 70.1],
            **{name: [0.15, 0.45, 0.75, 0.95, 0.90] for name in MEASURES},
        }
    ).sort(MARKET)
    context = build_context(data)
    first = context.filter(pl.col("d") == 1)
    assert first.equals(build_context(data.filter(pl.col("d") == 1)))
    assert first["nearby_market_count"].to_list() == [1, 1, 0]
    assert first["nearby_p_arr"].to_list()[:2] == pytest.approx([0.45, 0.15])
    assert first["nearby_p_arr"].to_list()[2] is None
    assert first["nearby_distance_km"][0] == pytest.approx(40.3, rel=0.01)


def test_forecast_feedback_only_uses_previously_resolved_outcomes():
    pytest.importorskip("lightgbm")
    from scripts.benchmark_onset_feedback import historical_errors

    rows = pl.DataFrame(
        {
            "entity": [1, 1, 1, 1, 2],
            "d": [1, 2, 2, 4, 1],
            "y": [1, 0, 1, 1, 0],
            "cat_320": [0.4, 0.2, 0.3, 0.5, 0.7],
        }
    )
    result = historical_errors(rows, "entity", 2, 1)
    group = result.filter(pl.col("entity") == 1)
    assert group["feedback_entity_2d_count"].to_list() == [0, 1, 2]
    assert group["feedback_entity_2d"].to_list() == pytest.approx([0, 0.3, 0.5 / 3])
    revised = rows.with_columns(
        pl.when(pl.col("d") >= 2)
        .then(1 - pl.col("y"))
        .otherwise(pl.col("y"))
        .alias("y")
    )
    assert (
        historical_errors(revised, "entity", 2, 1)
        .filter(pl.col("d") <= 2)
        .equals(result.filter(pl.col("d") <= 2))
    )


def test_peer_replacement_ranks_preserve_ties_and_insert_absent_entities():
    import numpy as np
    from scripts.onset_market_scenarios import Day

    values = np.array([[1.0, 4.0], [2.0, 2.0], [2.0, 2.0]])
    peers = Day(np.array([1, 2, 3]), values, np.sort(values, axis=0))
    ranks = peers.replacement_ranks(
        np.array([1, 2, 4]), np.array([[2.0, 2.0], [1.0, 4.0], [3.0, 1.0]])
    )
    np.testing.assert_allclose(ranks, [[2 / 3, 2 / 3], [1.5 / 3, 2.5 / 3], [1, 1 / 4]])


def test_market_scenarios_only_use_earlier_matching_weekdays():
    from scripts.onset_market_scenarios import replay

    reports = pl.DataFrame(
        [
            (day, 1, entity, float(arr), float(price))
            for day, levels in [
                (7, [(1, 6), (3, 4)]),
                (8, [(2, 5), (4, 3)]),
                (14, [(3, 2), (2, 5)]),
                (15, [(50, 1), (1, 50)]),
            ]
            for entity, (arr, price) in enumerate(levels, 1)
        ],
        schema=["d", "commodity", "entity", "log_arrival", "log_price"],
        orient="row",
    )
    cut = {"arrival_pct_min": 0.75, "price_pct_max": 0.5}
    target = replay(reports, 14, 15, cut, 2).filter(pl.col("d") == 14)
    assert target.equals(replay(reports.filter(pl.col("d") <= 14), 14, 14, cut, 2))
    assert target["scenario_peer_count"].to_list() == [1, 1]
    assert target["scenario_moved_count"].to_list() == [1, 1]


def test_error_coverage_uses_full_population_even_for_single_state():
    import numpy as np
    from scripts.onset_error_coverage import screen

    april = pl.DataFrame({"entity": [1, 2, 3, 4], "d": [10] * 4, "y": [1, 0, 1, 1]})
    keys = april.select("entity", "d").with_columns(
        pl.Series("state_name", ["A", "A", "B", "B"]),
        pl.lit("crop").alias("commodity_name"),
    )
    result = screen(april, np.array([True, True, False, False]), keys.lazy())
    assert result["base_f1"] == pytest.approx(0.4)
    states = result["state_name"]
    assert states["groups_at_minimum"] == ["B"]
    assert states["largest_groups"][0]["perfect_group_national_f1"] == pytest.approx(
        6 / 7
    )
    assert states["largest_groups"][1]["perfect_group_national_f1"] == pytest.approx(
        0.5
    )


def test_transfer_history_uses_only_past_reports_within_each_market():
    pytest.importorskip("lightgbm")
    from scripts import onset_legacy_transfer as transfer

    def make(days):
        return pl.DataFrame(
            [
                ("S", market, "C", date(2026, 3, day), rank, 1 - rank, 3, day)
                for market, offset in [("A", 0.0), ("B", 0.25)]
                for day in days
                for rank in [offset + day / 10]
            ],
            schema=[*transfer.MARKET, "day", *transfer.RANKS, "month", "weekday"],
            orient="row",
        )

    def levels(frame):
        return frame.lazy().with_columns(
            pl.col("legacy_arrival_rank").alias("log_arrival"),
            pl.col("legacy_price_rank").alias("log_price"),
        )

    early, names = transfer.predictors(levels(make([1, 2])))
    longer, _ = transfer.predictors(levels(make([1, 2, 3])))
    assert (
        early.select(names)
        .collect()
        .equals(longer.filter(pl.col("day") < date(2026, 3, 3)).select(names).collect())
    )
    first = early.filter(pl.col("day") == date(2026, 3, 1)).collect()
    assert first["gap"].null_count() == 2
    assert first["legacy_arrival_rank_mean_3"].to_list() == pytest.approx([0.1, 0.35])


def test_transfer_uses_legacy_quantity_and_price_units():
    pytest.importorskip("lightgbm")
    from scripts import onset_legacy_transfer as transfer

    reports = pl.DataFrame(
        {
            "date": [date(2026, 3, 1)] * 2,
            "state_name": ["S"] * 2,
            "market_center_name": ["A"] * 2,
            "commodity_name": ["C"] * 2,
            "arrival": [2.0, 6.0],
            "modal_price": [15.0, 25.0],
        }
    )
    market = transfer.current_market_days(reports.lazy()).collect()
    assert market["arrival"].item() == 8.0
    assert market["price"].item() == 2000.0


def test_weather_cutoff_is_local_midnight():
    from types import SimpleNamespace
    from scripts import onset_issued_weather as weather

    day = date(2026, 3, 1)

    def response(clock):
        return SimpleNamespace(
            headers={"Last-Modified": f"Sun, 01 Mar 2026 {clock} GMT"}
        )

    assert weather.issued(response("18:29:59"), day).startswith("2026-03-01")
    with pytest.raises(ValueError, match="publication timestamp"):
        weather.issued(response("18:30:00"), day)


def test_weather_fallback_uses_only_same_day_district():
    from scripts import onset_issued_weather as weather

    rows = pl.DataFrame(
        {
            "date": [date(2026, 3, 1), date(2026, 3, 1), date(2026, 3, 2)],
            "state_name": ["S"] * 3,
            "market_center_name": ["A", "B", "B"],
            "district_name": ["D"] * 3,
            "commodity_name": ["C"] * 3,
            "latitude": [22.0, None, None],
            "longitude": [80.0, None, None],
        }
    )
    missing = weather.locations(rows.lazy()).filter(pl.col("market_center_name") == "B")
    assert missing["latitude"].to_list() == [22.0, None]
    assert missing["weather_market_coordinates"].to_list() == [False, False]


def test_catchment_rain_uses_prior_same_crop_weights_and_excludes_local_cell(tmp_path):
    from scripts import onset_catchment_rain as peers

    dates = [date(2026, 2, i) for i in (1, 2, 3)]
    records = []
    for i, day in enumerate(dates):
        for market, lon, crop, amount in [
            ("A", 80.0, "C", 100),
            ("B", 80.5, "C", 10),
            ("D", 81.0, "C", 30),
            ("OTHER", 80.5, "OTHER", 200),
            ("FAR", 90.0, "C", 20),
        ]:
            records.append(
                dict(
                    state_name="S",
                    market_center_name=market,
                    commodity_name=crop,
                    district_name="X",
                    latitude=22.0,
                    longitude=lon,
                    arrival=amount if i == 0 else 9000.0,
                    date=day,
                )
            )
    reports = pl.DataFrame(records)
    cleaned = tmp_path / "cleaned.parquet"
    weather = tmp_path / "weather.parquet"
    output = tmp_path / "peers.parquet"
    reports.write_parquet(cleaned)
    rain = {"A": 50.0, "B": 2.0, "D": 10.0, "OTHER": 2.0, "FAR": 100.0}
    reports.select(
        "state_name",
        "market_center_name",
        pl.col("date").cast(pl.Int32).alias("d"),
        pl.col("market_center_name").replace_strict(rain).alias("weather_morning_rain"),
    ).write_parquet(weather)
    peers.build(cleaned, weather, output)
    a = pl.read_parquet(output).filter(pl.col("market_center_name") == "A").sort("d")
    assert a["weather_peer_cells"].to_list() == [0, 2, 2]
    assert a["weather_peer_rain_mean"][1] == pytest.approx(8.0)
    assert a["weather_peer_rain_max"][1] == 10
    assert a["weather_peer_wet_share"][1] == pytest.approx(0.75)


def test_sequence_calendar_preserves_gaps_and_ignores_future_reports():
    import numpy as np
    from scripts.onset_sequence import CalendarHistory, COLS

    records = pl.DataFrame(
        {
            "entity": [1, 1, 1, 2],
            "d": [101, 104, 106, 103],
            **{key: [0.1, 0.4, 0.6, 0.9] for key in COLS},
        }
    )
    query = records.filter((pl.col("entity") == 1) & (pl.col("d") == 104)).select(
        "entity", "d"
    )

    def window(frame):
        history = CalendarHistory(frame)
        return history.values[history.indices(query)][0]

    x = window(records)
    np.testing.assert_equal(x, window(records.filter(pl.col("d") <= 104)))
    assert x[:, -1].sum() == 2
    assert x[-4:, 0].tolist() == pytest.approx([0.1, 0, 0, 0.4])


def test_sequence_gate_margins_and_changes_use_only_available_market_reports():
    from scripts.onset_sequence import trajectory_inputs

    data = pl.DataFrame(
        {
            "entity": [1, 2, 1, 2, 1],
            "d": [10, 10, 12, 12, 13],
            "commodity": [1] * 5,
            "p_arr": [0.5, 1.0, 1.0, 0.5, 0.5],
            "p_price": [0.5, 1.0, 0.5, 1.0, 1.0],
            "log_arrival": [1.0, 2.0, 4.0, 2.0, 50.0],
            "log_price": [1.0, 4.0, 2.0, 3.0, 50.0],
            "price_spread": [0.1] * 5,
        }
    )
    gates = {"arrival_pct_min": 0.7, "price_pct_max": 0.3}
    early, _ = trajectory_inputs(data.filter(pl.col("d") <= 12).lazy(), gates)
    all_days, _ = trajectory_inputs(data.lazy(), gates)
    assert early.collect().equals(all_days.filter(pl.col("d") <= 12).collect())
    focal = (
        early.filter((pl.col("entity") == 1) & (pl.col("d") == 12))
        .collect()
        .row(0, named=True)
    )
    assert focal["report_gap"] == pytest.approx(2 / 28)
    assert focal["arrival_step"] == pytest.approx(0.5)
    assert focal["arrival_margin"] == pytest.approx(0)


def test_crop_incidence_only_uses_resolved_transitions_and_keeps_unpaired_reports():
    from scripts.onset_crop_incidence import crop_days

    frame = pl.DataFrame(
        {
            "entity": [1, 2, 1, 3, 2],
            "d": [10, 10, 11, 11, 12],
            "commodity": [3] * 5,
            "market": [1, 2, 1, 3, 2],
            "surplus": [0, 0, 1, 0, 1],
            **{
                k: [0.5] * 5
                for k in (
                    "p_arr",
                    "p_price",
                    "log_arrival",
                    "log_price",
                    "log_arrival_mean_7",
                    "log_price_mean_7",
                )
            },
        }
    )
    early = crop_days(frame.filter(pl.col("d") <= 11).lazy(), 0.7, 0.3)
    later = crop_days(frame.lazy(), 0.7, 0.3)
    assert early.equals(later.filter(pl.col("d") <= 11))
    day = early.filter(pl.col("d") == 11).row(0, named=True)
    assert (
        day["origin_count"],
        day["resolved"],
        day["onsets"],
        day["normal_count"],
    ) == (2, 1, 1, 1)


def test_joint_movement_crossings_preserve_dependence_and_boundary_ties():
    import numpy as np
    from scripts.onset_joint_movements import CrossingTable, cells

    motion = np.array([[0.05, 0.05], [0.10, 0.10], [0.05, 0.10]])
    assert len(set(cells(motion))) == 1
    joint, arrival, price = CrossingTable(motion).crossings(
        np.array([0.05, 0.10, 0.11]), np.array([0.05, 0.10, 0.10])
    )
    np.testing.assert_allclose(joint, [1, 1 / 3, 0])
    np.testing.assert_allclose(arrival, [1, 1 / 3, 0])
    np.testing.assert_allclose(price, [1, 2 / 3, 2 / 3])


def test_yard_activity_uses_only_other_crops_and_past_matching_weekdays():
    import math
    from datetime import date
    from scripts.onset_yard_activity import build

    reports = pl.DataFrame(
        [
            ("focal", 1, 10, 20),
            ("peer", 1, 20, 40),
            ("gone", 1, 7, 10),
            ("focal", 8, 40, 35),
            ("peer", 8, 40, 20),
            ("focal", 15, 40000, 35000),
            ("peer", 15, 1, 10000),
        ],
        schema=["commodity_name", "day", "arrival", "modal_price"],
        orient="row",
    ).with_columns(
        pl.lit("s").alias("state_name"),
        pl.lit("m").alias("market_center_name"),
        pl.date(2026, 1, pl.col("day")).alias("date"),
    )
    key = (pl.col("commodity_name") == "focal") & (
        pl.col("d") == (date(2026, 1, 8) - date(1970, 1, 1)).days
    )
    row = build(reports).filter(key)
    assert row["yard_other_crops"].item() == 1
    assert row["yard_crop_count_deviation"].item() == -1
    assert row["yard_volume_breadth"].item() == row["yard_price_breadth"].item() == 1

    assert math.isclose(
        row["yard_volume_deviation"].item(), math.log(41 / 21), abs_tol=5e-9
    )
    assert math.isclose(row["yard_price_deviation"].item(), math.log(0.5), abs_tol=5e-9)
    changed = reports.filter(pl.col("day") <= 8).with_columns(
        pl.when(pl.col("commodity_name") == "focal")
        .then(9999)
        .otherwise(pl.col("arrival"))
        .alias("arrival")
    )
    assert math.isclose(
        build(changed).filter(key)["yard_volume_deviation"].item(),
        row["yard_volume_deviation"].item(),
    )


def test_directed_market_links_recover_lag_and_ignore_later_reports():
    import numpy as np
    from scripts.onset_market_links import edges, fold

    rng = np.random.default_rng(104)
    history = rng.normal(size=(85, 8))
    history[1:, 1] = history[:-1, 0]
    learned, shuffled, weights = edges(history[:80], np.arange(8), rng)
    assert learned[1][0] == 0
    assert weights[1][0] > 0.65
    assert all(
        j not in idx for links in (learned, shuffled) for j, idx in enumerate(links)
    )
    assert [len(x) for x in learned] == [len(x) for x in shuffled]
    data = pl.DataFrame(
        {
            "d": np.repeat(np.arange(85), 8),
            "state_name": "s",
            "market_center_name": np.tile([str(i) for i in range(8)], 85),
            "commodity_name": "c",
            "arrival": history.ravel(),
            "price": history.ravel(),
        }
    )
    first = fold(data, 80, 85).filter(pl.col("d") == 80)
    altered = data.filter(pl.col("d") <= 80)
    assert first.equals(fold(altered, 80, 85))


def test_harvest_advisory_requires_named_action_place_and_crop():
    from scripts.onset_harvest_advisory import instructions

    assert instructions("➢ In Manipur, harvest mature onion before rain. Drain wheat fields.") == {
        ("MANIPUR", "ONION")
    }
    assert not instructions("➢ In West Madhya Pradesh, harvest wheat immediately.")
    assert not instructions("➢ In Bihar, store harvested wheat in safe places.")
    assert not instructions("➢ In Bihar, postpone harvesting wheat.")
    assert not instructions("➢ In Bihar, harvest green gram before rain.")


def test_grade_allocation_reserves_new_grades_and_uses_past_reports():
    from datetime import date
    import numpy as np
    from scripts.onset_grade_allocation import design, resolved, allocate

    data = pl.DataFrame(
        {
            "d": [1, 1, 2, 2, 3],
            "entity": [1, 2, 1, 3, 9],
            "mkt_comm": [5, 5, 5, 5, 7],
            "date": [date(2026, 1, i) for i in (1, 1, 2, 2, 3)],
            "amount": [1.0, 3.0, 2.0, 6.0, 5.0],
            "quote": [2.0, 4.0, 9.0, 4.0, 1.0],
        }
    )
    frame = design(data)
    past = frame.filter(pl.col("d") == 1)
    assert past.equals(design(data.filter(pl.col("d") == 1)))
    labels = resolved(frame).sort("entity")
    assert labels["reports"].to_list() == [1, 0]
    assert labels["next_share"].to_list() == [0.25, 0.0]
    assert labels["retained"].to_list() == [0.25, 0.25]
    shares, amount = allocate(
        past, np.array([0.8, 0.2]), np.full(2, 0.25), np.full(2, 8.0)
    )
    np.testing.assert_allclose(shares, [0.2, 0.05])
    np.testing.assert_allclose(np.expm1(amount).sum(), 2.0)


def test_exact_hurdle_uses_raw_equality_and_breaks_runs_on_calendar_gaps():
    from scripts.onset_exact_hurdle import cases, history

    rows = pl.DataFrame({"entity":[1]*6,"mkt_comm":[5]*6,"d":[1,2,3,4,5,7],
                         "amount":[2.,2.,3.,3.,4.,4.],"quote":[9.,9.,9.,8.,7.,7.]})
    causal=history(rows)
    assert causal["amount_run"].to_list()==[1,2,1,2,1,1]
    assert causal["quote_run"].to_list()==[1,2,3,1,1,1]
    assert cases(rows).sort("d")["case"].to_list() == [0, 1, 2, 3]
    assert causal.head(4).equals(history(rows.head(4)))


def test_procurement_announcements_are_available_only_after_each_issue():
    from datetime import date
    from scripts.onset_procurement_notices import events

    rows=events(date(2026,4,22))
    def dates(state,crop):
        return sorted(
            row["date"]
            for row in rows
            if row["state_name"] == state and row["commodity_name"] == crop
        )
    assert dates("UTTAR PRADESH", "WHEAT")[0] == "2026-03-29"
    assert dates("PUNJAB", "WHEAT")[0] == "2026-03-31"
    assert dates("ODISHA", "MUSTARD") == ["2026-04-22"]
    assert not dates("KARNATAKA", "WHEAT")
