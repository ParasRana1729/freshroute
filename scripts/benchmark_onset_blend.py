"""Select a blend of two tree learners on March and replay it across April."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_fresh as fresh
from scripts import onset_legacy_season as legacy
from scripts import onset_market_scenarios as scenarios
from scripts.benchmark_onset_reporting_regime import FIT_END
from scripts.onset_gate_thresholds import alert_thresholds, choose_gate_thresholds
from scripts.train_onset_f1 import f1_metrics


def run(
    directory,
    benchmark,
    seasonal=False,
    full_march=False,
    market_categories=False,
    market_scenarios=False,
    component_dir=None,
    coverage_output=None,
    february_dir=None,
    expand_lightgbm=False,
    transfer_scores=None,
    weather_scores=None,
    weather_location_only=False,
    catchment_scores=None,
    catchment_count_only=False,
    threshold_stability=False,
    sequence_dir=None,
    decisions_output=None,
    crop_incidence=None,
    movement_dir=None,
    yard_activity=None,
    market_links=None,
    shuffled_links=False,
    harvest_events=None,
    grade_allocation=None,
    historical_allocation=False,
    exact_hurdle=None,
    direct_hurdle=False,
    procurement_events=None,
    family_pressure=None,
    vegetation=None,
    vegetation_control=False,
):
    categories = (
        ["state", "market", "commodity", "variety_id", "grade_id"]
        if market_categories
        else []
    )

    def read(end, source_dir=directory):
        frame = fresh.join_heads(
            pl.read_parquet(source_dir / f"incumbent_{end}.parquet"),
            pl.read_parquet(source_dir / f"neural_{end}.parquet"),
        )

        for head_dir, prefix, joint in (
            (sequence_dir, "sequence", "seq_joint"),
            (movement_dir, "movement", "movement_joint"),
        ):
            if head_dir is None:
                continue
            heads = pl.read_parquet(head_dir / f"{prefix}_{end}.parquet")
            frame = frame.join(
                heads,
                on=cohort.IDENTITY,
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            if frame[joint].null_count():
                raise ValueError(f"Missing chronological {prefix} forecast")
        if exact_hurdle:
            column = "hurdle_direct" if direct_hurdle else "hurdle_mixture"
            heads = pl.scan_parquet(exact_hurdle).select(
                *cohort.IDENTITY, pl.col(column).alias("hurdle_score")
            )
            frame = (
                frame.lazy()
                .join(
                    heads,
                    on=cohort.IDENTITY,
                    how="left",
                    validate="1:1",
                    maintain_order="left",
                )
                .collect()
            )
            if frame["hurdle_score"].null_count():
                raise ValueError("Missing pre-month exact-change forecast")
        if grade_allocation:
            prefix = (
                "allocation_base_" if historical_allocation else "allocation_model_"
            )
            heads = pl.scan_parquet(grade_allocation).select(
                *cohort.IDENTITY,
                "allocation_total",
                "allocation_retained",
                "allocation_siblings",
                pl.col(prefix + "share").alias("allocation_share"),
                pl.col(prefix + "amount").alias("allocation_amount"),
            )
            frame = (
                frame.lazy()
                .join(
                    heads,
                    on=cohort.IDENTITY,
                    how="left",
                    validate="1:1",
                    maintain_order="left",
                )
                .collect()
            )
            if frame["allocation_siblings"].null_count():
                raise ValueError("Missing pre-month grade allocation")
        if market_links or family_pressure:
            from scripts.onset_yard_activity import CROP, KEY

            ids = cohort.IDENTITY
            keys = pl.scan_parquet(source_dir / "market_keys.parquet").select(
                *ids, *CROP
            )
            prefix = "link_shuffled_" if shuffled_links else "link_learned_"
            if family_pressure:
                prefix = "family_relative_"
            links = pl.scan_parquet(family_pressure or market_links).select(
                *KEY, pl.selectors.starts_with(prefix)
            )
            frame = (
                frame.lazy()
                .join(keys, on=ids, how="left", validate="1:1", maintain_order="left")
                .join(links, on=KEY, how="left", validate="m:1", maintain_order="left")
                .drop(CROP)
                .collect()
            )
        if yard_activity:
            from scripts.onset_yard_activity import attach as attach_yard

            frame = attach_yard(frame, source_dir, yard_activity)
        if vegetation:
            from scripts.onset_issued_weather import attach as attach_vegetation

            frame = attach_vegetation(frame, source_dir, vegetation)
            if vegetation_control:
                frame = frame.drop("vegetation_level", "vegetation_change")
        if transfer_scores:
            from scripts.onset_legacy_transfer import attach

            frame = attach(frame, source_dir, transfer_scores)
        if weather_scores:
            from scripts import onset_issued_weather as weather

            frame = weather.attach(frame, source_dir, weather_scores).with_columns(
                pl.col("weather_morning_rain")
                .is_not_null()
                .cast(pl.UInt8)
                .alias("weather_available")
            )
            if weather_location_only:
                frame = frame.drop(*weather.FIELDS)
        if catchment_scores:
            from scripts import onset_catchment_rain as catchment

            frame = catchment.attach(
                frame, source_dir, catchment_scores, catchment_count_only
            )
        if market_scenarios:
            config = cohort.prep.bf.load_config()
            first, last = frame["d"].min(), frame["d"].max()
            reports = (
                pl.scan_parquet(directory / "peer_history.parquet")
                .filter(pl.col("d").is_between(first - 56, last))
                .select(*cohort.IDENTITY, "commodity", *scenarios.LEVELS)
                .collect()
            )
            trials = scenarios.replay(
                reports,
                first,
                last,
                config["surplus_cs"],
                config["cross_section"]["min_n_comm_day"],
            )
            frame = frame.join(
                trials,
                on=cohort.IDENTITY,
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            if frame["scenario_peer_count"].null_count():
                raise ValueError(
                    "Historical scenarios missing for eligible forecast row"
                )
        if component_dir:
            heads = pl.read_parquet(component_dir / f"components_{end}.parquet")
            frame = frame.join(
                heads,
                on=cohort.IDENTITY,
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            if frame["component_local"].null_count():
                raise ValueError("Missing mechanism forecasts for eligible rows")
        if categories:
            # These columns describe the feature-day row. Do not read any outcome columns.
            metadata = pl.scan_parquet(directory / "pairs.parquet").select(
                *cohort.IDENTITY, *categories
            )
            frame = (
                frame.lazy()
                .join(
                    metadata,
                    on=cohort.IDENTITY,
                    how="left",
                    validate="1:1",
                    maintain_order="left",
                )
                .collect()
            )
            if any(frame[key].null_count() for key in categories):
                raise ValueError("Missing feature-day market category")
        if seasonal:
            design, _ = legacy.add_prior_year_profiles(
                frame.lazy(),
                pl.scan_parquet(source_dir / "market_keys.parquet"),
                pl.scan_parquet(directory / "legacy_season.parquet"),
            )
            return design.collect()
        return frame

    march = read(cohort.APRIL_START)
    april = read(cohort.MAY_START)
    if full_march:
        fit, calibration = march, april
    else:
        fit = march.filter(pl.col("date") < FIT_END)
        calibration = march.filter(pl.col("date") >= FIT_END)
    features = [c for c in fit.columns if c not in ("date", "y", *cohort.IDENTITY)]
    numeric = [
        name
        for name in features
        if name not in categories
        and not name.startswith(
            (
                "scenario_",
                "component_",
                "transfer_",
                "weather_",
                "seq_",
                "movement_",
                "yard_",
                "family_relative_",
                "vegetation_",
                "link_",
                "allocation_",
                "hurdle_",
            )
        )
    ]
    x = fit.select(features).to_pandas()
    y = fit["y"].to_numpy()
    published = json.loads(benchmark.read_text())["models"][
        "prior_year_season" if seasonal else "control"
    ]
    fixed = published if full_march else published["selected"]
    light = LGBMClassifier(
        **{
            **cohort.stack.default_params(3),
            "num_leaves": fixed["num_leaves"],
            "n_estimators": 180,
            "min_child_samples": 250,
        }
    ).fit(x[numeric], y, categorical_feature=["rule_state", "weekday"])
    cat_x, cat_y = x, y
    if february_dir:
        if market_categories or market_scenarios or component_dir:
            raise ValueError(
                "The February fold supports the baseline or seasonal feature set"
            )
        earlier = read(cohort.MARCH_START, february_dir)
        if earlier["date"].max() >= fit["date"].min():
            raise ValueError(
                "The February fold overlaps the original stack training dates"
            )
        extended = pl.concat([earlier, fit])
        cat_x = extended.select(features).to_pandas()
        cat_y = extended["y"].to_numpy()
    blend_light = light
    if expand_lightgbm:
        if not february_dir:
            raise ValueError("Expanding LightGBM training requires the February fold")
        blend_light = LGBMClassifier(**light.get_params()).fit(
            cat_x[numeric], cat_y, categorical_feature=["rule_state", "weekday"]
        )
    cat = CatBoostClassifier(
        iterations=360,
        depth=6,
        learning_rate=0.06,
        random_seed=124,
        thread_count=3,
        verbose=False,
        allow_writing_files=False,
    ).fit(cat_x, cat_y, cat_features=categories)

    def scores(frame):
        values = frame.select(features).to_pandas()
        light_scores = blend_light.predict_proba(
            values[numeric], num_iteration=fixed["trees"]
        )[:, 1]
        return light_scores, {
            trees: cat.predict_proba(values, ntree_end=trees, thread_count=3)[:, 1]
            for trees in (120, 240, 360)
        }

    light_cal, cat_cal = scores(calibration)
    candidates = []
    for trees in cat_cal:
        for share in (0.25, 0.5, 0.75, 1.0):
            score = (1 - share) * light_cal + share * cat_cal[trees]
            cuts, f1 = choose_gate_thresholds(
                calibration["y"].to_numpy(), score, calibration["rule_state"].to_numpy()
            )
            candidates.append(dict(trees=trees, share=share, cuts=cuts, f1=f1))
    candidate = max(candidates, key=lambda x: x["f1"])

    control, alternative = (light_cal, cat_cal) if full_march else scores(april)
    score = (1 - candidate["share"]) * control + candidate["share"] * alternative[
        candidate["trees"]
    ]
    if expand_lightgbm:
        control = light.predict_proba(
            april.select(numeric).to_pandas(), num_iteration=fixed["trees"]
        )[:, 1]
    results = {}
    for name, values, cuts in [
        ("control", control, fixed["gate_thresholds"]),
        ("blend", score, candidate["cuts"]),
    ]:
        cutoff = alert_thresholds(april["rule_state"].to_numpy(), cuts)
        labels = april["y"].to_numpy()
        results[name] = f1_metrics(labels, values, cutoff)
        results[name]["pr_auc"] = float(average_precision_score(labels, values))
    if (
        fixed["mode"] != "gate"
        or abs(results["control"]["f1"] - published["f1"]) > 1e-12
    ):
        raise ValueError(
            "The April comparison failed to reproduce its published matched control"
        )
    incidence = {}
    if crop_incidence:
        if full_march:
            raise ValueError("Crop-incidence calibration requires March selection")
        from scripts.onset_crop_incidence import replay

        selected_cal = (1 - candidate["share"]) * light_cal + candidate[
            "share"
        ] * cat_cal[candidate["trees"]]
        incidence = {
            "crop_incidence": replay(
                calibration, april, selected_cal, score, crop_incidence
            )
        }
    for event_name, event_path in [
        ("harvest_advisory", harvest_events),
        ("procurement_announced", procurement_events),
    ]:
        if event_path is None:
            continue
        if full_march:
            raise ValueError("Select advisory adjustments on March only")
        from scripts.onset_harvest_advisory import replay as replay_harvest

        selected_cal = (1 - candidate["share"]) * light_cal + candidate[
            "share"
        ] * cat_cal[candidate["trees"]]
        incidence[event_name] = replay_harvest(
            calibration,
            april,
            selected_cal,
            score,
            candidate["cuts"],
            directory,
            event_path,
        )
    if decisions_output:
        if full_march:
            raise ValueError(
                "Export decisions from a model and thresholds fixed before April"
            )
        decisions = score >= alert_thresholds(
            april["rule_state"].to_numpy(), candidate["cuts"]
        )
        april.select(*cohort.IDENTITY, "date").with_columns(
            pl.Series("alert", decisions)
        ).write_parquet(decisions_output)
    stability = {}
    if threshold_stability:
        if full_march:
            raise ValueError("Threshold stability requires a subsequent replay window")
        selected_scores = (1 - candidate["share"]) * light_cal + candidate[
            "share"
        ] * cat_cal[candidate["trees"]]
        days = calibration["date"].to_numpy()
        gates = calibration["rule_state"].to_numpy()
        labels = calibration["y"].to_numpy()
        # Leave whole calibration days out; the blend and every cut are fixed before April.
        by_day = {}
        for day in np.unique(days):
            take = days != day
            cuts, _ = choose_gate_thresholds(
                labels[take], selected_scores[take], gates[take]
            )
            by_day[str(day)[:10]] = cuts

        def median_cut(group):
            middle = np.median(
                [
                    np.inf if cuts.get(group) is None else cuts[group]
                    for cuts in by_day.values()
                ]
            )
            return float(middle) if np.isfinite(middle) else None

        stable = {g: median_cut(g) for g in candidate["cuts"]}
        cutoff = alert_thresholds(april["rule_state"].to_numpy(), stable)
        stability = {
            "threshold_stability": {
                "leave_date_out_cuts": by_day,
                "median_cuts": stable,
                "april": f1_metrics(april["y"].to_numpy(), score, cutoff),
            }
        }
    if coverage_output:
        from scripts.onset_error_coverage import screen

        thresholds = alert_thresholds(april["rule_state"].to_numpy(), candidate["cuts"])
        coverage = screen(
            april,
            score >= thresholds,
            pl.scan_parquet(directory / "market_keys.parquet"),
        )
        coverage_output.write_text(
            json.dumps(coverage, indent=2, allow_nan=False) + "\n"
        )
    return {
        "task": "National Track 1A next-day glut onset",
        "stack_training": "March 2–31, 2026" if full_march else "March 2–21, 2026",
        "selection": "April 2–30, 2026" if full_march else "March 22–31, 2026",
        "development_replay": "April 2–30, 2026",
        "selected_blend": candidate,
        "selection_control_f1": fixed["f1"],
        "selection_prefers_blend": candidate["f1"] > fixed["f1"],
        "april_results": results,
        **({"catboost_categories": categories} if categories else {}),
        **(
            {
                "historical_weeks": 8,
                "replay_rows_with_peer_history": int(
                    (april["scenario_peer_count"] > 0).sum()
                ),
                "replay_rows_with_local_changes": int(
                    (april["scenario_moved_count"] > 0).sum()
                ),
            }
            if market_scenarios
            else {}
        ),
        **(
            {"component_heads": ["local", "peers", "interaction"]}
            if component_dir
            else {}
        ),
        **(
            {
                "additional_catboost_training": "February 2–28, 2026",
                "additional_rows": earlier.height,
                "additional_onsets": int(earlier["y"].sum()),
            }
            if february_dir
            else {}
        ),
        **(
            {"additional_lightgbm_training": "February 2–28, 2026"}
            if expand_lightgbm
            else {}
        ),
        **(
            {"legacy_transfer_april_coverage": april["transfer_joint"].count()}
            if transfer_scores
            else {}
        ),
        **(
            {
                "weather_april_coverage": int(april["weather_available"].sum()),
                "weather_april_market_coordinates": int(
                    april["weather_market_coordinates"].sum()
                ),
                "weather_location_only": weather_location_only,
            }
            if weather_scores
            else {}
        ),
        **(
            {
                "catchment_count_only": catchment_count_only,
                "april_rows_with_peer_cells": int(
                    (april["weather_peer_cells"] > 0).sum()
                ),
            }
            if catchment_scores
            else {}
        ),
        **({"sequence_calendar_days": 21} if sequence_dir else {}),
        **({"joint_movement_cells": 25} if movement_dir else {}),
        **(
            {"april_with_other_yard_crops": int((april["yard_other_crops"] > 0).sum())}
            if yard_activity
            else {}
        ),
        **(
            {
                "link_control": shuffled_links,
                "april_link_coverage": april.select(
                    pl.any_horizontal(
                        pl.selectors.starts_with("link_").is_not_null()
                    ).sum()
                ).item(),
            }
            if market_links
            else {}
        ),
        **(
            {
                "historical_allocation": historical_allocation,
                "april_rows_with_siblings": int(
                    (april["allocation_siblings"] > 0).sum()
                ),
            }
            if grade_allocation
            else {}
        ),
        **(
            {
                "exact_change_auxiliary": "direct" if direct_hurdle else "mixture",
                "auxiliary_tree_budget": 480,
            }
            if exact_hurdle
            else {}
        ),
        **(
            {"april_family_coverage": april["family_relative_price"].count()}
            if family_pressure
            else {}
        ),
        **(
            {
                "vegetation_control": vegetation_control,
                "april_vegetation_coverage": april["vegetation_site"].count(),
            }
            if vegetation
            else {}
        ),
        **stability,
        **incidence,
        "fresh_test": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seasonal",
        action="store_true",
        help="Use prior-year profiles built by the seasonal benchmark",
    )
    parser.add_argument(
        "--full-march",
        action="store_true",
        help="Train on all March dates and select settings on April",
    )
    parser.add_argument(
        "--market-categories",
        action="store_true",
        help="Include the day-of-report market and commodity categories in CatBoost",
    )
    parser.add_argument(
        "--market-scenarios",
        action="store_true",
        help="Replay the previous eight matching weekdays in CatBoost",
    )
    parser.add_argument(
        "--component-dir",
        type=Path,
        help="Use prior-fitted local and peer mechanism forecasts",
    )
    parser.add_argument(
        "--coverage-output",
        type=Path,
        help="Audit April error coverage by state and commodity",
    )
    parser.add_argument(
        "--february-dir",
        type=Path,
        help="Add February out-of-sample forecasts to CatBoost training",
    )
    parser.add_argument(
        "--expand-lightgbm",
        action="store_true",
        help="Also add February to LightGBM blend training",
    )
    parser.add_argument(
        "--transfer-scores",
        type=Path,
        help="Use forecasts trained on the earlier market/crop archive",
    )
    parser.add_argument(
        "--weather-scores",
        type=Path,
        help="Market-day GFS forecasts issued before local day end",
    )
    parser.add_argument(
        "--weather-location-only",
        action="store_true",
        help="Use only the matched geographic coverage indicators",
    )
    parser.add_argument(
        "--catchment-scores",
        type=Path,
        help="Issued rain forecasts for nearby same-crop markets",
    )
    parser.add_argument(
        "--catchment-count-only",
        action="store_true",
        help="Use only the geographic peer count as the matched control",
    )
    parser.add_argument(
        "--threshold-stability",
        action="store_true",
        help="Replay median leave-one-March-day-out cuts for the same selected model",
    )
    parser.add_argument(
        "--sequence-dir",
        type=Path,
        help="Use pre-month temporal convolution predictions in CatBoost",
    )
    parser.add_argument(
        "--decisions-output",
        type=Path,
        help="Export the March-selected April decisions without labels",
    )
    parser.add_argument(
        "--crop-incidence",
        type=Path,
        help="Calibrate the selected blend with pre-month crop-day incidence forecasts",
    )
    parser.add_argument(
        "--movement-dir",
        type=Path,
        help="Add pre-month joint rank movement distribution heads to CatBoost",
    )
    parser.add_argument(
        "--yard-activity",
        type=Path,
        help="Other crops in the same yard on the feature day",
    )
    parser.add_argument("--market-links", type=Path)
    parser.add_argument("--shuffled-links", action="store_true")
    parser.add_argument("--harvest-events", type=Path)
    parser.add_argument("--grade-allocation", type=Path)
    parser.add_argument("--historical-allocation", action="store_true")
    parser.add_argument("--exact-hurdle", type=Path)
    parser.add_argument("--direct-hurdle", action="store_true")
    parser.add_argument("--procurement-events", type=Path)
    parser.add_argument("--family-pressure", type=Path)
    parser.add_argument("--vegetation", type=Path)
    parser.add_argument("--vegetation-control", action="store_true")
    args = parser.parse_args()
    if args.family_pressure and args.market_links:
        parser.error("Run each peer comparison separately")
    if args.catchment_count_only and not args.catchment_scores:
        parser.error("--catchment-count-only requires --catchment-scores")
    if args.weather_location_only and not args.weather_scores:
        parser.error("--weather-location-only requires --weather-scores")
    output = run(
        args.work_dir,
        args.benchmark,
        args.seasonal,
        args.full_march,
        args.market_categories,
        args.market_scenarios,
        args.component_dir,
        args.coverage_output,
        args.february_dir,
        args.expand_lightgbm,
        args.transfer_scores,
        args.weather_scores,
        args.weather_location_only,
        args.catchment_scores,
        args.catchment_count_only,
        args.threshold_stability,
        args.sequence_dir,
        args.decisions_output,
        args.crop_incidence,
        args.movement_dir,
        args.yard_activity,
        args.market_links,
        args.shuffled_links,
        args.harvest_events,
        args.grade_allocation,
        args.historical_allocation,
        args.exact_hurdle,
        args.direct_hurdle,
        args.procurement_events,
        args.family_pressure,
        args.vegetation,
        args.vegetation_control,
    )
    args.output.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n")
    print(output["april_results"])
