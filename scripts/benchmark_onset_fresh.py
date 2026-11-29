"""Freeze the neural stack and score a later, audited national arrival archive."""

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import lightgbm
import polars as pl

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_neural_stack as neural

DEVELOPMENT_SHA256 = "f8a4372f3c4d532cc0a1a584933b9cfded8f71a6648e4724497976bcbc0025e3"
CANDIDATE = "incumbent_plus_neural"


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def join_heads(incumbent, forecasts):
    result = incumbent.join(
        forecasts, on=cohort.IDENTITY, how="left", validate="1:1", maintain_order="left"
    )
    if result["neural_joint"].null_count():
        raise ValueError("Missing neural forecasts for eligible rows")
    return result


def freeze(directory, benchmark, frozen, first, last):
    """Select on the published development cohort and fix the test dates."""
    if first <= cohort.TEST_END + timedelta(days=1) or first >= last:
        raise ValueError(
            "Provide increasing target dates with a post-May feature window"
        )
    control_designs, designs = [], []
    for _, end in neural.WINDOWS:
        incumbent = pl.read_parquet(directory / f"incumbent_{end}.parquet")
        forecasts = pl.read_parquet(directory / f"neural_{end}.parquet")
        control_designs.append(incumbent)
        designs.append(join_heads(incumbent, forecasts))

    published = json.loads(benchmark.read_text())["validation_results"]
    frozen.mkdir(parents=True, exist_ok=True)
    payloads = {}
    for name, case_designs, filename in [
        ("incumbent", control_designs, "incumbent.txt"),
        (CANDIDATE, designs, "stack.txt"),
    ]:
        selected, fitted, features = cohort.select_model(name, *case_designs, 3)
        baseline = published[name]
        reference = {
            **baseline,
            "gate_thresholds": {
                int(k): v for k, v in baseline["gate_thresholds"].items()
            },
        }
        if selected != reference:
            raise ValueError(f"Development cache does not reproduce {name}")
        model = frozen / filename
        fitted.booster_.save_model(model, num_iteration=selected["trees"])
        payloads[name] = {
            "candidate": name,
            "model_sha256": sha256(model),
            "features": features,
            "settings": selected,
        }
    manifest = {
        **payloads[CANDIDATE],
        "control": payloads["incumbent"],
        "validation_manifest_sha256": sha256(benchmark),
        "development_archive_sha256": DEVELOPMENT_SHA256,
        "first_target_date": first.isoformat(),
        "last_target_date": last.isoformat(),
    }
    (frozen / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def merge_archive(development, fresh, destination, first, last):
    """Make an identical development prefix followed by a full later feature window."""
    if sha256(development) != DEVELOPMENT_SHA256:
        raise ValueError("Development archive does not match the published release")
    past = pl.scan_csv(development, infer_schema=False)
    future = pl.scan_csv(fresh, infer_schema=False)
    columns = past.collect_schema().names()
    if set(future.collect_schema().names()) != set(columns):
        raise ValueError("Fresh export needs the original national archive schema")
    dates = future.select(pl.col("date").str.to_date().unique()).collect()["date"]
    feature_start = first - timedelta(days=1)
    required = {
        feature_start + timedelta(days=i)
        for i in range((last - feature_start).days + 1)
    }
    if not required.issubset(set(dates)) or any(
        day is None or day <= cohort.TEST_END for day in dates
    ):
        raise ValueError(
            "Fresh export must be post-May and cover every date in the frozen window"
        )
    pl.concat([past, future.select(columns)]).sink_csv(destination)


def score_fitted(design, model_path, manifest):
    settings = manifest["settings"]
    threshold = settings["global_threshold"]
    if settings["mode"] == "gate":
        threshold = cohort.alert_thresholds(
            design["rule_state"].to_numpy(), settings["gate_thresholds"]
        )
    fitted = lightgbm.Booster(model_file=str(model_path))
    scores = fitted.predict(
        design.select(manifest["features"]).to_pandas(),
        num_iteration=settings["trees"],
        num_threads=3,
    )
    overall, per_day = cohort.summarize_test(
        design["date"].to_pandas(), design["y"].to_numpy(), scores, threshold
    )
    return {**overall, "by_target_date": per_day}


def score(frozen, development, fresh, directory, output, overlap, review):
    from scripts.onset_export_preflight import run as preflight

    manifest = json.loads((frozen / "manifest.json").read_text())
    model = frozen / "stack.txt"
    if manifest["model_sha256"] != sha256(model):
        raise ValueError("The frozen stack does not match its manifest")
    control = manifest.get("control")
    control_model = frozen / "incumbent.txt"
    if control is not None and control["model_sha256"] != sha256(control_model):
        raise ValueError("The frozen control does not match its manifest")
    first = date.fromisoformat(manifest["first_target_date"])
    last = date.fromisoformat(manifest["last_target_date"])
    directory.mkdir(parents=True, exist_ok=True)
    audit = directory / "export_preflight.json"
    preflight(
        development, overlap, fresh, review, first - timedelta(days=1), last, audit
    )
    archive = directory / "combined.csv"
    merge_archive(development, fresh, archive, first, last)
    base, projected = cohort.prepare_sources(
        archive, directory, write_market_keys=True, end_date=last
    )

    # read_frame uses strict start and end bounds on the feature date.
    start = first - timedelta(days=2)
    base_scores = cohort.score_window(base, start, last, projected=False, threads=3)
    projected_scores = cohort.score_window(
        projected, start, last, projected=True, threads=3
    )
    cat_model = cohort.fit_catboost(projected, cohort.APRIL_START, 3)
    cat = cohort.forecast_catboost(projected, cat_model, start, last)
    ordinary = cohort.design(
        "cohort+ensemble+catboost", base_scores, projected_scores, cat
    )
    heads = neural.rank_forecasts(
        projected, start, last, training_end=cohort.APRIL_START
    )
    design = join_heads(ordinary, heads)
    scored = score_fitted(design, model, manifest)
    report = {
        "task": "National Track 1A next-day glut onset",
        "chronological_test": [first.isoformat(), last.isoformat()],
        "frozen_manifest_sha256": sha256(frozen / "manifest.json"),
        "fresh_archive_sha256": sha256(fresh),
        "export_preflight_sha256": sha256(audit),
        "source_availability": "Archived reports assumed available at day end",
        "held_out": scored,
        "f1_target": cohort.F1_TARGET,
        "target_met": scored["f1"] >= cohort.F1_TARGET,
    }
    if control is not None:
        report["held_out_control"] = score_fitted(ordinary, control_model, control)
        report["f1_difference"] = scored["f1"] - report["held_out_control"]["f1"]
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fit = commands.add_parser("freeze")
    fit.add_argument("--work-dir", type=Path, required=True)
    fit.add_argument("--benchmark", type=Path, required=True)
    fit.add_argument("--frozen-dir", type=Path, required=True)
    fit.add_argument(
        "--first-target", type=date.fromisoformat, default=date(2026, 6, 2)
    )
    fit.add_argument(
        "--last-target", type=date.fromisoformat, default=date(2026, 6, 30)
    )
    test = commands.add_parser("score")
    test.add_argument("--frozen-dir", type=Path, required=True)
    test.add_argument("--development-archive", type=Path, required=True)
    test.add_argument("--overlap-archive", type=Path, required=True)
    test.add_argument("--source-review", type=Path, required=True)
    test.add_argument("--fresh-archive", type=Path, required=True)
    test.add_argument("--work-dir", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(
            args.work_dir,
            args.benchmark,
            args.frozen_dir,
            args.first_target,
            args.last_target,
        )
    else:
        score(
            args.frozen_dir,
            args.development_archive,
            args.fresh_archive,
            args.work_dir,
            args.output,
            args.overlap_archive,
            args.source_review,
        )


if __name__ == "__main__":
    main()
