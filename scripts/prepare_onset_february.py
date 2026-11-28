"""Build out-of-sample February stack inputs with clipping and training through January."""

import argparse
from datetime import date
from pathlib import Path

from scripts import benchmark_onset_cohort as cohort
from scripts import benchmark_onset_neural_stack as neural


def build(archive, directory):
    if (directory / f"incumbent_{cohort.APRIL_START}.parquet").exists():
        raise ValueError("Use a separate directory to preserve the original March fold")
    first = date(2026, 1, 31)
    last = cohort.MARCH_START
    base, projected = cohort.prepare_sources(
        archive, directory, write_market_keys=True, end_date=last, clip_through=first
    )
    frame = neural.incumbent(base, projected, first, last, directory, False)
    frame.write_parquet(directory / f"incumbent_{last}.parquet")
    neural.rank_forecasts(projected, first, last, calibrate_epochs=True).write_parquet(
        directory / f"neural_{last}.parquet"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.archive, args.work_dir)
