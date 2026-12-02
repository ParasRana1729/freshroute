"""Fit chronological temporal convolutions on exact calendar-day entity histories.

Use torch==2.15.0 CPU. Build months 2, 3 and 4 into one output directory,
using the January-clipped February preparation for month 2 and the canonical
February-clipped development cache for months 3 and 4. Use a separate output
directory for --enriched. Supply that directory to benchmark_onset_blend
with --sequence-dir, --seasonal, --february-dir and --expand-lightgbm.
For the March-selected replay use onset_legacy_season_metrics.json as the
benchmark. For April selection add --full-march and use onset_full_legacy_metrics.json.
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

DAYS = 21
COLS = ["p_arr", "p_price", "log_arrival", "log_price"]
OUTPUT = ["seq_joint", "seq_arrival", "seq_price"]


class CalendarHistory:
    def __init__(self, records, extra=()):
        records = records.sort("entity", "d")
        self.entities, ids = np.unique(
            records["entity"].to_numpy(), return_inverse=True
        )
        ds = records["d"].to_numpy()
        self.stride = int(ds.max() - ds.min()) + DAYS + 1
        self.start = int(ds.min()) - DAYS
        self.keys = ids * self.stride + (ds - self.start)
        if np.any(np.diff(self.keys) <= 0):
            raise ValueError("Duplicate historical entity/day")
        x = records.select(*COLS, *extra).to_numpy().astype(np.float32)
        x[:, 2:4] /= 8.0
        # Index zero is an absent report; the final channel distinguishes it from observed zeros.
        self.values = np.zeros((len(records) + 1, x.shape[1] + 1), dtype=np.float32)
        self.values[1:, :-1] = x
        self.values[1:, -1] = 1

    def indices(self, rows):
        ids = np.searchsorted(self.entities, rows["entity"].to_numpy())
        if np.any(ids >= len(self.entities)) or not np.array_equal(
            self.entities[ids], rows["entity"].to_numpy()
        ):
            raise ValueError("Forecast entity missing from day-of-report history")
        keys = ids * self.stride + (rows["d"].to_numpy() - self.start)
        batches = []
        for i in range(0, len(keys), 8192):
            requested = keys[i : i + 8192, None] + np.arange(1 - DAYS, 1)
            ix = np.searchsorted(self.keys, requested).clip(max=len(self.keys) - 1)
            found = self.keys[ix] == requested
            if not found[:, -1].all():
                raise ValueError("Missing feature-day report")
            batches.append(np.where(found, ix + 1, 0).astype(np.int32))
        return np.concatenate(batches)


def trajectory_inputs(ranked, gates):
    peers = ["commodity", "d"]
    extra = [
        "arrival_margin",
        "price_margin",
        "price_spread",
        "arrival_step",
        "price_step",
        "report_gap",
    ]
    reports = ranked.select("entity", "d", "commodity", *COLS, "price_spread").sort(
        "entity", "d"
    )
    return (
        reports.with_columns(
            arrival_margin=pl.col("log_arrival")
            - pl.col("log_arrival").quantile(gates["arrival_pct_min"]).over(peers),
            price_margin=pl.col("log_price")
            .quantile(gates["price_pct_max"])
            .over(peers)
            - pl.col("log_price"),
            arrival_step=pl.col("p_arr").diff().over("entity").fill_null(0),
            price_step=pl.col("p_price").diff().over("entity").fill_null(0),
            report_gap=pl.col("d").diff().over("entity").fill_null(28).clip(0, 28) / 28,
        ).select("entity", "d", *COLS, *extra),
        extra,
    )


def build(directory, out, first, last, enriched=False):
    from scripts import benchmark_onset_cohort as cohort
    import torch
    from torch import nn

    torch.set_num_threads(3)
    torch.manual_seed(173)
    torch.use_deterministic_algorithms(True)
    config = cohort.prep.bf.load_config()
    thresholds = config["surplus_cs"]
    if enriched:
        # Use the canonical outcome definition and clipping window of this fold.
        cleaned = pl.scan_parquet(directory / "cleaned.parquet").filter(
            pl.col("date") < last
        )
        ranked = cohort.prep.cross_section(
            cleaned, min(first, cohort.MARCH_START), config, stable_ids=True
        )
        data, extra = trajectory_inputs(ranked, thresholds)
    else:
        data = (
            pl.scan_parquet(directory / "peer_history.parquet")
            .filter(pl.col("d") < int(np.datetime64(last, "D").astype(int)))
            .select("entity", "d", *COLS)
        )
        extra = []
    history = CalendarHistory(data.collect(), extra)
    channels = history.values.shape[1]
    train = (
        pl.scan_parquet(directory / "pairs.parquet")
        .filter(
            pl.col("surplus") == 0,
            pl.col("date") < first,
            (pl.col("y") == 1) | (pl.struct("entity", "d").hash(seed=173) % 5 == 0),
        )
        .select(
            "entity",
            "d",
            "y",
            pl.col("y_arr_rank") >= thresholds["arrival_pct_min"],
            pl.col("y_price_rank") <= thresholds["price_pct_max"],
        )
        .sort("d", "entity")
        .collect()
    )
    indices = history.indices(train)
    labels = torch.from_numpy(
        train.select("y", "y_arr_rank", "y_price_rank").to_numpy().astype(np.float32)
    )

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.convs = nn.Sequential(
                nn.Conv1d(channels, 24, 3),
                nn.ReLU(),
                nn.Conv1d(24, 24, 3, dilation=2),
                nn.ReLU(),
                nn.Conv1d(24, 24, 3, dilation=4),
                nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(48 + channels, 32), nn.ReLU(), nn.Linear(32, 3)
            )

        def forward(self, x):
            z = self.convs(x.transpose(1, 2))
            return self.head(torch.cat((z[:, :, -1], z.mean(2), x[:, -1, :]), dim=1))

    model = Network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(173)
    for _ in range(6):
        order = rng.permutation(len(train))
        for start in range(0, len(order), 1024):
            batch = order[start : start + 1024]
            x = torch.from_numpy(history.values[indices[batch]])
            opt.zero_grad()
            loss(model(x), labels[batch]).backward()
            opt.step()
    forecast = pl.read_parquet(
        directory / f"incumbent_{last}.parquet", columns=["entity", "d"]
    )
    fi = history.indices(forecast)
    model.eval()
    with torch.no_grad():
        probs = np.concatenate(
            [
                model(torch.from_numpy(history.values[fi[j : j + 4096]]))
                .sigmoid()
                .numpy()
                for j in range(0, len(fi), 4096)
            ]
        )
    out.mkdir(parents=True, exist_ok=True)
    forecast.with_columns(
        [pl.Series(k, probs[:, j]) for j, k in enumerate(OUTPUT)]
    ).write_parquet(out / f"sequence_{last}.parquet")
    print(
        f"Training labels through {first}: {len(train)} sampled rows; {len(fi)} forecasts through {last}",
        flush=True,
    )


if __name__ == "__main__":
    from scripts import benchmark_onset_cohort as cohort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--month", type=int, choices=[2, 3, 4], required=True)
    p.add_argument(
        "--enriched",
        action="store_true",
        help="Include market spread, physical gate margins, rank changes and reporting gap",
    )
    a = p.parse_args()
    cutoffs = [
        date(2026, 1, 31),
        cohort.MARCH_START,
        cohort.APRIL_START,
        cohort.MAY_START,
    ]
    build(
        a.work_dir, a.output_dir, cutoffs[a.month - 2], cutoffs[a.month - 1], a.enriched
    )
