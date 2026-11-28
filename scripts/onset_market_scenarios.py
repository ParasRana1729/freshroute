"""Replay historical national peer distributions with the focal report replaced."""

from dataclasses import dataclass

import numpy as np
import polars as pl

LEVELS = ["log_arrival", "log_price"]


@dataclass
class Day:
    entity: np.ndarray
    values: np.ndarray
    ordered: np.ndarray

    def locate(self, entities):
        positions = np.minimum(self.entity.searchsorted(entities), len(self.entity) - 1)
        return positions, self.entity[positions] == entities

    def replacement_ranks(self, entities, values):
        """Remove any previous observation for this entity and insert the proposed one."""
        positions, present = self.locate(entities)
        old = self.values[positions]
        n = len(self.entity) + 1 - present.astype(np.int32)
        ranks = np.empty(values.shape, dtype=np.float64)
        for i in range(2):
            proposed = values[:, i]
            left = np.searchsorted(self.ordered[:, i], proposed, side="left")
            right = np.searchsorted(self.ordered[:, i], proposed, side="right")
            left -= present & (old[:, i] < proposed)
            right -= present & (old[:, i] <= proposed)
            ranks[:, i] = (left + right + 2) / (2 * n)
        return ranks.astype(np.float32)


def index_days(reports, levels=LEVELS):
    reports = reports.sort("d", "commodity", "entity")
    days = {}
    day, commodity, entity, arrival, price = [
        reports[k].to_numpy() for k in ["d", "commodity", "entity", *levels]
    ]
    levels = np.column_stack((arrival, price))
    boundaries = np.r_[
        0,
        1 + np.flatnonzero((day[1:] != day[:-1]) | (commodity[1:] != commodity[:-1])),
        len(day),
    ]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi == lo:
            continue
        values = levels[lo:hi]
        days[int(day[lo]), int(commodity[lo])] = Day(
            entity[lo:hi], values, np.sort(values, axis=0)
        )
    return days


def replay(reports, first, last, cutoff, minimum):
    """Generate features on all current reports. Only past same-weekday scenarios enter."""
    days = index_days(reports.filter(pl.col("d").is_between(first - 56, last)))
    names = [
        "peer_joint",
        "peer_arrival",
        "peer_price",
        "moved_joint",
        "moved_arrival",
        "moved_price",
    ]
    groups = []
    for (d, crop), today in days.items():
        if d < first:
            continue
        size = len(today.entity)
        outputs = np.full((size, len(names) + 2), np.nan, dtype=np.float32)
        summed = np.zeros((size, 8), dtype=np.float64)
        for lag in range(7, 57, 7):
            historical = days.get((d + 1 - lag, crop))
            if historical is None or len(historical.entity) < minimum:
                continue

            # Tomorrow's weekday in a completed earlier week.
            def accumulate(values, valid, start, count):
                ranks = historical.replacement_ranks(today.entity, values)
                high = ranks[:, 0] >= cutoff["arrival_pct_min"]
                low = ranks[:, 1] <= cutoff["price_pct_max"]
                summed[:, start] += valid & high & low
                summed[:, start + 1] += valid & high
                summed[:, start + 2] += valid & low
                summed[:, count] += valid

            accumulate(today.values, np.ones(size, dtype=bool), 0, 6)
            before = days.get((d - lag, crop))
            if before is None:
                continue
            a, seen_a = before.locate(today.entity)
            b, seen_b = historical.locate(today.entity)
            moved = today.values + (historical.values[b] - before.values[a])
            accumulate(moved, seen_a & seen_b, 3, 7)
        for start, count in [(0, 6), (3, 7)]:
            denominator = summed[:, count : count + 1]
            np.divide(
                summed[:, start : start + 3],
                denominator,
                out=outputs[:, start : start + 3],
                where=denominator > 0,
            )
        outputs[:, 6:] = summed[:, 6:]
        groups.append((today.entity, np.full(size, d, dtype=np.int32), outputs))
    entity = np.concatenate([group[0] for group in groups])
    day = np.concatenate([group[1] for group in groups])
    outputs = np.concatenate([group[2] for group in groups])
    return pl.DataFrame(
        {
            "entity": entity,
            "d": day,
            **{
                f"scenario_{name}": outputs[:, i]
                for i, name in enumerate([*names, "peer_count", "moved_count"])
            },
        }
    ).fill_nan(None)
