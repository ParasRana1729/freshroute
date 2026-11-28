"""Look up prior reports by actual calendar day, including reporting gaps."""

import numpy as np
import polars as pl

LAGS = (1, 2, 3, 5, 6, 13, 20, 27, 34, 41, 48, 55)
WEEKLY = (6, 13, 20, 27, 34, 41, 48, 55)
FEATURES = [f"calendar_{col}_{lag}" for lag in LAGS for col in ("p_arr", "p_price")]
FEATURES += ["previous_weekday_reports", "previous_weekday_glut_rate"]


class CalendarLags:
    def __init__(self, history):
        ordered = history.sort("entity", "d")
        self.entities, codes = np.unique(
            ordered["entity"].to_numpy(), return_inverse=True
        )
        days = ordered["d"].to_numpy()
        self.first = int(days.min())
        self.span = int(days.max()) - self.first + 1
        self.keys = codes * self.span + (days - self.first)
        self.ranks = {
            col: ordered[col].to_numpy() for col in ("p_arr", "p_price", "surplus")
        }

    def extract(self, entities, days):
        codes = np.searchsorted(self.entities, entities)
        known = (codes < len(self.entities)) & (
            self.entities[np.minimum(codes, len(self.entities) - 1)] == entities
        )
        offsets = days - self.first
        result = {}
        count = np.zeros(len(days), dtype="float32")
        onsets = np.zeros_like(count)
        for lag in LAGS:
            keys = codes * self.span + offsets - lag
            pos = np.searchsorted(self.keys, keys)
            pos = np.minimum(pos, len(self.keys) - 1)
            seen = (
                known & (offsets >= lag) & (offsets - lag < self.span)
                & (self.keys[pos] == keys)
            )
            for col in ("p_arr", "p_price"):
                result[f"calendar_{col}_{lag}"] = np.where(
                    seen, self.ranks[col][pos], np.nan
                ).astype("float32")
            if lag in WEEKLY:
                active = seen & np.isfinite(self.ranks["surplus"][pos])
                count += active
                onsets += active & (self.ranks["surplus"][pos] == 1)
        result["previous_weekday_reports"] = count
        result["previous_weekday_glut_rate"] = np.divide(
            onsets, count, out=np.full_like(count, np.nan), where=count > 0
        )
        return result


def load(directory, exclusive_end):
    from datetime import date

    end = (exclusive_end - date(1970, 1, 1)).days
    history = (
        pl.scan_parquet(directory / "peer_history.parquet")
        .filter(pl.col("d") < end)
        .select("entity", "d", "p_arr", "p_price", "surplus")
        .collect()
    )
    return CalendarLags(history)
