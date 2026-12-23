"""Pure feature transforms: resampling, wall-clock alignment, lags, price transforms, encodings.

DST rule for "same period on an earlier day": periods are matched by **local wall-clock time**
(e.g. 14:00 on D matches 14:00 on D-1).

- The repeated hour on the last Sunday of October appears twice in the source; its wall-clock
  value is the mean of the two.
- The hour skipped on the last Sunday of March has no source value; a lag pointing at it takes
  the previous period of that day.
- On delivery days with 23/25 hours, rows are simply 23/25 periods; nothing is padded.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

FINEST = "15min"


def regularize(
    values: pd.DataFrame, available_at: pd.Series, freq: Literal["60min", "15min"]
) -> tuple[pd.DataFrame, pd.Series]:
    """Put a (possibly mixed-resolution) UTC series on a regular grid.

    Each source row covers ``[t, t + its resolution)``, where its resolution is the smaller of
    the steps to its neighbours (clipped to 15..60 min). Rows are spread over the 15-minute
    slots they cover, so hourly rows fill four slots while real gaps stay empty. The 15-minute
    grid is averaged to hourly when ``freq='60min'`` (hours with at least one slot).
    ``available_at`` follows the same path with ``max``: the latest publication of any input.
    """
    if values.empty:
        return values, available_at
    idx = values.index
    step = pd.Series(idx, index=idx).diff()
    res = pd.concat([step, step.shift(-1)], axis=1).min(axis=1)
    slot = pd.Timedelta(FINEST)
    res_ns = res.fillna(slot).to_numpy(dtype="timedelta64[ns]").astype(np.int64)
    n = np.clip(res_ns // slot.value, 1, 4).astype(int)  # 15-min slots each row covers
    rep = np.repeat(np.arange(len(idx)), n)
    offset = np.concatenate([np.arange(k) for k in n]) * slot
    grid = idx[rep] + pd.to_timedelta(offset)
    v15 = values.iloc[rep].set_axis(grid)
    a15 = available_at.iloc[rep].set_axis(grid)
    keep = ~grid.duplicated(keep="first")
    v15, a15 = v15[keep], a15[keep]
    if freq == "15min":
        return v15, a15
    hour = grid[keep].floor("h")
    return v15.groupby(hour).mean(), a15.groupby(hour).max()


def wallclock(
    values: pd.DataFrame, available_at: pd.Series, tz: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Re-index a UTC series by (local date, local wall-clock time "HH:MM").

    The duplicated autumn DST hour is averaged (values) / maxed (available_at).
    """
    local = pd.DatetimeIndex(values.index).tz_convert(tz)
    key = pd.MultiIndex.from_arrays(
        [local.tz_localize(None).normalize(), local.strftime("%H:%M")], names=["date", "time"]
    )
    v = values.set_axis(key).groupby(level=["date", "time"]).mean()
    a = available_at.set_axis(key).groupby(level=["date", "time"]).max()
    return v, a


def lag_same_period(
    wc_values: pd.DataFrame,
    wc_avail: pd.Series,
    dates: pd.Series,
    times: pd.Series,
    days: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Value at the same wall-clock time ``days`` days earlier, for each target row.

    ``dates`` (naive local midnight) and ``times`` ("HH:MM") describe the target rows. A lag
    that lands on a skipped spring-forward slot takes the previous period of the target day.
    """
    key = pd.MultiIndex.from_arrays([dates - pd.Timedelta(days=days), times])
    v = wc_values.reindex(key)
    a = wc_avail.reindex(key)
    v.index = a.index = dates.index
    day = dates.to_numpy()
    v = v.groupby(day).ffill()
    a = a.groupby(day).ffill()
    return v, a


def daily_stats(
    wc_values: pd.Series,
    wc_avail: pd.Series,
    dates: pd.Series,
    days: int,
    stats: tuple[str, ...] = ("mean", "min", "max"),
) -> tuple[pd.DataFrame, pd.Series]:
    """Daily statistics of a series over local day ``date - days``, for each target row."""
    by_day = wc_values.groupby(level="date").agg(list(stats))
    avail = wc_avail.groupby(level="date").max()
    src = dates - pd.Timedelta(days=days)
    v = by_day.reindex(src.to_numpy())
    a = avail.reindex(src.to_numpy())
    v.index = a.index = dates.index
    return v, a


def cyclical(x: pd.Series | np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    """sin/cos encoding of a periodic quantity (hour of day, day of week, day of year)."""
    angle = 2 * np.pi * np.asarray(x, dtype=float) / period
    return np.sin(angle), np.cos(angle)


class PriceTransform:
    """Variance-stabilising price transform, fitted on training data and inverted for scoring.

    - ``none``: identity.
    - ``median_mad``: ``(p - median) / MAD``.
    - ``asinh``: ``asinh((p - median) / MAD)`` (Uniejewski et al., 2018), which tames spikes
      and handles negative prices.

    MAD is scaled by 1/0.6745 so it estimates the standard deviation for normal data.
    """

    def __init__(self, kind: Literal["asinh", "median_mad", "none"] = "asinh") -> None:
        self.kind = kind
        self.median = 0.0
        self.mad = 1.0

    def fit(self, y: pd.Series | np.ndarray) -> PriceTransform:
        arr = np.asarray(y, dtype=float)
        arr = arr[~np.isnan(arr)]
        if self.kind != "none" and len(arr):
            self.median = float(np.median(arr))
            mad = float(np.median(np.abs(arr - self.median))) / 0.6745
            self.mad = mad if mad > 0 else 1.0
        return self

    def transform(self, y: pd.Series | np.ndarray) -> np.ndarray:
        z = np.asarray(y, dtype=float)
        if self.kind == "none":
            return z
        z = (z - self.median) / self.mad
        return np.arcsinh(z) if self.kind == "asinh" else z

    def inverse(self, z: pd.Series | np.ndarray) -> np.ndarray:
        y = np.asarray(z, dtype=float)
        if self.kind == "none":
            return y
        if self.kind == "asinh":
            y = np.sinh(y)
        return y * self.mad + self.median
