"""Time helpers. Internally everything is UTC; local time is only used to define days/months.

Rule: never call ``tz_localize`` on tz-aware data. :func:`to_utc` is the only place that
localizes, and only when the caller explicitly states what a naive timestamp means.
"""

from __future__ import annotations

import datetime as dt
from typing import overload

import pandas as pd

UTC = "UTC"


@overload
def to_utc(obj: pd.Timestamp, naive_tz: str | None = None) -> pd.Timestamp: ...
@overload
def to_utc(obj: pd.DatetimeIndex, naive_tz: str | None = None) -> pd.DatetimeIndex: ...
@overload
def to_utc(obj: pd.Series, naive_tz: str | None = None) -> pd.Series: ...


def to_utc(
    obj: pd.Timestamp | pd.DatetimeIndex | pd.Series, naive_tz: str | None = None
) -> pd.Timestamp | pd.DatetimeIndex | pd.Series:
    """Convert a timestamp, index or datetime Series to UTC.

    Tz-aware input is converted with ``tz_convert``. Naive input is rejected unless
    ``naive_tz`` says which zone it is in; it is then localized with ``ambiguous='raise'`` and
    ``nonexistent='raise'`` so DST problems surface instead of being silently guessed.
    """
    if isinstance(obj, pd.Series):
        if not pd.api.types.is_datetime64_any_dtype(obj):
            raise TypeError(f"expected a datetime Series, got dtype {obj.dtype}")
        if obj.dt.tz is not None:
            return obj.dt.tz_convert(UTC)
        if naive_tz is None:
            raise ValueError("naive datetimes: pass naive_tz to say which zone they are in")
        localized = obj.dt.tz_localize(naive_tz, ambiguous="raise", nonexistent="raise")
        return localized.dt.tz_convert(UTC)
    tz = obj.tz
    if tz is not None:
        return obj.tz_convert(UTC)
    if naive_tz is None:
        raise ValueError("naive datetimes: pass naive_tz to say which zone they are in")
    return obj.tz_localize(naive_tz, ambiguous="raise", nonexistent="raise").tz_convert(UTC)


def local_midnight_utc(day: dt.date, tz: str) -> pd.Timestamp:
    """UTC instant of 00:00 local time on ``day`` (always exists in European zones)."""
    return pd.Timestamp(day).tz_localize(tz).tz_convert(UTC)


def month_start(day: dt.date) -> dt.date:
    return day.replace(day=1)


def add_months(day: dt.date, n: int) -> dt.date:
    """First day of the month ``n`` months after ``day``'s month."""
    m = day.month - 1 + n
    return dt.date(day.year + m // 12, m % 12 + 1, 1)


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=UTC)
