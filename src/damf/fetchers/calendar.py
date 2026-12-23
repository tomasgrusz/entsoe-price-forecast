"""Calendar data: public holidays per country (``holidays`` package, offline)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable

import holidays
import pandas as pd


def holiday_flags(country: str, dates: Iterable[dt.date]) -> pd.Series:
    """Boolean Series (index: the given dates) marking national public holidays."""
    dates = list(dates)
    if not dates:
        return pd.Series(dtype=bool)
    years = range(min(dates).year, max(dates).year + 1)
    cal = holidays.country_holidays(country, years=years)
    return pd.Series([d in cal for d in dates], index=dates, dtype=bool)
