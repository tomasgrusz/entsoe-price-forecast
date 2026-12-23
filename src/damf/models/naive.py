"""Naive benchmarks: the same period yesterday, a week ago, or the standard weekly mix."""

from __future__ import annotations

import pandas as pd

from damf.models.base import Forecaster, register


class _Naive(Forecaster):
    parallel_days = False

    def lag_column(self, day: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def predict(self, day: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"point": self.lag_column(day)}, index=day.index)


@register("naive_d1")
class NaiveD1(_Naive):
    """price[D-1, p]."""

    def lag_column(self, day: pd.DataFrame) -> pd.Series:
        return day[f"price_{self.cfg.zones.target}_d1"]


@register("naive_d7")
class NaiveD7(_Naive):
    """price[D-7, p]."""

    def lag_column(self, day: pd.DataFrame) -> pd.Series:
        return day[f"price_{self.cfg.zones.target}_d7"]


@register("naive_mix")
class NaiveMix(_Naive):
    """D-7 for Monday, Saturday and Sunday, D-1 otherwise (the standard EPF naive benchmark)."""

    def lag_column(self, day: pd.DataFrame) -> pd.Series:
        z = self.cfg.zones.target
        weekly = day["delivery_date"].dt.day_of_week.isin([0, 5, 6])
        return day[f"price_{z}_d7"].where(weekly, day[f"price_{z}_d1"])
