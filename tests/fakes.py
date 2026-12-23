"""Offline stand-in for ``EntsoePandasClient``: synthetic data with ENTSO-E's quirks."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import requests
from entsoe.exceptions import InvalidBusinessParameterError, NoMatchingDataError, PaginationError

AREA_TZ = {
    "CZ": "Europe/Prague",
    "DE_LU": "Europe/Berlin",
    "AT": "Europe/Vienna",
    "PL": "Europe/Warsaw",
    "SK": "Europe/Bratislava",
    "HU": "Europe/Budapest",
}
GO_LIVE_15MIN = pd.Timestamp("2025-10-01", tz="Europe/Prague").tz_convert("UTC")


def http_error(status: int) -> requests.HTTPError:
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f"{status} error", response=resp)


class FakeEntsoeClient:
    """Returns synthetic frames shaped like entsoe-py's, and records every call.

    ``fail`` maps a method name to a list of exceptions raised (in order) before succeeding.
    """

    def __init__(
        self, fail: dict[str, list[Exception]] | None = None, paginate_over_days: int | None = None
    ) -> None:
        self.calls: Counter[str] = Counter()
        self.windows: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
        self.fail = {k: list(v) for k, v in (fail or {}).items()}
        self.paginate_over_days = paginate_over_days
        self.mixed_generation = False

    def _record(self, method: str, start: pd.Timestamp, end: pd.Timestamp) -> None:
        self.calls[method] += 1
        self.windows.append((method, start, end))
        pending = self.fail.get(method)
        if pending:
            raise pending.pop(0)

    @staticmethod
    def _index(area: str, start: pd.Timestamp, end: pd.Timestamp, freq: str) -> pd.DatetimeIndex:
        tz = AREA_TZ.get(area, "Europe/Prague")
        return pd.date_range(start, end, freq=freq, inclusive="left").tz_convert(tz)

    def query_day_ahead_prices(
        self, area: str, start: pd.Timestamp, end: pd.Timestamp, **_: Any
    ) -> pd.Series:
        self._record("query_day_ahead_prices", start, end)
        # like entsoe-py: native resolution, local tz; we also pad a day either side to check
        # that the fetcher clips to the chunk.
        s0, e0 = start - pd.Timedelta(days=1), end + pd.Timedelta(days=1)
        parts = []
        if s0 < GO_LIVE_15MIN:
            parts.append(self._index(area, s0, min(e0, GO_LIVE_15MIN), "h"))
        if e0 > GO_LIVE_15MIN:
            parts.append(self._index(area, max(s0, GO_LIVE_15MIN), e0, "15min"))
        idx = parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]
        rng = np.random.default_rng(0)
        return pd.Series(50 + 20 * rng.standard_normal(len(idx)), index=idx)

    def query_load_forecast(
        self, area: str, start: pd.Timestamp, end: pd.Timestamp, **_: Any
    ) -> pd.DataFrame:
        self._record("query_load_forecast", start, end)
        idx = self._index(area, start, end, "15min")
        return pd.DataFrame({"Forecasted Load": np.full(len(idx), 7000.0)}, index=idx)

    def query_generation(
        self, area: str, start: pd.Timestamp, end: pd.Timestamp, **_: Any
    ) -> pd.DataFrame:
        self._record("query_generation", start, end)
        if self.mixed_generation and start.month != (end - pd.Timedelta("1ns")).month:
            # entsoe-py splits at UTC month starts and fails to concat flat + MultiIndex parts
            raise NotImplementedError(
                "Can only union MultiIndex with MultiIndex or Index of tuples"
            )
        if self.mixed_generation and (end - start) < pd.Timedelta(days=1):
            idx = self._index(area, start, end, "h")
            return pd.DataFrame({"Solar": np.ones(len(idx))}, index=idx)
        idx = self._index(area, start, end, "h")
        cols = pd.MultiIndex.from_tuples(
            [("Solar", "Actual Aggregated"), ("Hydro Pumped Storage", "Actual Consumption")]
        )
        return pd.DataFrame(np.ones((len(idx), 2)), index=idx, columns=cols)

    def query_net_transfer_capacity_dayahead(
        self, a: str, b: str, start: pd.Timestamp, end: pd.Timestamp, **_: Any
    ) -> pd.Series:
        self._record("query_net_transfer_capacity_dayahead", start, end)
        raise InvalidBusinessParameterError

    def query_scheduled_exchanges(
        self, a: str, b: str, start: pd.Timestamp, end: pd.Timestamp, **_: Any
    ) -> pd.Series:
        self._record("query_scheduled_exchanges", start, end)
        raise NoMatchingDataError

    def query_unavailability_of_generation_units(
        self, area: str, start: pd.Timestamp, end: pd.Timestamp, **_: Any
    ) -> pd.DataFrame:
        self._record("query_unavailability_of_generation_units", start, end)
        if self.paginate_over_days and end - start > pd.Timedelta(days=self.paginate_over_days):
            raise PaginationError("too many documents")
        created = pd.DatetimeIndex([start + pd.Timedelta(hours=1)], name="created_doc_time")
        return pd.DataFrame(
            {
                "mrid": [f"m-{start:%Y%m%d}"],
                "plant_type": ["Fossil Gas"],
                "start": [start + pd.Timedelta(days=1)],
                "end": [start + pd.Timedelta(days=2)],
                "avail_qty": ["0"],
                "nominal_power": [400.0],
            },
            index=created.tz_convert("Europe/Prague"),
        )
