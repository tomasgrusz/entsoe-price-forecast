"""Publication-time rules: when did each raw value become public?

Every feature for delivery day D may only use data with ``available_at <= issue_time(D)``,
where ``issue_time(D) = D-1 11:00 Europe/Prague`` (SDAC gate closure 12:00 minus a one-hour
margin). The feature builder masks anything published later and records, for every feature
cell, the latest ``available_at`` it used (its *provenance*); :func:`check_no_leakage` verifies
that provenance and is run on every build.

ENTSO-E doesn't expose publication timestamps for time series, so ``available_at`` follows a
rule per series: "value for delivery day X is public at local time T on day X + offset".
Defaults (overridable in config under ``availability``):

=====================  ===========  ======================================================
series                 rule         basis
=====================  ===========  ======================================================
da_prices              X-1 13:00    SDAC results ~12:45 CET, on ENTSO-E shortly after
load_forecast          X-1 10:00    Reg. 543/2013 art. 6.1(b): 2 h before gate closure
wind_solar_forecast    X-1 10:00    ASSUMPTION: legal deadline is 18:00 X-1 (art. 14.1(d)),
                                    but TSOs publish in the morning
generation_forecast    X-1 10:00    ASSUMPTION, as above (art. 14.1(c))
ntc_dayahead           X-1 10:00    art. 11.1(a)
load_actual            X+1 06:00    1 h after each period (art. 6.1(a)); a whole day is
                                    treated as complete the next morning, so at issue time
                                    D-2 is the latest usable day (as the brief requires)
generation_actual      X+1 06:00    as load_actual
scheduled_exchanges    X+1 06:00    totals include intraday trades, final after delivery
installed_capacity     X-7 00:00    published a week before the year starts
=====================  ===========  ======================================================

Outage notices (``unavailability_generation``) carry their own publication time
(``created_doc_time``), used directly.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from damf.timeutils import UTC


class PublicationRule(BaseModel):
    """Value for local delivery day X is public at ``local_time`` on day ``X + day_offset``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    day_offset: int
    local_time: dt.time

    def available_at(self, delivery_start: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
        """``available_at`` (UTC) for each delivery period start (UTC index)."""
        local_day = delivery_start.tz_convert(tz).normalize().tz_localize(None)
        when = (
            local_day
            + pd.Timedelta(days=self.day_offset)
            + pd.Timedelta(hours=self.local_time.hour, minutes=self.local_time.minute)
        )
        # publication times are daytime, so never ambiguous or nonexistent across DST
        return when.tz_localize(tz, ambiguous="raise", nonexistent="raise").tz_convert(UTC)


def _r(day_offset: int, hh: int, mm: int = 0) -> PublicationRule:
    return PublicationRule(day_offset=day_offset, local_time=dt.time(hh, mm))


DEFAULT_RULES: dict[str, PublicationRule] = {
    "da_prices": _r(-1, 13),
    "load_forecast": _r(-1, 10),
    "wind_solar_forecast": _r(-1, 10),
    "generation_forecast": _r(-1, 10),
    "ntc_dayahead": _r(-1, 10),
    "load_actual": _r(1, 6),
    "generation_actual": _r(1, 6),
    "scheduled_exchanges": _r(1, 6),
    "installed_capacity": _r(-7, 0),
}


def issue_times(
    delivery_dates: Iterable[dt.date] | pd.DatetimeIndex,
    day_offset: int,
    local_time: dt.time,
    tz: str,
) -> pd.DatetimeIndex:
    """Issue time (UTC) for each delivery date: ``date + day_offset`` at ``local_time``."""
    days = pd.DatetimeIndex(pd.to_datetime(list(delivery_dates))).normalize()
    if days.tz is not None:
        raise ValueError("delivery dates must be naive calendar dates")
    when = (
        days
        + pd.Timedelta(days=day_offset)
        + pd.Timedelta(hours=local_time.hour, minutes=local_time.minute)
    )
    return when.tz_localize(tz, ambiguous="raise", nonexistent="raise").tz_convert(UTC)


def check_no_leakage(provenance: pd.DataFrame, issue_time: pd.Series) -> pd.DataFrame:
    """All feature cells whose inputs were published after the row's issue time.

    ``provenance`` holds, per row and feature, the latest ``available_at`` of the data used
    (NaT where no time-dependent data was used, e.g. calendar features). Returns an empty frame
    when there is no leakage.
    """
    if not provenance.index.equals(issue_time.index):
        raise ValueError("provenance and issue_time must share the same index")
    issue = issue_time.to_numpy()
    bad_rows: list[int] = []
    bad_cols: list[str] = []
    for col in provenance.columns:
        p = provenance[col].to_numpy()
        hit = np.flatnonzero(~pd.isna(p) & (p > issue))
        bad_rows.extend(hit)
        bad_cols.extend([col] * len(hit))
    if not bad_rows:
        return pd.DataFrame(columns=["row", "feature", "available_at", "issue_time"])
    rows = np.asarray(bad_rows, dtype=np.intp)
    return pd.DataFrame(
        {
            "row": provenance.index[rows],
            "feature": bad_cols,
            "available_at": [
                provenance[c].iloc[int(r)] for c, r in zip(bad_cols, rows, strict=True)
            ],
            "issue_time": issue_time.iloc[rows].to_numpy(),
        }
    )
