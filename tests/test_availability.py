from __future__ import annotations

import datetime as dt

import pandas as pd

from damf.features.availability import DEFAULT_RULES, check_no_leakage, issue_times


def test_issue_time_is_d_minus_1_11h_local_across_dst() -> None:
    it = issue_times(
        [dt.date(2025, 3, 30), dt.date(2025, 3, 31), dt.date(2025, 10, 27)],
        -1,
        dt.time(11, 0),
        "Europe/Prague",
    )
    assert list(it) == [
        pd.Timestamp("2025-03-29 10:00Z"),  # D-1 is in CET
        pd.Timestamp("2025-03-30 09:00Z"),  # D-1 is the spring-forward day, already CEST
        pd.Timestamp("2025-10-26 10:00Z"),  # D-1 is the fall-back day, CET at 11:00
    ]


def test_price_published_d_minus_1_13h() -> None:
    idx = pd.DatetimeIndex(["2025-03-30 22:00Z", "2025-03-31 21:45Z"])  # both on 2025-03-31
    got = DEFAULT_RULES["da_prices"].available_at(idx, "Europe/Prague")
    assert (got == pd.Timestamp("2025-03-30 11:00Z")).all()  # 13:00 CEST on 2025-03-30


def test_rules_relative_to_issue_time() -> None:
    """At issue time for D: D-1 prices yes, D prices no, D forecasts yes, D-1 actuals no."""
    tz = "Europe/Prague"
    issue = issue_times([dt.date(2025, 6, 10)], -1, dt.time(11), tz)[0]

    def avail(series: str, day: str) -> pd.Timestamp:
        t = pd.Timestamp(day, tz=tz).tz_convert("UTC") + pd.Timedelta(hours=12)
        return DEFAULT_RULES[series].available_at(pd.DatetimeIndex([t]), tz)[0]

    assert avail("da_prices", "2025-06-09") <= issue
    assert avail("da_prices", "2025-06-10") > issue
    assert avail("load_forecast", "2025-06-10") <= issue
    assert avail("wind_solar_forecast", "2025-06-10") <= issue
    assert avail("load_actual", "2025-06-08") <= issue
    assert avail("load_actual", "2025-06-09") > issue


def test_check_no_leakage_flags_late_cells() -> None:
    idx = pd.RangeIndex(3)
    issue = pd.Series(pd.to_datetime(["2025-01-01 10:00Z"] * 3), index=idx)
    prov = pd.DataFrame(
        {
            "ok": pd.to_datetime(["2025-01-01 09:00Z", None, "2025-01-01 10:00Z"], utc=True),
            "late": pd.to_datetime([None, "2025-01-01 10:01Z", None], utc=True),
        },
        index=idx,
    )
    bad = check_no_leakage(prov, issue)
    assert list(bad["feature"]) == ["late"] and list(bad["row"]) == [1]
    assert check_no_leakage(prov[["ok"]], issue).empty
