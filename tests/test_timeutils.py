from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from damf.fetchers.base import make_chunks
from damf.timeutils import add_months, local_midnight_utc, to_utc


def test_to_utc_converts_aware_without_relocalizing() -> None:
    idx = pd.date_range("2024-07-01", periods=3, freq="h", tz="Europe/Prague")
    out = to_utc(idx)
    assert str(out.tz) == "UTC"
    assert out[0] == pd.Timestamp("2024-06-30 22:00", tz="UTC")


def test_to_utc_rejects_naive_without_zone() -> None:
    with pytest.raises(ValueError, match="naive"):
        to_utc(pd.Timestamp("2024-01-01 00:00"))


def test_to_utc_localizes_naive_when_zone_given() -> None:
    assert to_utc(pd.Timestamp("2024-01-01 00:00"), "Europe/Prague") == pd.Timestamp(
        "2023-12-31 23:00", tz="UTC"
    )


def test_to_utc_raises_on_ambiguous_dst_hour() -> None:
    # 02:30 on the last Sunday of October happens twice in Europe/Prague.
    with pytest.raises(Exception, match="(?i)ambiguous"):
        to_utc(pd.Timestamp("2025-10-26 02:30"), "Europe/Prague")


def test_to_utc_raises_on_nonexistent_dst_hour() -> None:
    # 02:30 on the last Sunday of March doesn't exist in Europe/Prague.
    with pytest.raises(Exception, match="(?i)nonexistent|does not exist"):
        to_utc(pd.Timestamp("2025-03-30 02:30"), "Europe/Prague")


def test_to_utc_series() -> None:
    s = pd.Series(pd.date_range("2024-01-01", periods=2, freq="h", tz="Europe/Berlin"))
    assert str(to_utc(s).dt.tz) == "UTC"
    with pytest.raises(TypeError):
        to_utc(pd.Series(["2024-01-01"]))


def test_local_midnight_around_dst() -> None:
    assert local_midnight_utc(dt.date(2025, 3, 30), "Europe/Prague") == pd.Timestamp(
        "2025-03-29 23:00", tz="UTC"
    )
    assert local_midnight_utc(dt.date(2025, 3, 31), "Europe/Prague") == pd.Timestamp(
        "2025-03-30 22:00", tz="UTC"
    )


def test_add_months_wraps_year() -> None:
    assert add_months(dt.date(2024, 12, 15), 1) == dt.date(2025, 1, 1)


def test_month_chunks_are_local_calendar_months() -> None:
    chunks = make_chunks(dt.date(2025, 3, 5), dt.date(2025, 4, 2), "month", "Europe/Prague")
    assert [c.label for c in chunks] == ["2025-03", "2025-04"]
    march = chunks[0]
    assert march.start == pd.Timestamp("2025-02-28 23:00", tz="UTC")  # CET
    assert march.end == pd.Timestamp("2025-03-31 22:00", tz="UTC")  # CEST
    assert (march.end - march.start) == pd.Timedelta(days=31) - pd.Timedelta(hours=1)
    assert chunks[1].start == march.end


def test_year_chunks() -> None:
    chunks = make_chunks(dt.date(2019, 6, 1), dt.date(2020, 1, 1), "year", "Europe/Prague")
    assert [c.label for c in chunks] == ["2019", "2020"]
    assert chunks[0].start == pd.Timestamp("2018-12-31 23:00", tz="UTC")


def test_chunks_reject_reversed_range() -> None:
    with pytest.raises(ValueError):
        make_chunks(dt.date(2024, 2, 1), dt.date(2024, 1, 1), "month", "Europe/Prague")
