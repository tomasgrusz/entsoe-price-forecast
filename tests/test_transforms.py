from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from damf.features.transforms import (
    PriceTransform,
    lag_same_period,
    regularize,
    wallclock,
)


def _avail(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(idx + pd.Timedelta(hours=1), index=idx)


def test_regularize_mixed_resolution_to_hourly() -> None:
    hourly = pd.date_range("2025-01-01 00:00", periods=2, freq="h", tz="UTC")
    quarter = pd.date_range("2025-01-01 02:00", periods=4, freq="15min", tz="UTC")
    idx = hourly.append(quarter)
    v = pd.DataFrame({"x": [10.0, 20.0, 1.0, 2.0, 3.0, 4.0]}, index=idx)
    out, a = regularize(v, _avail(idx), "60min")
    assert out["x"].tolist() == [10.0, 20.0, 2.5]
    assert a.iloc[-1] == quarter[-1] + pd.Timedelta(hours=1)  # latest input wins


def test_regularize_keeps_real_gaps() -> None:
    idx = pd.date_range("2025-01-01", periods=8, freq="15min", tz="UTC").delete([2, 3, 4, 5])
    v = pd.DataFrame({"x": np.arange(4.0)}, index=idx)
    out, _ = regularize(v, _avail(idx), "15min")
    assert len(out) == 4  # the 4 missing quarter-hours are not invented
    hourly, _ = regularize(v, _avail(idx), "60min")
    assert hourly["x"].tolist() == [0.5, 2.5]  # each hour averages only what exists


def test_regularize_spreads_hourly_over_quarters() -> None:
    idx = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC")
    out, _ = regularize(pd.DataFrame({"x": [1.0, 2.0]}, index=idx), _avail(idx), "15min")
    assert out["x"].tolist() == [1.0] * 4 + [2.0] * 4


def _rows(day: str, tz: str = "Europe/Prague") -> tuple[pd.Series, pd.Series]:
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(tz)  # next local midnight
    idx = pd.date_range(pd.Timestamp(day, tz=tz), nxt, freq="h", inclusive="left").tz_convert("UTC")
    loc = idx.tz_convert(tz)
    return (
        pd.Series(loc.tz_localize(None).normalize(), index=idx),
        pd.Series(loc.strftime("%H:%M"), index=idx),
    )


def test_wallclock_averages_repeated_autumn_hour() -> None:
    # 23:00Z..02:00Z = 01:00 CEST, 02:00 CEST, 02:00 CET, 03:00 CET
    idx = pd.date_range("2025-10-25 23:00", periods=4, freq="h", tz="UTC")
    v = pd.DataFrame({"x": [1.0, 2.0, 4.0, 5.0]}, index=idx)
    wv, _ = wallclock(v, _avail(idx), "Europe/Prague")
    assert wv.loc[(pd.Timestamp("2025-10-26"), "02:00"), "x"] == 3.0


def test_lag_across_spring_forward() -> None:
    tz = "Europe/Prague"
    src = pd.date_range("2025-03-29", "2025-04-01", freq="h", tz=tz, inclusive="left")
    src = src.tz_convert("UTC")
    v = pd.DataFrame({"x": np.arange(len(src), dtype=float)}, index=src)
    wv, wa = wallclock(v, _avail(src), tz)

    # D = spring-forward day: 23 rows, each takes the same wall time on D-1
    dates, times = _rows("2025-03-30")
    assert len(dates) == 23
    lv, _ = lag_same_period(wv, wa, dates, times, 1)
    assert lv["x"].notna().all()
    assert lv["x"].iloc[0] == wv.loc[(pd.Timestamp("2025-03-29"), "00:00"), "x"]

    # D = day after: its 02:00 points at the skipped hour -> previous period (01:00)
    dates, times = _rows("2025-03-31")
    lv, _ = lag_same_period(wv, wa, dates, times, 1)
    at2 = lv["x"][times == "02:00"].iloc[0]
    assert at2 == wv.loc[(pd.Timestamp("2025-03-30"), "01:00"), "x"]


@pytest.mark.parametrize("kind", ["asinh", "median_mad", "none"])
def test_price_transform_roundtrip(kind: str) -> None:
    y = np.array([-500.0, -10.0, 0.0, 45.0, 80.0, 120.0, 936.6])
    t = PriceTransform(kind).fit(y)  # type: ignore[arg-type]
    np.testing.assert_allclose(t.inverse(t.transform(y)), y, rtol=1e-10)


def test_asinh_compresses_spikes() -> None:
    y = np.array([40.0, 50.0, 60.0, 1000.0])
    z = PriceTransform("asinh").fit(y).transform(y)
    assert z[-1] < 10  # a 1000 EUR spike stays within a few units
