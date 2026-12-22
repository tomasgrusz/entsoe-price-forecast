from __future__ import annotations

import datetime as dt

import pandas as pd

from damf.config import AppConfig
from damf.fetchers.entsoe import EntsoeFetcher
from damf.quality import find_gaps, quality_report, resolution_segments
from damf.storage import RawStore
from tests.fakes import FakeEntsoeClient


def test_find_gaps_flags_missing_hours() -> None:
    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    idx = idx.delete([10, 11, 12])
    gaps = find_gaps(idx)
    assert len(gaps) == 1
    assert gaps["missing"].iloc[0] == 3
    assert gaps["start"].iloc[0] == pd.Timestamp("2024-01-01 09:00Z")


def test_resolution_switch_is_not_a_gap() -> None:
    hourly = pd.date_range(
        "2025-09-29 22:00", "2025-09-30 22:00", freq="h", tz="UTC", inclusive="left"
    )
    quarter = pd.date_range(
        "2025-09-30 22:00", "2025-10-02 22:00", freq="15min", tz="UTC", inclusive="left"
    )
    idx = hourly.append(quarter)
    assert find_gaps(idx).empty
    segs = resolution_segments(idx, "Europe/Prague")
    assert [(d, r) for d, r in segs] == [
        ("2025-09-30", pd.Timedelta("1h")),
        ("2025-10-01", pd.Timedelta("15min")),
    ]


def test_quality_report(cfg: AppConfig) -> None:
    EntsoeFetcher(cfg, client=FakeEntsoeClient()).run(  # type: ignore[arg-type]
        dt.date(2025, 9, 1),
        dt.date(2025, 10, 31),
        series=["da_prices", "scheduled_exchanges"],
        zones=["CZ"],
    )
    rep = quality_report(RawStore(cfg.data_path)).set_index(["series", "key"])
    cz = rep.loc[("da_prices", "CZ")]
    assert cz["gaps"] == 0
    assert cz["resolution"] == "1h -> 15min from 2025-10-01"
    sched = rep.loc[("scheduled_exchanges", "CZ-DE_LU")]
    assert sched["empty"] == 2 and sched["no_data_chunks"] == "2025-09..2025-10"
