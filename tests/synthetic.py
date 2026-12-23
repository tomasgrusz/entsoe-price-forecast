"""Small synthetic raw store covering both DST transitions and the 15-minute go-live."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from damf.config import AppConfig
from damf.fetchers.base import make_chunks, meta_for
from damf.storage import RawStore

START, END = pd.Timestamp("2025-02-20"), pd.Timestamp("2026-04-10")  # local dates
GO_LIVE = pd.Timestamp("2025-10-01", tz="Europe/Prague").tz_convert("UTC")
ZONES = ["CZ", "DE_LU", "AT", "PL", "SK"]


def _grid(freq: str, tz: str = "Europe/Prague") -> pd.DatetimeIndex:
    a = START.tz_localize(tz).tz_convert("UTC")
    b = (END + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
    return pd.date_range(a, b, freq=freq, inclusive="left")


def price_value(ts: pd.DatetimeIndex, zone: str) -> np.ndarray:
    """Deterministic price: a function of the UTC timestamp, so tests can recompute it."""
    k = ZONES.index(zone)
    minutes = (ts - pd.Timestamp("2025-01-01", tz="UTC")).total_seconds() / 60
    return np.asarray(50 + 10 * k + 30 * np.sin(minutes / 1440 * 2 * np.pi) + minutes / 1e5)


def _write(store: RawStore, cfg: AppConfig, series: str, key: str, df: pd.DataFrame) -> None:
    for c in make_chunks(START.date(), END.date(), "month", "Europe/Prague"):
        part = df[(df.index >= c.start) & (df.index < c.end)]
        store.write("entsoe", series, key, c.label, part, meta_for(c, "ok", len(part)))


def build_store(cfg: AppConfig) -> RawStore:
    store = RawStore(Path(cfg.data_path))
    h, q = _grid("h"), _grid("15min")
    for z in ZONES:
        # prices: hourly before go-live, 15-min after (like SDAC)
        idx = h[h < GO_LIVE].append(q[q >= GO_LIVE])
        _write(store, cfg, "da_prices", z, pd.DataFrame({"da_prices": price_value(idx, z)}, idx))
        # load forecast: hourly until mid-2025, 15-min after (TSO switch earlier than market)
        switch = pd.Timestamp("2025-06-30 22:00Z")
        idx = h[h < switch].append(q[q >= switch])
        load = 6000 + 1000 * np.cos(np.arange(len(idx)) / 24 * 2 * np.pi)
        _write(store, cfg, "load_forecast", z, pd.DataFrame({"Forecasted Load": load}, idx))
        cols = {"Solar": 500.0, "Wind Onshore": 300.0}
        if z == "DE_LU":
            cols["Wind Offshore"] = 200.0
        ws = pd.DataFrame({c: np.full(len(q), v) for c, v in cols.items()}, index=q)
        if z == "CZ":
            ws["Wind Onshore"] = np.nan  # CZ barely reports wind
        _write(store, cfg, "wind_solar_forecast", z, ws)
        notices = pd.DataFrame(
            {
                "created_doc_time": pd.to_datetime(
                    [
                        "2025-03-01 08:00Z",
                        "2025-03-10 08:00Z",
                        "2025-03-01 08:00Z",
                        "2025-03-01 08:00Z",
                    ],
                    utc=True,
                ),
                "start": pd.to_datetime(
                    [
                        "2025-03-05 10:30Z",
                        "2025-03-05 00:00Z",
                        "2025-03-05 00:00Z",
                        "2025-03-05 00:00Z",
                    ],
                    utc=True,
                ),
                "end": pd.to_datetime(
                    [
                        "2025-03-05 12:00Z",
                        "2025-03-06 00:00Z",
                        "2025-03-06 00:00Z",
                        "2025-03-06 00:00Z",
                    ],
                    utc=True,
                ),
                "avail_qty": ["100", "0", "0", "0"],
                "nominal_power": [500.0, 1000.0, 300.0, 700.0],
                "plant_type": [
                    "Nuclear",
                    "Fossil Gas",
                    "Fossil Brown coal/Lignite",
                    "Fossil Hard coal",
                ],
                "businesstype": [
                    "Planned maintenance",
                    "Planned maintenance",
                    "Unplanned outage",
                    "Planned maintenance",
                ],
                "docstatus": pd.array([None, None, None, "Cancelled"], dtype="string"),
                "mrid": ["a", "b", "c", "d"],
                "revision": [1, 1, 1, 2],
            }
        )
        mar = make_chunks(
            pd.Timestamp("2025-03-01").date(),
            pd.Timestamp("2025-03-01").date(),
            "month",
            "Europe/Prague",
        )[0]
        store.write(
            "entsoe",
            "unavailability_generation",
            z,
            mar.label,
            notices,
            meta_for(mar, "ok", len(notices)),
        )
    return store
