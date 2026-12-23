"""Aligned, leakage-free feature table: one row per (delivery day D, delivery period p).

Columns:

- meta: ``delivery_date`` (local), ``period`` (0-based within the day), ``local_time``,
  ``issue_time`` (UTC);
- target: ``price`` (target zone, at the table's resolution; never masked);
- features, each tagged with a group (A = ENTSO-E core, B = calendar), see :data:`GROUP_A`.

Every feature goes through :meth:`_Builder.add`, which masks values published after the row's
issue time and records their provenance; :func:`check_no_leakage` runs on every build.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from damf.config import AppConfig
from damf.features.availability import DEFAULT_RULES, check_no_leakage, issue_times
from damf.features.outages import FUELS, clean_notices, unavailable_capacity
from damf.features.transforms import cyclical, daily_stats, lag_same_period, regularize, wallclock
from damf.fetchers.calendar import holiday_flags
from damf.storage import RawStore
from damf.timeutils import local_midnight_utc

log = logging.getLogger(__name__)

META = ["delivery_date", "period", "local_time", "issue_time"]
TARGET = "price"
Resolution = Literal["60min", "15min"]
# "lenient_outages": an explicitly labelled oracle experiment. Outage notices are used whenever
# their latest revision was published, even after the issue time (see damf.features.outages).
Variant = Literal["default", "lenient_outages"]
FREQ = {"60min": "h", "15min": "15min"}
NORMAL_PERIODS = {"60min": 24, "15min": 96}


@dataclass
class FeatureTable:
    """Feature table plus per-cell provenance and feature -> group mapping."""

    data: pd.DataFrame
    provenance: pd.DataFrame
    groups: dict[str, str]
    zone: str
    resolution: Resolution
    variant: Variant = "default"
    leaky: list[str] = field(default_factory=list)  # oracle features, exempt from the check

    @property
    def is_oracle(self) -> bool:
        """True if some features use data published after issue time (experiments only)."""
        return bool(self.leaky)

    @property
    def features(self) -> list[str]:
        return list(self.groups)

    def columns_for(self, groups: set[str]) -> list[str]:
        """Feature columns belonging to the given groups (for ablations)."""
        return [c for c, g in self.groups.items() if g in groups]


class LeakageError(RuntimeError):
    """A feature used data published after its row's issue time."""


class _Builder:
    def __init__(
        self,
        cfg: AppConfig,
        store: RawStore,
        zone: str,
        resolution: Resolution,
        start: dt.date,
        end: dt.date,
        variant: Variant = "default",
    ) -> None:
        self.cfg, self.store, self.zone, self.res = cfg, store, zone, resolution
        self.variant = variant
        self.tz = cfg.zones.zones[zone].timezone
        self.rules = {**DEFAULT_RULES, **cfg.availability}
        idx = pd.date_range(
            local_midnight_utc(start, self.tz),
            local_midnight_utc(end + dt.timedelta(days=1), self.tz),
            freq=FREQ[resolution],
            inclusive="left",
            name="delivery_start",
        ).as_unit("ns")
        self.idx = idx
        local = idx.tz_convert(self.tz)
        self.local = local
        self.dates = pd.Series(local.tz_localize(None).normalize(), index=idx)
        self.times = pd.Series(local.strftime("%H:%M"), index=idx)
        uniq = self.dates.drop_duplicates()
        it = issue_times(
            uniq, cfg.issue_time.day_offset, cfg.issue_time.local_time, cfg.issue_time.timezone
        )
        self.issue = self.dates.map(pd.Series(it, index=uniq.to_numpy()))
        self.cols: dict[str, pd.Series] = {}
        self.prov: dict[str, pd.Series] = {}
        self.groups: dict[str, str] = {}
        self.leaky: list[str] = []
        self._cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.Series]] = {}

    # -- inputs --------------------------------------------------------------------------

    def series(self, name: str, key: str) -> tuple[pd.DataFrame, pd.Series]:
        """Raw series on the table's grid, with ``available_at`` from its publication rule."""
        if (name, key) not in self._cache:
            raw = self.store.read("entsoe", name, key)
            if raw.empty:
                log.warning("no cached data for %s/%s: its features will be NaN", name, key)
                self._cache[(name, key)] = (
                    pd.DataFrame(index=self.idx[:0]),
                    pd.Series(index=self.idx[:0], dtype="datetime64[ns, UTC]"),
                )
            else:
                avail = pd.Series(
                    self.rules[name].available_at(pd.DatetimeIndex(raw.index), self.tz),
                    index=raw.index,
                )
                self._cache[(name, key)] = regularize(raw, avail, self.res)
        return self._cache[(name, key)]

    def add(
        self,
        name: str,
        values: pd.Series,
        avail: pd.Series | None,
        group: str,
        leaky: bool = False,
    ) -> None:
        """Register a feature, masking anything published after the row's issue time.

        ``leaky=True`` (oracle variants only) keeps late values and exempts the feature from
        the leakage check; it is recorded in the table's ``leaky`` list.
        """
        values = values.reindex(self.idx)
        if avail is None:  # known in advance (calendar)
            prov = pd.Series(pd.NaT, index=self.idx, dtype="datetime64[ns, UTC]")
        elif leaky:
            if self.variant == "default":
                raise LeakageError(f"leaky feature {name!r} requested in the default variant")
            prov = avail.reindex(self.idx)
            self.leaky.append(name)
        else:
            prov = avail.reindex(self.idx)
            late = prov > self.issue
            values = values.where(~late)
            prov = prov.where(~late)
        self.cols[name] = values.astype(float)
        self.prov[name] = prov
        self.groups[name] = group

    # -- group A -------------------------------------------------------------------------

    def target_and_price_lags(self) -> pd.Series:
        v, a = self.series("da_prices", self.zone)
        target = v.iloc[:, 0].reindex(self.idx) if len(v) else pd.Series(np.nan, index=self.idx)
        zones = [self.zone, *self.cfg.zones.neighbours]
        for z in zones:
            v, a = self.series("da_prices", z)
            if v.empty:
                continue
            wv, wa = wallclock(v, a, self.tz)
            lags = [1, 7] if z == self.zone else [1]
            for d in lags:
                lv, la = lag_same_period(wv, wa, self.dates, self.times, d)
                self.add(f"price_{z}_d{d}", lv.iloc[:, 0], la, "A")
            sv, sa = daily_stats(wv.iloc[:, 0], wa, self.dates, 1)
            stats = ["mean", "min", "max"] if z == self.zone else ["mean"]
            for s in stats:
                self.add(f"price_{z}_d1_{s}", sv[s], sa, "A")
        return target

    def forecasts(self) -> None:
        for z in self.cfg.zones.enabled:
            load, la = self.series("load_forecast", z)
            ws, wa = self.series("wind_solar_forecast", z)
            load_s = load.iloc[:, 0] if len(load) else pd.Series(dtype=float)
            solar = ws["Solar"] if "Solar" in ws else pd.Series(dtype=float)
            wind_cols = [c for c in ws.columns if c.startswith("Wind")]
            wind = ws[wind_cols].sum(axis=1, min_count=1) if wind_cols else pd.Series(dtype=float)
            self.add(f"load_fc_{z}", load_s, la, "A")
            self.add(f"solar_fc_{z}", solar, wa, "A")
            self.add(f"wind_fc_{z}", wind, wa, "A")
            if z in self.cfg.features.residual_load_zones:
                l_ = load_s.reindex(self.idx)
                w_ = wind.reindex(self.idx).fillna(0.0)  # unreported wind (e.g. CZ) -> 0
                s_ = solar.reindex(self.idx)
                prov = pd.concat([la.reindex(self.idx), wa.reindex(self.idx)], axis=1).max(axis=1)
                self.add(f"res_load_fc_{z}", l_ - w_ - s_, prov, "A")

    def outages(self) -> None:
        period_len = pd.Timedelta(FREQ[self.res] if self.res == "15min" else "1h")
        for z in self.cfg.zones.enabled:
            events = self.store.read("entsoe", "unavailability_generation", z)
            notices = clean_notices(events, self.cfg.features.outage_business_types)
            lenient = self.variant == "lenient_outages"
            vals, prov = unavailable_capacity(
                notices, self.idx, period_len, self.dates, self.issue, known_at_issue=not lenient
            )
            for f in FUELS:
                self.add(f"unavail_{f}_{z}", vals[f], prov, "A", leaky=lenient)

    # -- group B -------------------------------------------------------------------------

    def calendar(self) -> None:
        loc = self.local
        hour = loc.hour + loc.minute / 60
        dow = pd.Series(loc.day_of_week, index=self.idx)
        doy = loc.day_of_year
        for name, val in {
            "hour": hour,
            "dow": dow,
            "month": loc.month,
            "doy": doy,
        }.items():
            self.add(name, pd.Series(np.asarray(val, dtype=float), index=self.idx), None, "B")
        periodic: dict[str, tuple[np.ndarray, float]] = {
            "hour": (np.asarray(hour, dtype=float), 24.0),
            "dow": (dow.to_numpy(dtype=float), 7.0),
            "doy": (np.asarray(doy, dtype=float), 365.25),
        }
        for name, (x, per) in periodic.items():
            s, c = cyclical(x, per)
            self.add(f"{name}_sin", pd.Series(s, index=self.idx), None, "B")
            self.add(f"{name}_cos", pd.Series(c, index=self.idx), None, "B")
        days = pd.DatetimeIndex(self.dates.drop_duplicates())
        span = pd.date_range(days.min() - pd.Timedelta(days=1), days.max() + pd.Timedelta(days=1))
        span_dates = [d.date() for d in span]
        for z, zone in self.cfg.zones.enabled.items():
            flags = holiday_flags(zone.holidays_country, span_dates)
            flags.index = pd.DatetimeIndex(flags.index)
            self.add(f"holiday_{z}", self.dates.map(flags).astype(float), None, "B")
            if z == self.zone:
                off = flags | (span.day_of_week >= 5)
                bridge = (~off) & off.shift(1, fill_value=False) & off.shift(-1, fill_value=False)
                self.add("bridge_day", self.dates.map(bridge).astype(float), None, "B")
        xmas = ((loc.month == 12) & (loc.day >= 24)) | ((loc.month == 1) & (loc.day == 1))
        self.add("christmas_period", pd.Series(xmas.astype(float), index=self.idx), None, "B")
        n = self.dates.map(self.dates.value_counts())
        self.add("dst_day", (n != NORMAL_PERIODS[self.res]).astype(float), None, "B")
        go_live = pd.Timestamp(self.cfg.market_15min_go_live)
        self.add("is_15min_market", (self.dates >= go_live).astype(float), None, "B")

    # -- assemble ------------------------------------------------------------------------

    def build(self) -> FeatureTable:
        target = self.target_and_price_lags()
        self.forecasts()
        self.outages()
        self.calendar()
        meta = pd.DataFrame(
            {
                "delivery_date": self.dates,
                "period": self.dates.groupby(self.dates.to_numpy()).cumcount(),
                "local_time": self.times,
                "issue_time": self.issue,
            },
            index=self.idx,
        )
        data = pd.concat([meta, target.rename(TARGET), pd.DataFrame(self.cols)], axis=1)
        prov = pd.DataFrame(self.prov, index=self.idx)
        checked = [c for c in prov.columns if c not in self.leaky]
        bad = check_no_leakage(prov[checked], self.issue)
        if len(bad):
            raise LeakageError(
                f"{len(bad)} feature cells use data published after issue "
                f"time, e.g.\n{bad.head().to_string()}"
            )
        if self.leaky:
            log.warning(
                "ORACLE variant %r: %d features use data published after issue time; "
                "for experiments only, never for headline results",
                self.variant,
                len(self.leaky),
            )
        return FeatureTable(
            data, prov, dict(self.groups), self.zone, self.res, self.variant, list(self.leaky)
        )


def build_features(
    cfg: AppConfig,
    start: dt.date,
    end: dt.date,
    resolution: Resolution | None = None,
    zone: str | None = None,
    store: RawStore | None = None,
    variant: Variant = "default",
) -> FeatureTable:
    """Build the feature table for local delivery dates ``start``..``end`` (inclusive).

    The 15-minute table starts no earlier than the 15-minute market go-live. ``variant`` other
    than ``"default"`` builds a labelled oracle table (see :data:`Variant`).
    """
    resolution = resolution or cfg.resolution
    zone = zone or cfg.zones.target
    if resolution == "15min":
        start = max(start, cfg.market_15min_go_live)
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    b = _Builder(cfg, store or RawStore(cfg.data_path), zone, resolution, start, end, variant)
    return b.build()


# --------------------------------------------------------------------------- persistence


def table_path(cfg: AppConfig, zone: str, resolution: str, variant: str = "default") -> Path:
    suffix = "" if variant == "default" else f"_{variant}"
    return cfg.data_path / "features" / f"{zone}_{resolution}{suffix}.parquet"


def config_hash(cfg: AppConfig) -> str:
    return hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()[:12]


def save_table(cfg: AppConfig, table: FeatureTable) -> Path:
    """Write ``<zone>_<res>.parquet`` (+ ``..._provenance.parquet``) with groups in metadata."""
    path = table_path(cfg, table.zone, table.resolution, table.variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "groups": table.groups,
        "zone": table.zone,
        "resolution": table.resolution,
        "variant": table.variant,
        "leaky": table.leaky,
        "config_hash": config_hash(cfg),
        "built_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    for df, p in [
        (table.data, path),
        (table.provenance, path.with_name(path.stem + "_provenance.parquet")),
    ]:
        t = pa.Table.from_pandas(df, preserve_index=True)
        t = t.replace_schema_metadata(
            {**(t.schema.metadata or {}), b"damf": json.dumps(meta).encode()}
        )
        pq.write_table(t, p, compression="zstd")
    return path


def load_table(
    cfg: AppConfig,
    zone: str | None = None,
    resolution: str | None = None,
    variant: str = "default",
) -> FeatureTable:
    """Load a saved feature table (``variant`` selects an oracle experiment table)."""
    zone = zone or cfg.zones.target
    resolution = resolution or cfg.resolution
    path = table_path(cfg, zone, resolution, variant)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `damf build` first")
    meta = json.loads(pq.read_schema(path).metadata[b"damf"])
    data = _ns(pd.read_parquet(path))
    prov = _ns(pd.read_parquet(path.with_name(path.stem + "_provenance.parquet")))
    return FeatureTable(
        data,
        prov,
        meta["groups"],
        meta["zone"],
        meta["resolution"],
        meta.get("variant", "default"),
        meta.get("leaky", []),
    )


def _ns(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet may round-trip timestamps at a coarser unit; normalise to nanoseconds."""
    if isinstance(df.index, pd.DatetimeIndex):
        df.index = df.index.as_unit("ns")
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.as_unit("ns")
    return df
