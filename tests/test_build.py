"""Feature table: DST row counts, alignment, leakage, outages, calendar, persistence."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

import damf.features.build as build_mod
from damf.config import AppConfig
from damf.features.availability import PublicationRule
from damf.features.build import (
    FeatureTable,
    LeakageError,
    build_features,
    load_table,
    save_table,
)
from tests.synthetic import build_store, price_value

D0, D1 = dt.date(2025, 3, 1), dt.date(2026, 4, 5)


@pytest.fixture
def hourly(cfg: AppConfig) -> FeatureTable:
    build_store(cfg)
    return build_features(cfg, D0, D1, resolution="60min")


def _day(t: FeatureTable, day: str) -> pd.DataFrame:
    return t.data[t.data["delivery_date"] == pd.Timestamp(day)]


def test_rows_per_day_hourly(hourly: FeatureTable) -> None:
    counts = hourly.data.groupby("delivery_date").size()
    assert counts[pd.Timestamp("2025-03-30")] == 23  # last Sunday of March
    assert counts[pd.Timestamp("2025-10-26")] == 25  # last Sunday of October
    assert counts[pd.Timestamp("2026-03-29")] == 23
    assert set(counts.unique()) == {23, 24, 25}
    assert counts.index.min() == pd.Timestamp(D0) and counts.index.max() == pd.Timestamp(D1)


def test_rows_per_day_15min(cfg: AppConfig) -> None:
    build_store(cfg)
    t = build_features(cfg, D0, D1, resolution="15min")
    counts = t.data.groupby("delivery_date").size()
    assert counts.index.min() == pd.Timestamp("2025-10-01")  # starts at the go-live
    assert counts[pd.Timestamp("2025-10-26")] == 100
    assert counts[pd.Timestamp("2026-03-29")] == 92
    assert set(counts.unique()) == {92, 96, 100}
    assert (t.data["is_15min_market"] == 1).all()


def test_periods_and_local_times_on_dst_days(hourly: FeatureTable) -> None:
    spring = _day(hourly, "2025-03-30")
    assert spring["period"].tolist() == list(range(23))
    assert "02:00" not in spring["local_time"].tolist()
    autumn = _day(hourly, "2025-10-26")
    assert autumn["local_time"].tolist().count("02:00") == 2


def test_no_feature_uses_data_published_after_issue_time(hourly: FeatureTable) -> None:
    """The leakage test required by the brief: every feature cell, every row."""
    issue = hourly.data["issue_time"]
    for col in hourly.provenance.columns:
        prov = hourly.provenance[col]
        late = prov.notna() & (prov > issue)
        assert not late.any(), f"{col} uses data published after issue time"
    assert set(hourly.provenance.columns) == set(hourly.features)


def test_builder_refuses_a_leaky_feature(cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """If masking were broken, the build must fail rather than write a leaky table."""
    build_store(cfg)

    def leaky_add(self, name, values, avail, group, leaky=False):  # type: ignore[no-untyped-def]
        self.cols[name] = values.reindex(self.idx).astype(float)
        self.prov[name] = (
            avail.reindex(self.idx)
            if avail is not None
            else pd.Series(pd.NaT, index=self.idx, dtype="datetime64[ns, UTC]")
        )
        self.groups[name] = group

    monkeypatch.setattr(build_mod._Builder, "add", leaky_add)
    # same-day price as a "feature": published D-1 13:00, after the 11:00 issue time
    orig = build_mod._Builder.target_and_price_lags

    def with_same_day_price(self):  # type: ignore[no-untyped-def]
        target = orig(self)
        v, a = self.series("da_prices", self.zone)
        self.add("price_CZ_d0", v.iloc[:, 0], a, "A")
        return target

    monkeypatch.setattr(build_mod._Builder, "target_and_price_lags", with_same_day_price)
    with pytest.raises(LeakageError, match="price_CZ_d0"):
        build_features(cfg, D0, dt.date(2025, 3, 20), resolution="60min")


def test_late_series_are_masked(cfg: AppConfig) -> None:
    """A forecast published after issue time is dropped (NaN), not used."""
    build_store(cfg)
    late = PublicationRule(day_offset=-1, local_time=dt.time(18, 0))
    cfg = cfg.model_copy(update={"availability": {"wind_solar_forecast": late}})
    t = build_features(cfg, D0, dt.date(2025, 3, 20), resolution="60min")
    assert t.data["solar_fc_CZ"].isna().all()
    assert t.data["load_fc_CZ"].notna().all()


def test_target_and_price_lags(hourly: FeatureTable) -> None:
    d = hourly.data
    # hourly target after the go-live is the mean of the four quarter-hours
    row = d.loc[pd.Timestamp("2025-11-03 10:00Z")]
    q = pd.date_range("2025-11-03 10:00", periods=4, freq="15min", tz="UTC")
    assert row["price"] == pytest.approx(price_value(q, "CZ").mean())
    # D-1 / D-7 lags: same wall-clock time on the earlier day
    t = pd.Timestamp("2025-06-10 12:00Z")
    assert d.loc[t, "price_CZ_d1"] == pytest.approx(
        price_value(pd.DatetimeIndex([t - pd.Timedelta(days=1)]), "CZ")[0]
    )
    assert d.loc[t, "price_CZ_d7"] == pytest.approx(
        price_value(pd.DatetimeIndex([t - pd.Timedelta(days=7)]), "CZ")[0]
    )
    prev = d[d["delivery_date"] == pd.Timestamp("2025-06-09")]["price"]
    assert d.loc[t, "price_CZ_d1_max"] == pytest.approx(prev.max())
    assert d.loc[t, "price_DE_LU_d1"] == pytest.approx(
        price_value(pd.DatetimeIndex([t - pd.Timedelta(days=1)]), "DE_LU")[0]
    )
    # lags are available for every row once a week of history exists
    later = d[d["delivery_date"] >= pd.Timestamp("2025-03-08")]
    assert later[["price_CZ_d1", "price_CZ_d7", "price_CZ_d1_mean"]].notna().all().all()


def test_residual_load_treats_missing_cz_wind_as_zero(hourly: FeatureTable) -> None:
    d = hourly.data.iloc[1000]
    assert np.isnan(d["wind_fc_CZ"])
    assert d["res_load_fc_CZ"] == pytest.approx(d["load_fc_CZ"] - d["solar_fc_CZ"])
    assert d["res_load_fc_DE_LU"] == pytest.approx(
        d["load_fc_DE_LU"] - d["solar_fc_DE_LU"] - d["wind_fc_DE_LU"]
    )
    assert d["wind_fc_DE_LU"] == pytest.approx(500.0)  # onshore + offshore


def test_outages_known_at_issue_time_only(hourly: FeatureTable) -> None:
    """Synthetic notices for 2025-03-05 (issue time 2025-03-04 10:00 UTC):

    - nuclear 400 MW, 10:30-12:00 UTC, published early      -> used, time-weighted
    - gas 1000 MW all day, published 2025-03-10 (too late)   -> not used
    - lignite, unplanned                                       -> not used (planned only)
    - hard coal, cancelled                                     -> not used
    """
    d = hourly.data
    assert d.loc[pd.Timestamp("2025-03-05 10:00Z"), "unavail_nuclear_CZ"] == pytest.approx(200)
    assert d.loc[pd.Timestamp("2025-03-05 11:00Z"), "unavail_nuclear_CZ"] == pytest.approx(400)
    assert d.loc[pd.Timestamp("2025-03-05 12:00Z"), "unavail_nuclear_CZ"] == 0
    day = _day(hourly, "2025-03-05")
    assert (day[["unavail_gas_CZ", "unavail_lignite_CZ", "unavail_hard_coal_CZ"]] == 0).all().all()


def test_calendar_features(hourly: FeatureTable) -> None:
    d = hourly.data
    first = lambda day: _day(hourly, day).iloc[0]  # noqa: E731
    assert first("2025-05-01")["holiday_CZ"] == 1  # Labour Day
    assert first("2025-05-02")["holiday_CZ"] == 0
    assert first("2025-10-03")["holiday_DE_LU"] == 1  # German Unity Day
    assert first("2025-10-03")["holiday_CZ"] == 0
    assert first("2025-12-24")["christmas_period"] == 1
    assert first("2025-03-30")["dst_day"] == 1 and first("2025-03-31")["dst_day"] == 0
    # Thu 2025-05-08 is a CZ holiday, so Fri 05-09 is a workday between two days off
    assert first("2025-05-09")["bridge_day"] == 1
    assert first("2025-05-07")["bridge_day"] == 0
    assert (d["is_15min_market"] == (d["delivery_date"] >= pd.Timestamp("2025-10-01"))).all()
    assert d["hour_sin"].between(-1, 1).all()


def test_groups(hourly: FeatureTable) -> None:
    a, b = set(hourly.columns_for({"A"})), set(hourly.columns_for({"B"}))
    assert "price_CZ_d1" in a and "load_fc_DE_LU" in a and "unavail_nuclear_CZ" in a
    assert "holiday_CZ" in b and "hour_sin" in b
    assert not (a & b)
    assert "price" not in hourly.groups


def test_save_and_load_roundtrip(cfg: AppConfig, hourly: FeatureTable) -> None:
    save_table(cfg, hourly)
    back = load_table(cfg, "CZ", "60min")
    pd.testing.assert_frame_equal(back.data, hourly.data, check_freq=False)
    assert back.groups == hourly.groups


# --------------------------------------------------------------------------- oracle variant


def test_lenient_outages_variant(cfg: AppConfig, hourly: FeatureTable) -> None:
    lenient = build_features(cfg, D0, D1, resolution="60min", variant="lenient_outages")
    assert lenient.is_oracle and not hourly.is_oracle
    assert set(lenient.leaky) == {c for c in lenient.features if c.startswith("unavail_")}
    gas = lenient.data.loc[pd.Timestamp("2025-03-05 06:00Z"), "unavail_gas_CZ"]
    assert gas == pytest.approx(1000)  # published 2025-03-10: only the lenient rule uses it
    assert hourly.data.loc[pd.Timestamp("2025-03-05 06:00Z"), "unavail_gas_CZ"] == 0
    # cancelled and unplanned notices stay out under both rules
    day = lenient.data[lenient.data["delivery_date"] == pd.Timestamp("2025-03-05")]
    assert (day[["unavail_lignite_CZ", "unavail_hard_coal_CZ"]] == 0).all().all()
    # every non-outage feature is identical to the default table
    others = [c for c in hourly.features if not c.startswith("unavail_")]
    pd.testing.assert_frame_equal(lenient.data[others], hourly.data[others])


def test_lenient_variant_still_checks_other_features(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_store(cfg)
    orig_add = build_mod._Builder.add

    def leaky_price(self, name, values, avail, group, leaky=False):  # type: ignore[no-untyped-def]
        if name == "price_CZ_d1" and avail is not None:
            avail = avail + pd.Timedelta(days=2)  # pretend it was published too late
            values = values.reindex(self.idx)
            self.cols[name], self.prov[name], self.groups[name] = values, avail, group
            return
        orig_add(self, name, values, avail, group, leaky)

    monkeypatch.setattr(build_mod._Builder, "add", leaky_price)
    with pytest.raises(LeakageError, match="price_CZ_d1"):
        build_features(cfg, D0, dt.date(2025, 3, 20), resolution="60min", variant="lenient_outages")


def test_default_variant_rejects_leaky_features(cfg: AppConfig) -> None:
    build_store(cfg)
    b = build_mod._Builder(
        cfg,
        build_mod.RawStore(cfg.data_path),
        "CZ",
        "60min",
        dt.date(2025, 3, 1),
        dt.date(2025, 3, 2),
    )
    with pytest.raises(LeakageError, match="default variant"):
        b.add("x", pd.Series(1.0, index=b.idx), b.issue + pd.Timedelta(hours=1), "A", leaky=True)


def test_variants_saved_separately(cfg: AppConfig, hourly: FeatureTable) -> None:
    lenient = build_features(cfg, D0, D1, resolution="60min", variant="lenient_outages")
    p_default, p_lenient = save_table(cfg, hourly), save_table(cfg, lenient)
    assert p_default.name == "CZ_60min.parquet"
    assert p_lenient.name == "CZ_60min_lenient_outages.parquet"
    back = load_table(cfg, "CZ", "60min", variant="lenient_outages")
    assert back.is_oracle and back.leaky == lenient.leaky
    assert not load_table(cfg, "CZ", "60min").is_oracle
