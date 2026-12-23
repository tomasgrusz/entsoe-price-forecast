"""Naive models, LEAR, and the walk-forward runner."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from damf.backtest.metrics import mae
from damf.backtest.walk_forward import forecast_model, load_run, run_backtest
from damf.config import AppConfig
from damf.features.build import FeatureTable, build_features
from damf.models.base import TARGET, Forecaster, available_models, create, register
from damf.models.lear import daily_matrix
from tests.synthetic import build_store

TZ = "Europe/Prague"


def ar_table(start: str = "2023-01-01", end: str = "2024-03-31", seed: int = 0) -> FeatureTable:
    """Hourly table where tomorrow's prices depend on yesterday's and on exogenous drivers."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end)
    rows = []
    level = 60.0
    for d in days:
        idx = pd.date_range(
            pd.Timestamp(d, tz=TZ),
            (d + pd.Timedelta(days=1)).tz_localize(TZ),
            freq="h",
            inclusive="left",
        ).tz_convert("UTC")
        local = idx.tz_convert(TZ)
        h = local.hour.to_numpy()
        load = 7000 + 800 * np.sin((h - 6) / 24 * 2 * np.pi) + rng.normal(0, 200)
        res = 40000 + 8000 * rng.normal() + 5000 * np.cos(h / 24 * 2 * np.pi)
        level = 0.7 * level + 0.3 * 60 + rng.normal(0, 4)
        price = level + 0.01 * (load - 7000) + 0.0015 * (res - 40000) + rng.normal(0, 3, len(h))
        rows.append(
            pd.DataFrame(
                {
                    "delivery_date": d,
                    "local_time": local.strftime("%H:%M"),
                    "price": price,
                    "load_fc_CZ": load,
                    "res_load_fc_DE_LU": res,
                },
                index=idx,
            )
        )
    data = pd.concat(rows)
    data["period"] = data.groupby("delivery_date").cumcount()
    data["issue_time"] = pd.NaT
    # naive lags, as the feature builder would provide them
    key = data.groupby(["delivery_date", "local_time"])["price"].mean()  # repeated hour averaged
    for lag in (1, 7):
        k = pd.MultiIndex.from_arrays(
            [data["delivery_date"] - pd.Timedelta(days=lag), data["local_time"]]
        )
        data[f"price_CZ_d{lag}"] = key.reindex(k).to_numpy()
    feats = ["price_CZ_d1", "price_CZ_d7", "load_fc_CZ", "res_load_fc_DE_LU"]
    return FeatureTable(data, data[feats].iloc[:, :0], {f: "A" for f in feats}, "CZ", "60min")


def test_registry_lists_models() -> None:
    names = available_models()
    assert {"naive_d1", "naive_d7", "naive_mix", "lear", "lear_56", "lear_728"} <= set(names)
    with pytest.raises(ValueError, match="unknown model"):
        create("nope", None, [])  # type: ignore[arg-type]


def test_naive_models(cfg: AppConfig) -> None:
    build_store(cfg)
    t = build_features(cfg, dt.date(2025, 3, 1), dt.date(2025, 4, 30), resolution="60min")
    d = t.data
    for day, expect in [("2025-04-14", "d7"), ("2025-04-15", "d1"), ("2025-04-19", "d7")]:
        rows = d[d["delivery_date"] == pd.Timestamp(day)]
        p = create("naive_mix", cfg, t.features).predict(rows, d.iloc[:0])
        pd.testing.assert_series_equal(p["point"], rows[f"price_CZ_{expect}"], check_names=False)
    rows = d[d["delivery_date"] == pd.Timestamp("2025-04-15")]
    p7 = create("naive_d7", cfg, t.features).predict(rows, d.iloc[:0])["point"]
    assert np.allclose(p7, rows["price_CZ_d7"])


def test_daily_matrix_dst_rule() -> None:
    rows = pd.DataFrame(
        {
            "delivery_date": [pd.Timestamp("2025-03-30")] * 3 + [pd.Timestamp("2025-10-26")] * 3,
            "local_time": ["01:00", "03:00", "04:00", "01:00", "02:00", "02:00"],
            "price": [1.0, 3.0, 4.0, 1.0, 2.0, 4.0],
        }
    )
    m = daily_matrix(rows, "price")
    assert m.loc[pd.Timestamp("2025-03-30"), 2] == 1.0  # skipped hour <- previous hour
    assert m.loc[pd.Timestamp("2025-10-26"), 2] == 3.0  # repeated hour averaged


def test_lear_beats_naive_on_autoregressive_data(cfg: AppConfig) -> None:
    table = ar_table()
    days = pd.date_range("2024-03-01", "2024-03-31")
    lear = forecast_model(cfg, "lear_84", table, days, n_jobs=1)
    naive = forecast_model(cfg, "naive_mix", table, days, n_jobs=1)
    y = table.data.loc[lear.index, TARGET]
    assert lear["point"].notna().all()
    assert mae(y, lear["point"]) < 0.7 * mae(y, naive["point"])


def test_lear_average_has_components(cfg: AppConfig) -> None:
    table = ar_table(start="2023-09-01", end="2024-04-02")
    days = pd.date_range("2024-03-30", "2024-04-01")  # 2024-03-31 has 23 hours
    pred = forecast_model(cfg, "lear", table, days, n_jobs=1)
    comps = [c for c in pred.columns if c.startswith("component:")]
    assert comps == [f"component:lear_{w}" for w in (56, 84, 364, 728)]
    assert np.allclose(pred["point"], pred[comps].mean(axis=1))
    assert pred.groupby(table.data.loc[pred.index, "delivery_date"]).size().tolist() == [24, 23, 24]


def test_parallel_days_match_serial(cfg: AppConfig) -> None:
    table = ar_table(start="2023-10-01")
    days = pd.date_range("2024-03-20", "2024-03-25")
    serial = forecast_model(cfg, "lear_56", table, days, n_jobs=1)
    parallel = forecast_model(cfg, "lear_56", table, days, n_jobs=2)
    pd.testing.assert_frame_equal(serial, parallel)


# --------------------------------------------------------------------------- walk-forward


@register("_spy")
class _Spy(Forecaster):
    refit_every = 3
    log: list[tuple[str, pd.Timestamp, pd.Timestamp | None]] = []

    def fit(self, history: pd.DataFrame) -> None:
        self.log.append(("fit", history["delivery_date"].max(), None))

    def predict(self, day: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        d = day["delivery_date"].iloc[0]
        assert history["delivery_date"].max() < d, "history must end before D"
        assert history[TARGET].notna().all()
        assert day[TARGET].isna().all(), "the model must not see the actual of D"
        self.log.append(("predict", d, history["delivery_date"].max()))
        return pd.DataFrame({"point": 0.0}, index=day.index)


def test_walk_forward_never_trains_on_d(cfg: AppConfig) -> None:
    table = ar_table(start="2024-01-01")
    _Spy.log = []
    forecast_model(cfg, "_spy", table, pd.date_range("2024-02-01", "2024-02-07"), n_jobs=1)
    preds = [e for e in _Spy.log if e[0] == "predict"]
    assert [p[2] for p in preds] == [p[1] - pd.Timedelta(days=1) for p in preds]
    fits = [e for e in _Spy.log if e[0] == "fit"]
    assert len(fits) == 3  # refit on day 1, 4 and 7 (refit_every=3)


def test_run_backtest_stores_forecasts(cfg: AppConfig) -> None:
    table = ar_table(start="2023-11-01")
    p = cfg.periods.model_copy(
        update={
            "test_a": cfg.periods.test_a.model_copy(
                update={"start": dt.date(2024, 3, 1), "end": dt.date(2024, 3, 10)}
            )
        }
    )
    cfg = cfg.model_copy(update={"periods": p})
    res = run_backtest(cfg, table, ["naive_d1", "lear_56"], "test_a", n_jobs=1)
    assert set(res.forecasts) == {"naive_mix", "naive_d1", "lear_56"}
    assert res.metrics.loc["naive_mix", "rMAE"] == pytest.approx(1.0)
    assert res.metrics.loc["lear_56", "rMAE"] < 1
    manifest, fc = load_run(cfg, res.run_id)
    assert manifest["period"] == "test_a" and manifest["first_day"] == "2024-03-01"
    assert set(fc) == set(res.forecasts)
    meta = json.loads(pq.read_schema(res.path / "lear_56.parquet").metadata[b"damf"])
    assert {"run_id", "config_hash", "git_commit", "model", "table_variant"} <= set(meta)
    assert (res.path / "metrics.csv").exists() and (res.path / "dm_pvalues.csv").exists()
    assert list(fc["lear_56"].columns[:5]) == [
        "delivery_date",
        "period",
        "local_time",
        "actual",
        "point",
    ]
