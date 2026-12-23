"""LightGBM models, quantile metrics and optuna tuning."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from damf.backtest.metrics import mae
from damf.backtest.tune import check_period, tune
from damf.backtest.walk_forward import forecast_model, quantile_metrics
from damf.config import AppConfig
from damf.features.build import FeatureTable
from damf.models.base import TARGET, available_models, create
from damf.models.gbm import DEFAULT_PARAMS, slot_of, tuned_path
from tests.test_models import ar_table

FAST = {"num_boost_round": 60, "learning_rate": 0.1, "num_leaves": 15, "min_data_in_leaf": 20}


def fast(cfg: AppConfig, **params: object) -> AppConfig:
    gbm = cfg.models.gbm.model_copy(update={"params": {**FAST, **params}})
    return cfg.model_copy(update={"models": cfg.models.model_copy(update={"gbm": gbm})})


def with_level(table: FeatureTable) -> FeatureTable:
    """Add yesterday's daily mean, which the GBM target is relative to."""
    d = table.data.copy()
    daily = d.groupby("delivery_date")[TARGET].mean()
    d["price_CZ_d1_mean"] = daily.reindex(d["delivery_date"] - pd.Timedelta(days=1)).to_numpy()
    feats = [*table.features, "price_CZ_d1_mean"]
    return FeatureTable(d, d.iloc[:, :0], {f: "A" for f in feats}, "CZ", "60min")


def test_registry_has_gbm_models() -> None:
    assert {"lgbm_global", "lgbm_per_period", "lgbm_quantile"} <= set(available_models())


def test_slot_of() -> None:
    lt = pd.Series(["00:00", "01:00", "23:45", "02:15"])
    assert slot_of(lt, "60min").tolist() == [0, 1, 23, 2]
    assert slot_of(lt, "15min").tolist() == [0, 4, 95, 9]


@pytest.mark.parametrize("name", ["lgbm_global", "lgbm_per_period"])
def test_gbm_beats_naive(cfg: AppConfig, name: str) -> None:
    cfg = fast(cfg)
    table = with_level(ar_table(start="2023-06-01"))
    days = pd.date_range("2024-03-01", "2024-03-28")
    pred = forecast_model(cfg, name, table, days, n_jobs=1)
    naive = forecast_model(cfg, "naive_mix", table, days, n_jobs=1)
    y = table.data.loc[pred.index, TARGET]
    assert pred["point"].notna().all() and len(pred) == len(naive)
    assert mae(y, pred["point"]) < 0.8 * mae(y, naive["point"])


def test_per_period_fits_one_model_per_slot(cfg: AppConfig) -> None:
    table = with_level(ar_table(start="2024-01-01", end="2024-02-15"))
    m = create("lgbm_per_period", fast(cfg), table.features)
    m.fit(table.data[table.data["delivery_date"] < "2024-02-01"])
    assert sorted(k[0] for k in m._models) == list(range(24))  # type: ignore[attr-defined]


def test_quantile_model(cfg: AppConfig) -> None:
    table = with_level(ar_table(start="2023-06-01"))
    days = pd.date_range("2024-03-01", "2024-03-14")
    pred = forecast_model(fast(cfg), "lgbm_quantile", table, days, n_jobs=1)
    qs = ["q05", "q25", "q50", "q75", "q95"]
    assert list(pred.columns) == ["point", *qs]
    assert (np.diff(pred[qs].to_numpy(), axis=1) >= 0).all(), "quantiles must not cross"
    assert np.allclose(pred["point"], pred["q50"])
    frame = pred.assign(actual=table.data.loc[pred.index, TARGET])
    qm = quantile_metrics(frame)
    assert 0.6 < qm["cov90"] <= 1.0 and qm["pinball"] > 0


def test_quantile_metrics_without_quantiles() -> None:
    qm = quantile_metrics(pd.DataFrame({"actual": [1.0], "point": [1.0]}))
    assert np.isnan(qm["pinball"]) and np.isnan(qm["cov90"])


def test_gbm_parallel_matches_serial(cfg: AppConfig) -> None:
    cfg = fast(cfg)
    table = with_level(ar_table(start="2023-10-01"))
    days = pd.date_range("2024-03-01", "2024-03-20")  # 3 refit blocks of 7 days
    serial = forecast_model(cfg, "lgbm_global", table, days, n_jobs=1)
    parallel = forecast_model(cfg, "lgbm_global", table, days, n_jobs=2)
    pd.testing.assert_frame_equal(serial, parallel)


def test_hyperparam_precedence(cfg: AppConfig) -> None:
    path = tuned_path(cfg, "lgbm_global", "60min")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"params": {"num_leaves": 7, "learning_rate": 0.05}}))
    gbm = cfg.models.gbm.model_copy(update={"params": {"learning_rate": 0.02}})
    cfg = cfg.model_copy(update={"models": cfg.models.model_copy(update={"gbm": gbm})})
    hp = create("lgbm_global", cfg, []).hyperparams  # type: ignore[attr-defined]
    assert hp["num_leaves"] == 7  # tuned
    assert hp["learning_rate"] == 0.02  # config beats tuned
    assert hp["objective"] == DEFAULT_PARAMS["objective"]
    # the quantile model reuses the global model's tuned params; per-period has its own
    assert create("lgbm_quantile", cfg, []).hyperparams["num_leaves"] == 7  # type: ignore[attr-defined]
    assert create("lgbm_per_period", cfg, []).hyperparams["num_leaves"] == 63  # type: ignore[attr-defined]
    desc = create("lgbm_global", cfg, []).describe()
    assert desc["tuned_from"] == str(path)


def test_tuning_refuses_test_periods(cfg: AppConfig) -> None:
    with pytest.raises(ValueError, match="first test day"):
        check_period(cfg, pd.date_range("2023-12-01", "2024-01-05"))
    check_period(cfg, pd.date_range("2023-01-01", "2023-12-31"))


def test_tune_writes_best_params(cfg: AppConfig) -> None:
    table = with_level(ar_table(start="2022-10-01", end="2024-01-31"))
    tc = cfg.models.gbm.tune.model_copy(update={"refit_every_days": 120})
    gbm = cfg.models.gbm.model_copy(update={"tune": tc, "params": {"num_boost_round": 50}})
    cfg = cfg.model_copy(update={"models": cfg.models.model_copy(update={"gbm": gbm})})
    rec = tune(cfg, table, "lgbm_global", trials=2, n_jobs=1)
    stored = json.loads(tuned_path(cfg, "lgbm_global", "60min").read_text())
    assert stored["params"] == rec["params"]
    assert stored["last_day"] == "2023-12-31" and stored["period"] == "validation"
    assert rec["best_mae"] <= rec["default_mae"]
    with pytest.raises(ValueError, match="tuning is implemented"):
        tune(cfg, table, "lgbm_quantile", trials=1)
