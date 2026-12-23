"""LightGBM models: global, per delivery period, and quantile.

All three share the same target and inputs:

- **Inputs**: every feature of the table plus ``slot``, the wall-clock period of the day
  (0-23 hourly, 0-95 at 15 minutes). Missing values are left to LightGBM.
- **Target**: ``T(price) - T(price_<zone>_d1_mean)``, where ``T`` is the configured price
  transform (asinh(median/MAD) by default) fitted on the training rows. Trees can't extrapolate,
  so modelling the price relative to yesterday's level keeps a model trained on 2019-2023 useful
  when the level moves (checked on the 2023 validation year: MAE 14.9 vs 15.3 for T(price) and
  16.1 for the raw price). The forecast is transformed back.
- **Recency weights** (optional ``halflife_days``): sample weight ``0.5 ** (age / halflife)``.

``lgbm_global`` fits one model with ``slot`` as a feature; ``lgbm_per_period`` fits one model
per slot (24 or 96); ``lgbm_quantile`` fits the global model once per quantile with the pinball
loss (quantiles commute with the monotone back-transform) and sorts them to avoid crossing;
its point forecast is the median.

Hyperparameters: defaults below, overridden by the optuna result in
``<tuned_dir>/<model>_<resolution>.json`` if present (``damf tune``; the quantile model reuses
the global model's), then by ``models.gbm.params`` in the config.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from damf.config import AppConfig
from damf.features.transforms import PriceTransform
from damf.models.base import TARGET, Forecaster, quantile_column, register

log = logging.getLogger(__name__)

SLOT = "slot"

#: hand-picked defaults (used until ``damf tune`` has been run)
DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "l1",
    "learning_rate": 0.03,
    "num_boost_round": 800,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "lambda_l2": 1e-3,
    "halflife_days": 0,  # 0 = no recency weighting
}

#: keys that aren't LightGBM params
_OWN_KEYS = {"num_boost_round", "halflife_days"}


def tuned_path(cfg: AppConfig, model: str, resolution: str) -> Path:
    return cfg.resolve_path(cfg.models.gbm.tuned_dir) / f"{model}_{resolution}.json"


def load_tuned(cfg: AppConfig, model: str, resolution: str) -> dict[str, Any]:
    """Best params stored by ``damf tune`` (empty if not tuned)."""
    p = tuned_path(cfg, model, resolution)
    if not p.exists():
        return {}
    return dict(json.loads(p.read_text())["params"])


def slot_of(local_time: pd.Series, resolution: str) -> np.ndarray:
    """Wall-clock period of the day from ``HH:MM``."""
    hh = local_time.str.slice(0, 2).astype(int).to_numpy()
    mm = local_time.str.slice(3, 5).astype(int).to_numpy()
    step = 15 if resolution == "15min" else 60
    return (hh * 60 + mm) // step


class LGBM(Forecaster):
    """LightGBM forecaster; see the module docstring."""

    parallel_days = True

    def __init__(
        self,
        cfg: AppConfig,
        features: list[str],
        per_period: bool = False,
        quantiles: tuple[float, ...] = (),
        tuned_as: str | None = None,
        **overrides: Any,
    ) -> None:
        super().__init__(cfg, features)
        self.per_period = per_period
        self.quantiles = tuple(sorted(quantiles))
        self.refit_every = cfg.models.gbm.retrain_every_days
        self.tuned_as = tuned_as
        self.overrides = overrides
        self.base_col = f"price_{cfg.zones.target}_d1_mean"
        self.columns = [*features, SLOT]
        self._models: dict[tuple[int | None, float | None], lgb.Booster] = {}
        self._pt = PriceTransform(cfg.features.price_transform)
        self._hp: dict[str, Any] | None = None

    # -- params ----------------------------------------------------------------------------

    @property
    def hyperparams(self) -> dict[str, Any]:
        """Defaults <- tuned (optuna) <- config ``models.gbm.params`` <- constructor overrides."""
        if self._hp is None:
            tuned = load_tuned(self.cfg, self.tuned_as or self.name, self.cfg.resolution)
            self._hp = {
                **DEFAULT_PARAMS,
                **tuned,
                **self.cfg.models.gbm.params,
                **self.overrides,
            }
        return self._hp

    def describe(self) -> dict[str, Any]:
        tuned = tuned_path(self.cfg, self.tuned_as or self.name, self.cfg.resolution)
        return {
            "params": self.hyperparams,
            "tuned_from": str(tuned) if tuned.exists() else None,
            "refit_every": self.refit_every,
            "quantiles": list(self.quantiles),
        }

    def _lgb_params(self, quantile: float | None) -> dict[str, Any]:
        hp = {k: v for k, v in self.hyperparams.items() if k not in _OWN_KEYS}
        if quantile is not None:
            hp["objective"] = "quantile"
            hp["alpha"] = quantile
        return {
            **hp,
            "bagging_freq": 1 if hp.get("bagging_fraction", 1.0) < 1 else 0,
            "num_threads": self.cfg.models.gbm.num_threads,
            "seed": 0,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }

    # -- data ------------------------------------------------------------------------------

    def _x(self, rows: pd.DataFrame) -> pd.DataFrame:
        x = rows.reindex(columns=self.features).astype("float32")
        x[SLOT] = slot_of(rows["local_time"], self.cfg.resolution)
        return x

    def _base(self, rows: pd.DataFrame) -> np.ndarray:
        if self.base_col not in rows:
            return np.zeros(len(rows))
        return np.nan_to_num(self._pt.transform(rows[self.base_col].to_numpy()), nan=0.0)

    # -- fit / predict ---------------------------------------------------------------------

    def fit(self, history: pd.DataFrame) -> None:
        hist = history[history[TARGET].notna()]
        if hist.empty:
            raise ValueError(f"{self.name}: no training rows")
        self._pt.fit(hist[TARGET].to_numpy())
        x = self._x(hist)
        z = self._pt.transform(hist[TARGET].to_numpy()) - self._base(hist)
        w = None
        halflife = float(self.hyperparams.get("halflife_days") or 0)
        if halflife > 0:
            age = (hist["delivery_date"].max() - hist["delivery_date"]).dt.days.to_numpy()
            w = 0.5 ** (age / halflife)
        rounds = int(self.hyperparams["num_boost_round"])
        groups: list[tuple[int | None, np.ndarray]] = (
            [(int(s), (x[SLOT] == s).to_numpy()) for s in np.unique(x[SLOT])]
            if self.per_period
            else [(None, np.ones(len(x), dtype=bool))]
        )
        self._models = {}
        for q in self.quantiles or (None,):
            params = self._lgb_params(q)
            for slot, m in groups:
                ds = lgb.Dataset(x[m], z[m], weight=None if w is None else w[m], free_raw_data=True)
                self._models[(slot, q)] = lgb.train(params, ds, num_boost_round=rounds)

    def _predict_z(self, x: pd.DataFrame, q: float | None) -> np.ndarray:
        if not self.per_period:
            return np.asarray(self._models[(None, q)].predict(x))
        z = np.full(len(x), np.nan)
        for s in np.unique(x[SLOT]):
            m = (x[SLOT] == s).to_numpy()
            booster = self._models.get((int(s), q))
            if booster is None:  # a slot never seen in training (shouldn't happen)
                booster = self._models[min(self._models, key=lambda k: abs((k[0] or 0) - s))]
            z[m] = booster.predict(x[m])
        return z

    def predict(self, day: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        if not self._models:
            raise RuntimeError(f"{self.name}: predict before fit")
        x = self._x(day)
        base = self._base(day)
        if not self.quantiles:
            point = self._pt.inverse(self._predict_z(x, None) + base)
            return pd.DataFrame({"point": point}, index=day.index)
        qs = np.column_stack(
            [self._pt.inverse(self._predict_z(x, q) + base) for q in self.quantiles]
        )
        qs.sort(axis=1)  # no quantile crossing
        out = pd.DataFrame(
            {quantile_column(q): qs[:, i] for i, q in enumerate(self.quantiles)}, index=day.index
        )
        mid = [i for i, q in enumerate(self.quantiles) if abs(q - 0.5) < 1e-9]
        out.insert(0, "point", qs[:, mid[0]] if mid else qs.mean(axis=1))
        return out


class LGBMQuantile(LGBM):
    """Global model fitted once per configured quantile (``models.gbm.quantiles``)."""

    def __init__(self, cfg: AppConfig, features: list[str], **overrides: Any) -> None:
        super().__init__(
            cfg,
            features,
            quantiles=tuple(cfg.models.gbm.quantiles),
            tuned_as="lgbm_global",
            **overrides,
        )


register("lgbm_global")(LGBM)
register("lgbm_per_period", per_period=True)(LGBM)
register("lgbm_quantile")(LGBMQuantile)
