"""LEAR: LASSO-estimated autoregressive model (Lago, Marcjasz, De Schutter & Weron, 2021).

Reimplemented with scikit-learn (``epftoolbox`` isn't on PyPI, needs TensorFlow and is AGPL).
For each delivery hour h and calibration window W, a LASSO with AIC-selected penalty
(``LassoLarsIC``) is fitted on the last W days, recalibrated every day. Inputs for day t:

- prices of all 24 hours on t-1, t-2, t-3 and t-7;
- each exogenous forecast (default: CZ load, DE_LU residual load) for all 24 hours on t,
  t-1 and t-7;
- day-of-week dummies.

Prices and each exogenous variable are scaled with asinh(median/MAD) fitted on the window
(Uniejewski et al., 2018); forecasts are transformed back. ``lear`` averages the windows
56, 84, 364 and 728 days; ``lear_<W>`` uses a single window.

Differences from epftoolbox: for windows shorter than the number of inputs (56, 84 days),
recent scikit-learn needs an explicit noise variance for AIC; it's estimated from a ridge fit
with GCV-chosen penalty and effective degrees of freedom. Missing inputs on the forecast day
(e.g. a day ENTSO-E didn't publish) are set to the window median (0 after scaling).

DST: daily vectors have 24 slots indexed by local wall-clock hour. The repeated October hour is
averaged, the skipped March hour takes the previous hour, and on a 25-hour day both 02:00 rows
get the 02:00 forecast.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoLarsIC

from damf.config import AppConfig
from damf.features.transforms import PriceTransform
from damf.models.base import COMPONENT_PREFIX, TARGET, Forecaster, register

SLOTS = 24
PRICE_LAGS = (1, 2, 3, 7)
EXOG_LAGS = (0, 1, 7)


def daily_matrix(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """Pivot hourly rows to a (local date x 24 wall-clock hours) matrix (DST rule above)."""
    hour = rows["local_time"].str.slice(0, 2).astype(int)
    m = rows.groupby([rows["delivery_date"], hour])[column].mean().unstack()
    m = m.reindex(columns=range(SLOTS))
    return m.ffill(axis=1, limit=1)  # skipped spring hour <- previous hour


def ridge_noise_variance(x: np.ndarray, y: np.ndarray) -> float:
    """Residual variance of a GCV-tuned ridge fit, using its effective degrees of freedom."""
    xc, yc = x - x.mean(axis=0), y - y.mean()
    u, s, _ = np.linalg.svd(xc, full_matrices=False)
    uty = u.T @ yc
    n = len(y)
    best = (np.inf, 1.0)
    for alpha in np.logspace(-3, 3, 25) * (s[0] ** 2 if len(s) else 1.0):
        d = s**2 / (s**2 + alpha)
        df = d.sum()
        if df >= n - 1:
            continue
        rss = float(np.sum((yc - u @ (d * uty)) ** 2))
        gcv = rss / (n - df) ** 2
        if gcv < best[0]:
            best = (gcv, rss / (n - df))
    return max(best[1], 1e-6) if np.isfinite(best[0]) else float(np.var(y)) or 1.0


class _Scalers:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.price = PriceTransform(kind)  # type: ignore[arg-type]
        self.exog: dict[str, PriceTransform] = {}


class LEAR(Forecaster):
    refit_every = 1
    parallel_days = True

    def __init__(
        self, cfg: AppConfig, features: list[str], windows: Sequence[int] = (56, 84, 364, 728)
    ) -> None:
        super().__init__(cfg, features)
        self.windows = tuple(windows)
        self.exog = list(cfg.models.lear.exogenous)
        self.transform = cfg.features.price_transform
        if cfg.resolution != "60min":
            raise NotImplementedError("LEAR is implemented for hourly tables only")

    # -- design matrix ---------------------------------------------------------------------

    def _design(
        self, prices: pd.DataFrame, exog: dict[str, pd.DataFrame], days: pd.DatetimeIndex
    ) -> tuple[pd.DataFrame, list[str]]:
        """Inputs for each day in ``days`` (raw, unscaled), and the block each column is in."""
        blocks, owners = [], []
        for lag in PRICE_LAGS:
            b = prices.reindex(days - pd.Timedelta(days=lag)).set_axis(days)
            blocks.append(b.add_prefix(f"p{lag}_"))
            owners += ["price"] * SLOTS
        for name, m in exog.items():
            for lag in EXOG_LAGS:
                b = m.reindex(days - pd.Timedelta(days=lag)).set_axis(days)
                blocks.append(b.add_prefix(f"{name}_l{lag}_"))
                owners += [name] * SLOTS
        dow = pd.get_dummies(days.day_of_week).reindex(columns=range(7), fill_value=0)
        dow = dow.set_axis(days).astype(float).add_prefix("dow")
        blocks.append(dow)
        owners += ["dow"] * 7
        return pd.concat(blocks, axis=1), owners

    @staticmethod
    def _scale(x: pd.DataFrame, owners: list[str], sc: _Scalers) -> np.ndarray:
        out = x.to_numpy(dtype=float).copy()
        own = np.asarray(owners)
        for block in set(owners) - {"dow"}:
            cols = own == block
            t = sc.price if block == "price" else sc.exog[block]
            out[:, cols] = t.transform(out[:, cols])
        return out

    # -- forecasting -----------------------------------------------------------------------

    def predict(self, day: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        target_day = pd.Timestamp(day["delivery_date"].iloc[0])
        span = max(self.windows) + max(PRICE_LAGS) + 1
        hist = history[history["delivery_date"] >= target_day - pd.Timedelta(days=span)]
        both = pd.concat([hist, day])
        prices = daily_matrix(hist, TARGET)
        exog = {e: daily_matrix(both, e) for e in self.exog}
        hours = day["local_time"].str.slice(0, 2).astype(int).to_numpy()

        preds: dict[int, np.ndarray] = {}
        for w in self.windows:
            preds[w] = self._forecast_window(target_day, w, prices, exog)[hours]
        out = pd.DataFrame(
            {"point": np.mean([preds[w] for w in self.windows], axis=0)}, index=day.index
        )
        if len(self.windows) > 1:
            for w in self.windows:
                out[f"{COMPONENT_PREFIX}lear_{w}"] = preds[w]
        return out

    def _forecast_window(
        self,
        d: pd.Timestamp,
        window: int,
        prices: pd.DataFrame,
        exog: dict[str, pd.DataFrame],
    ) -> np.ndarray:
        train_days = pd.date_range(d - pd.Timedelta(days=window), d - pd.Timedelta(days=1))
        x_tr, owners = self._design(prices, exog, train_days)
        y_tr = prices.reindex(train_days)
        ok = x_tr.notna().all(axis=1).to_numpy() & y_tr.notna().all(axis=1).to_numpy()
        x_tr, y_tr = x_tr[ok], y_tr[ok]
        x_d, _ = self._design(prices, exog, pd.DatetimeIndex([d]))
        if len(y_tr) < 14:  # not enough history: fall back to yesterday's prices
            return prices.reindex([d - pd.Timedelta(days=1)]).to_numpy()[0]

        sc = _Scalers(self.transform)
        sc.price.fit(
            np.concatenate(
                [
                    y_tr.to_numpy().ravel(),
                    x_tr.loc[:, np.asarray(owners) == "price"].to_numpy().ravel(),
                ]
            )
        )
        for e in self.exog:
            sc.exog[e] = PriceTransform(self.transform).fit(
                x_tr.loc[:, np.asarray(owners) == e].to_numpy().ravel()
            )
        xs = self._scale(x_tr, owners, sc)
        xd = np.nan_to_num(self._scale(x_d, owners, sc), nan=0.0)
        ys = sc.price.transform(y_tr.to_numpy())
        # drop constant columns (e.g. a weekday absent from a short window)
        keep = xs.std(axis=0) > 1e-12
        xs, xd = xs[:, keep], xd[:, keep]
        n, p = xs.shape

        z = np.empty(SLOTS)
        for h in range(SLOTS):
            y = ys[:, h]
            noise = ridge_noise_variance(xs, y) if n <= p + 1 else None
            model = LassoLarsIC(criterion="aic", max_iter=2500, noise_variance=noise)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(xs, y)
            z[h] = model.predict(xd)[0]
        return sc.price.inverse(z)


register("lear")(LEAR)
for _w in (56, 84, 364, 728):
    register(f"lear_{_w}", windows=(_w,))(LEAR)
