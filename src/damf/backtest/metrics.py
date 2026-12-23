"""Point/probabilistic/event metrics and the multivariate Diebold–Mariano test.

All functions take aligned arrays (one entry per delivery period) and ignore periods where the
actual or the forecast is missing.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats


def _clean(y: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    ok = np.isfinite(y) & np.isfinite(f)
    return y[ok], f[ok]


def mae(y: np.ndarray, f: np.ndarray) -> float:
    y, f = _clean(y, f)
    return float(np.mean(np.abs(y - f))) if len(y) else np.nan


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    y, f = _clean(y, f)
    return float(np.sqrt(np.mean((y - f) ** 2))) if len(y) else np.nan


def smape(y: np.ndarray, f: np.ndarray) -> float:
    """Symmetric MAPE in %, ``2|y-f| / (|y|+|f|)``; periods where both are 0 are skipped."""
    y, f = _clean(y, f)
    den = np.abs(y) + np.abs(f)
    ok = den > 0
    return float(100 * np.mean(2 * np.abs(y - f)[ok] / den[ok])) if ok.any() else np.nan


def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> float:
    y, f = _clean(y, q_pred)
    d = y - f
    return float(np.mean(np.maximum(q * d, (q - 1) * d))) if len(y) else np.nan


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))) if ok.any() else np.nan


def negative_price_scores(y: np.ndarray, f: np.ndarray) -> tuple[float, float]:
    """Precision and recall of predicting a negative price (forecast < 0 vs actual < 0)."""
    y, f = _clean(y, f)
    pred, act = f < 0, y < 0
    tp = np.sum(pred & act)
    precision = tp / pred.sum() if pred.any() else np.nan
    recall = tp / act.sum() if act.any() else np.nan
    return float(precision), float(recall)


def top_share_mae(y: np.ndarray, f: np.ndarray, share: float = 0.05) -> float:
    """MAE on the periods whose *actual* price is in the top ``share``."""
    y, f = _clean(y, f)
    if not len(y):
        return np.nan
    thr = np.quantile(y, 1 - share)
    sel = y >= thr
    return float(np.mean(np.abs(y[sel] - f[sel])))


def point_metrics(y: np.ndarray, f: np.ndarray, ref: np.ndarray | None = None) -> dict[str, float]:
    """MAE, RMSE, sMAPE, rMAE (vs ``ref``, on the same periods), event metrics."""
    out = {"MAE": mae(y, f), "RMSE": rmse(y, f), "sMAPE": smape(y, f)}
    if ref is not None:
        y_, f_, r_ = (np.asarray(a, dtype=float) for a in (y, f, ref))
        ok = np.isfinite(y_) & np.isfinite(f_) & np.isfinite(r_)
        out["rMAE"] = mae(y_[ok], f_[ok]) / mae(y_[ok], r_[ok])
    p, r = negative_price_scores(y, f)
    out |= {"neg_precision": p, "neg_recall": r, "MAE_top5": top_share_mae(y, f)}
    return out


# --------------------------------------------------------------------------- Diebold–Mariano


def daily_loss(errors: pd.Series, days: pd.Series, norm: int = 1) -> pd.Series:
    """Per-day loss: mean |e|^norm over the day's periods (handles 23/24/25-period days)."""
    return (errors.abs() ** norm).groupby(days.to_numpy()).mean()


def dm_test(loss_a: pd.Series, loss_b: pd.Series) -> tuple[float, float]:
    """One-sided multivariate DM test (Ziel & Weron, 2018).

    Inputs are per-day losses of forecasts A and B. H0: B is not more accurate than A;
    a small p-value means B is significantly better than A. Returns (statistic, p-value).
    """
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    if n < 2 or np.std(d, ddof=1) == 0:
        return np.nan, np.nan
    stat = d.mean() / (np.std(d, ddof=1) / np.sqrt(n))
    return float(stat), float(1 - stats.norm.cdf(stat))


def dm_matrix(
    forecasts: Mapping[str, pd.Series], actual: pd.Series, days: pd.Series, norm: int = 1
) -> pd.DataFrame:
    """p-values for every ordered pair: cell (row A, column B) tests "B better than A".

    Only days where every model has a forecast for every period are compared.
    """
    errs = {m: f - actual for m, f in forecasts.items()}
    complete = pd.concat(errs, axis=1).notna().all(axis=1).groupby(days.to_numpy()).all()
    keep = complete[complete].index
    losses = {m: daily_loss(e, days, norm).reindex(keep) for m, e in errs.items()}
    names = list(forecasts)
    out = pd.DataFrame(np.nan, index=names, columns=names)
    for a in names:
        for b in names:
            if a != b:
                out.loc[a, b] = dm_test(losses[a], losses[b])[1]
    return out
