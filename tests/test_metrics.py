from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from damf.backtest import metrics as m


def test_point_metrics_known_values() -> None:
    y = np.array([10.0, -5.0, 20.0, np.nan])
    f = np.array([12.0, 5.0, 20.0, 1.0])
    assert m.mae(y, f) == pytest.approx(4.0)
    assert m.rmse(y, f) == pytest.approx(np.sqrt((4 + 100 + 0) / 3))
    assert m.smape(y, f) == pytest.approx(100 * np.mean([4 / 22, 20 / 10, 0]))
    out = m.point_metrics(y, f, ref=np.array([10.0, 0.0, 30.0, 0.0]))
    assert out["rMAE"] == pytest.approx(4.0 / 5.0)


def test_smape_skips_double_zero() -> None:
    assert m.smape(np.array([0.0, 10.0]), np.array([0.0, 10.0])) == 0.0


def test_negative_price_scores() -> None:
    y = np.array([-1.0, -2.0, 5.0, 6.0])
    f = np.array([-0.5, 3.0, -1.0, 6.0])
    precision, recall = m.negative_price_scores(y, f)
    assert precision == pytest.approx(0.5) and recall == pytest.approx(0.5)


def test_top_share_mae_uses_actual_spikes() -> None:
    y = np.arange(100.0)
    f = y.copy()
    f[-5:] += 10
    assert m.top_share_mae(y, f, 0.05) == pytest.approx(10.0)


def test_pinball_and_coverage() -> None:
    y = np.array([0.0, 10.0])
    assert m.pinball(y, np.array([5.0, 5.0]), 0.9) == pytest.approx((0.1 * 5 + 0.9 * 5) / 2)
    assert m.coverage(y, np.array([-1.0, 11.0]), np.array([1.0, 12.0])) == 0.5


def _days(n: int, per_day: int = 24) -> pd.Series:
    return pd.Series(np.repeat(pd.date_range("2024-01-01", periods=n), per_day))


def test_dm_detects_better_forecast() -> None:
    rng = np.random.default_rng(1)
    days = _days(200)
    actual = pd.Series(rng.normal(50, 10, len(days)))
    good = actual + rng.normal(0, 1, len(days))
    bad = actual + rng.normal(0, 5, len(days))
    p = m.dm_matrix({"bad": bad, "good": good}, actual, days)
    assert p.loc["bad", "good"] < 0.01  # good is significantly better than bad
    assert p.loc["good", "bad"] > 0.99
    assert np.isnan(p.loc["good", "good"])


def test_dm_on_equal_quality_is_not_significant() -> None:
    rng = np.random.default_rng(2)
    days = _days(300)
    actual = pd.Series(rng.normal(50, 10, len(days)))
    a = actual + rng.normal(0, 3, len(days))
    b = actual + rng.normal(0, 3, len(days))
    _, p = m.dm_test(m.daily_loss(a - actual, days), m.daily_loss(b - actual, days))
    assert 0.01 < p < 0.99


def test_daily_loss_handles_dst_days() -> None:
    days = pd.Series([pd.Timestamp("2024-03-31")] * 23 + [pd.Timestamp("2024-04-01")] * 24)
    loss = m.daily_loss(pd.Series(np.ones(47)), days)
    assert loss.tolist() == [1.0, 1.0]
