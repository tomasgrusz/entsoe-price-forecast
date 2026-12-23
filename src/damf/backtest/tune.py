"""Hyperparameter tuning with optuna on the validation period (never on a test period).

Each trial runs a walk-forward over the validation period with a coarser refit schedule than
the backtest (``models.gbm.tune.refit_every_days``, default 28): fit on everything before a
block, forecast the block, move on. The objective is the MAE over the period; the running MAE
is reported after every block so the median pruner can stop poor trials early. The first trial
is the current defaults, so tuning can only improve on them (on validation).

Trials run in threads (LightGBM releases the GIL; each model uses ``num_threads`` threads).
With several threads the trial order, and so the exact result, isn't reproducible.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import optuna
import pandas as pd

from damf.backtest.walk_forward import git_commit, period_days
from damf.config import AppConfig
from damf.features.build import FeatureTable, config_hash
from damf.models.base import TARGET, create
from damf.models.gbm import DEFAULT_PARAMS, tuned_path

log = logging.getLogger(__name__)

TUNABLE = ("lgbm_global", "lgbm_per_period")


def search_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "objective": trial.suggest_categorical("objective", ["l1", "l2", "huber"]),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_boost_round": trial.suggest_int("num_boost_round", 200, 1500, step=100),
        "num_leaves": trial.suggest_int("num_leaves", 7, 255, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 300, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
        "halflife_days": trial.suggest_categorical("halflife_days", [0, 180, 365, 730, 1460]),
    }


def check_period(cfg: AppConfig, days: pd.DatetimeIndex) -> None:
    """Refuse to tune on data that overlaps a test period."""
    first_test = min(cfg.periods.test_a.start, cfg.periods.test_b.start)
    if days[-1].date() >= first_test:
        raise ValueError(
            f"tuning period ends {days[-1].date()}, on or after the first test day {first_test}"
        )


def walk_forward_mae(
    cfg: AppConfig,
    table: FeatureTable,
    model_name: str,
    params: dict[str, Any],
    days: pd.DatetimeIndex,
    refit_every: int,
    trial: optuna.Trial | None = None,
) -> float:
    """MAE of a coarse walk-forward over ``days``; reports to ``trial`` after each block."""
    data = table.data
    model = create(model_name, cfg, table.features, **params)
    blocks = [days[i : i + refit_every] for i in range(0, len(days), refit_every)]
    abs_err: list[np.ndarray] = []
    for step, block in enumerate(blocks):
        history = data[(data["delivery_date"] < block[0]) & data[TARGET].notna()]
        rows = data[data["delivery_date"].isin(block) & data[TARGET].notna()]
        model.fit(history)
        blind = rows.assign(**{TARGET: np.nan})
        pred = model.predict(blind, history)["point"].to_numpy()
        abs_err.append(np.abs(pred - rows[TARGET].to_numpy()))
        if trial is not None:
            trial.report(float(np.mean(np.concatenate(abs_err))), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(np.concatenate(abs_err)))


def tune(
    cfg: AppConfig,
    table: FeatureTable,
    model_name: str,
    trials: int | None = None,
    n_jobs: int = -1,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run the optuna study and store the best params at ``tuned_path``; returns the record."""
    if model_name not in TUNABLE:
        raise ValueError(f"tuning is implemented for {', '.join(TUNABLE)}, not {model_name!r}")
    tc = cfg.models.gbm.tune
    days = period_days(cfg, tc.period, table)
    check_period(cfg, days)
    n_trials = trials or tc.trials
    log.info(
        "tuning %s on %s (%s .. %s, %d days), %d trials, refit every %d days",
        model_name,
        tc.period,
        days[0].date(),
        days[-1].date(),
        len(days),
        n_trials,
        tc.refit_every_days,
    )

    def objective(trial: optuna.Trial) -> float:
        params = search_space(trial)
        return walk_forward_mae(cfg, table, model_name, params, days, tc.refit_every_days, trial)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=tc.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=3),
    )
    study.enqueue_trial({k: DEFAULT_PARAMS[k] for k in DEFAULT_PARAMS})

    def progress(study: optuna.Study, t: optuna.trial.FrozenTrial) -> None:
        done = len(study.trials)
        value = f"{t.value:.3f}" if t.value is not None else "pruned"
        log.info(
            "[%d/%d] trial %d: %s (best %.3f)", done, n_trials, t.number, value, study.best_value
        )

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=n_jobs,
        timeout=timeout_s,
        callbacks=[progress],
        gc_after_trial=True,
    )
    states = pd.Series([t.state.name for t in study.trials]).value_counts().to_dict()
    record = {
        "model": model_name,
        "resolution": table.resolution,
        "period": tc.period,
        "first_day": f"{days[0]:%Y-%m-%d}",
        "last_day": f"{days[-1]:%Y-%m-%d}",
        "refit_every_days": tc.refit_every_days,
        "best_mae": study.best_value,
        "default_mae": study.trials[0].value,
        "params": study.best_params,
        "trials": states,
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    path = tuned_path(cfg, model_name, table.resolution)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    log.info(
        "best MAE %.3f (defaults %.3f), saved to %s", study.best_value, record["default_mae"], path
    )
    return record
