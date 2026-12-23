"""Walk-forward backtest and forecast storage.

For each delivery day D in the period: the model is (re)fitted on rows with
``delivery_date < D`` and a known target (daily for LEAR, every ``refit_every`` days
otherwise, on a schedule anchored to the first day of the period, so serial and parallel runs
refit on the same days), then predicts the rows of D, whose target is blanked first. Features
in those rows were already restricted to data available at D's issue time by the feature
builder.

Forecasts are stored as ``<data>/forecasts/<run_id>/<model>.parquet`` with run id, config hash,
git commit and table variant in the file metadata, plus ``manifest.json`` and
``metrics.csv`` / ``dm_pvalues.csv`` for the run.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from joblib import Parallel, delayed

from damf.backtest.metrics import coverage, dm_matrix, pinball, point_metrics
from damf.config import PROJECT_ROOT, AppConfig, Period
from damf.features.build import FeatureTable, config_hash
from damf.models.base import COMPONENT_PREFIX, TARGET, Forecaster, create

log = logging.getLogger(__name__)

REFERENCE = "naive_mix"


@dataclass
class RunResult:
    run_id: str
    path: Path
    forecasts: dict[str, pd.DataFrame]  # model -> [delivery_date, period, actual, point, ...]
    metrics: pd.DataFrame
    dm_pvalues: pd.DataFrame


def period_days(cfg: AppConfig, period: str, table: FeatureTable) -> pd.DatetimeIndex:
    """Delivery days of a named period, clipped to days with a target in the table."""
    p: Period = getattr(cfg.periods, period)
    have = table.data.loc[table.data[TARGET].notna(), "delivery_date"]
    last = have.max().date()
    end = min(p.end, last) if p.end else last
    days = pd.date_range(p.start, end)
    return days[days.isin(have.unique())]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --------------------------------------------------------------------------- core loop


def _predict_days(
    model: Forecaster,
    data: pd.DataFrame,
    days: Sequence[pd.Timestamp],
    anchor: pd.Timestamp | None = None,
) -> list[pd.DataFrame]:
    """Walk forward over ``days`` with one model instance (sequential refits).

    The model is refitted on the first day of each ``refit_every``-day block counted from
    ``anchor`` (default: the first day), or on the first day present in a block.
    """
    out: list[pd.DataFrame] = []
    if not len(days):
        return out
    anchor = anchor if anchor is not None else days[0]
    fitted_block: int | None = None
    for d in days:
        history = data[(data["delivery_date"] < d) & data[TARGET].notna()]
        block = (d - anchor).days // model.refit_every
        if block != fitted_block:
            model.fit(history)
            fitted_block = block
        day = data[data["delivery_date"] == d].copy()
        if day.empty:
            log.warning("%s: no rows for %s in the feature table, skipped", model.name, d.date())
            continue
        day[TARGET] = np.nan  # the model never sees the actual of the day it forecasts
        pred = model.predict(day, history)
        if not pred.index.equals(day.index):
            raise ValueError(f"{model.name}: predictions must be indexed like the day's rows")
        out.append(pred)
    return out


def forecast_model(
    cfg: AppConfig, name: str, table: FeatureTable, days: pd.DatetimeIndex, n_jobs: int = -1
) -> pd.DataFrame:
    """Walk-forward forecasts of one model; returns rows of ``days`` with ``point`` etc."""
    model = create(name, cfg, table.features)
    data = table.data
    t0 = time.monotonic()
    if model.parallel_days and len(days) > 1 and n_jobs != 1:
        # refit blocks are independent: split into contiguous chunks of whole blocks
        blocks = np.asarray((days - days[0]).days // model.refit_every)
        ids = np.unique(blocks)
        groups = [g for g in np.array_split(ids, min(len(ids), 32)) if len(g)]
        chunks = [list(days[np.isin(blocks, g)]) for g in groups]
        parts = Parallel(n_jobs=n_jobs, verbose=0)(
            delayed(_predict_days)(create(name, cfg, table.features), data, c, days[0])
            for c in chunks
        )
        preds = [p for chunk in parts for p in chunk]
    else:
        preds = _predict_days(model, data, list(days))
    log.info("%s: %d days in %.0fs", name, len(days), time.monotonic() - t0)
    return pd.concat(preds)


def _frame(
    table: FeatureTable, pred: pd.DataFrame, column: str, quantiles: bool = True
) -> pd.DataFrame:
    rows = table.data.loc[pred.index]
    out = pd.DataFrame(
        {
            "delivery_date": rows["delivery_date"],
            "period": rows["period"],
            "local_time": rows["local_time"],
            "actual": rows[TARGET],
            "point": pred[column],
        },
        index=pred.index,
    )
    if quantiles:
        for q in [c for c in pred.columns if c.startswith("q") and c[1:].isdigit()]:
            out[q] = pred[q]
    return out


def run_backtest(
    cfg: AppConfig,
    table: FeatureTable,
    models: Sequence[str],
    period: str,
    n_jobs: int = -1,
) -> RunResult:
    """Run the walk-forward backtest for ``models`` over a named period and store everything."""
    days = period_days(cfg, period, table)
    if not len(days):
        raise ValueError(f"no delivery days with a target in period {period!r}")
    names = list(dict.fromkeys([REFERENCE, *models]))
    run_id = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S") + f"_{period}"
    path = cfg.data_path / "forecasts" / run_id
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": run_id,
        "period": period,
        "first_day": f"{days[0]:%Y-%m-%d}",
        "last_day": f"{days[-1]:%Y-%m-%d}",
        "zone": table.zone,
        "resolution": table.resolution,
        "table_variant": table.variant,
        "oracle": table.is_oracle,
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    log.info(
        "run %s: %s, %d days (%s .. %s)",
        run_id,
        ", ".join(names),
        len(days),
        meta["first_day"],
        meta["last_day"],
    )
    forecasts: dict[str, pd.DataFrame] = {}
    settings: dict[str, object] = {}
    for name in names:
        settings[name] = create(name, cfg, table.features).describe()
        pred = forecast_model(cfg, name, table, days, n_jobs=n_jobs)
        forecasts[name] = _frame(table, pred, "point")
        for comp in [c for c in pred.columns if c.startswith(COMPONENT_PREFIX)]:
            forecasts[comp.removeprefix(COMPONENT_PREFIX)] = _frame(
                table, pred, comp, quantiles=False
            )
    for name, df in forecasts.items():
        _write(path / f"{name}.parquet", df, {**meta, "model": name})
    metrics, dm = evaluate(forecasts)
    metrics.to_csv(path / "metrics.csv")
    dm.to_csv(path / "dm_pvalues.csv")
    manifest = {**meta, "models": list(forecasts), "model_settings": settings}
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return RunResult(run_id, path, forecasts, metrics, dm)


def evaluate(forecasts: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics table (rMAE vs naive_mix) and DM p-value matrix for a set of forecasts."""
    ref = forecasts[REFERENCE]
    rows = {}
    for name, df in forecasts.items():
        rows[name] = point_metrics(
            df["actual"].to_numpy(),
            df["point"].to_numpy(),
            ref["point"].reindex(df.index).to_numpy(),
        ) | quantile_metrics(df)
    metrics = pd.DataFrame(rows).T.sort_values("MAE")
    dm = dm_matrix(
        {n: f["point"] for n, f in forecasts.items()}, ref["actual"], ref["delivery_date"]
    )
    return metrics, dm


def quantile_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Mean pinball loss over the stored quantiles and coverage of the q05-q95 interval."""
    cols = [c for c in df.columns if c.startswith("q") and c[1:].isdigit()]
    if not cols:
        return {"pinball": np.nan, "cov90": np.nan}
    y = df["actual"].to_numpy()
    out = {
        "pinball": float(np.mean([pinball(y, df[c].to_numpy(), int(c[1:]) / 100) for c in cols]))
    }
    out["cov90"] = (
        coverage(y, df["q05"].to_numpy(), df["q95"].to_numpy())
        if {"q05", "q95"} <= set(cols)
        else np.nan
    )
    return out


def _write(path: Path, df: pd.DataFrame, meta: dict[str, object]) -> None:
    t = pa.Table.from_pandas(df, preserve_index=True)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), b"damf": json.dumps(meta).encode()})
    pq.write_table(t, path, compression="zstd")


def load_run(cfg: AppConfig, run_id: str) -> tuple[dict[str, object], dict[str, pd.DataFrame]]:
    """Manifest and forecasts of a stored run."""
    path = cfg.data_path / "forecasts" / run_id
    manifest = json.loads((path / "manifest.json").read_text())
    return manifest, {m: pd.read_parquet(path / f"{m}.parquet") for m in manifest["models"]}
