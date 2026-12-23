"""``damf`` command-line entrypoint.

Commands are stubs until their phase is implemented; they exit with code 2 and say which
phase delivers them.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import typer

from damf.config import AppConfig, load_config
from damf.logging_utils import setup_logging

app = typer.Typer(help="Day-ahead electricity price forecasting (CZ + neighbours).")
log = logging.getLogger(__name__)


class Source(StrEnum):
    entsoe = "entsoe"
    weather = "weather"
    fuels = "fuels"
    all = "all"


class _State:
    config_path: Path | None = None


_state = _State()


def _config() -> AppConfig:
    return load_config(_state.config_path)


def _not_yet(command: str, phase: int) -> None:
    log.error("`damf %s` is not implemented yet (Phase %d).", command, phase)
    raise typer.Exit(code=2)


@app.callback()
def main(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Experiment YAML (default: config/default.yaml)."),
    ] = None,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Global options."""
    setup_logging(log_level)
    _state.config_path = config


def _parse_date(value: str) -> dt.date:
    """'today', 'tomorrow', 'yesterday' (Europe/Prague) or YYYY-MM-DD."""
    today = pd.Timestamp.now(tz="Europe/Prague").date()
    rel = {"today": 0, "tomorrow": 1, "yesterday": -1}
    if value in rel:
        return today + dt.timedelta(days=rel[value])
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise typer.BadParameter(f"not a date: {value!r}") from None


def _csv(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


@app.command()
def fetch(
    source: Annotated[Source, typer.Option(help="Data source to fetch.")] = Source.all,
    start: Annotated[
        str | None, typer.Option(help="First local date (YYYY-MM-DD). Default: config.")
    ] = None,
    end: Annotated[
        str, typer.Option(help="Last local date, inclusive (YYYY-MM-DD, today, tomorrow).")
    ] = "today",
    series: Annotated[
        str | None, typer.Option(help="Comma-separated ENTSO-E series (default: config).")
    ] = None,
    zones: Annotated[
        str | None, typer.Option(help="Comma-separated zones (default: all enabled).")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Refetch cached chunks too.")] = False,
    report: Annotated[
        bool, typer.Option("--report", help="Print a data-quality summary afterwards.")
    ] = False,
    report_only: Annotated[
        bool, typer.Option("--report-only", help="Only print the data-quality summary.")
    ] = False,
) -> None:
    """Fetch raw data into the parquet cache (incremental: only missing or recent chunks)."""
    from damf.fetchers.entsoe import AuthError, EntsoeFetcher
    from damf.quality import quality_report
    from damf.storage import RawStore

    cfg = _config()
    failed = False
    if not report_only:
        first = _parse_date(start) if start else cfg.fetch.start
        last = _parse_date(end)
        if source in (Source.entsoe, Source.all):
            try:
                summary = EntsoeFetcher(cfg).run(
                    first, last, series=_csv(series), zones=_csv(zones), force=force
                )
            except (AuthError, RuntimeError, ValueError) as e:
                log.error("%s", e)
                raise typer.Exit(code=1) from None
            log.info("entsoe: %s", summary)
            for item in summary.failed:
                log.error("failed chunk: %s (re-run to retry)", item)
            failed = bool(summary.failed)
        if source in (Source.weather, Source.fuels, Source.all):
            log.warning("weather and fuel fetchers arrive in Phase 5; skipped.")
    if report or report_only:
        df = quality_report(RawStore(cfg.data_path), cfg.issue_time.timezone)
        if df.empty:
            typer.echo("No raw data cached yet.")
        else:
            out = cfg.data_path / "reports" / "data_quality.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
            with pd.option_context(
                "display.max_rows", None, "display.width", 250, "display.max_colwidth", 60
            ):
                typer.echo(df.fillna("").to_string(index=False))
            typer.echo(f"\nSaved to {out}")
    if failed:
        raise typer.Exit(code=1)


@app.command()
def build(
    zone: Annotated[str | None, typer.Option(help="Target zone (default from config).")] = None,
    resolution: Annotated[
        str | None, typer.Option(help="60min or 15min (default from config).")
    ] = None,
    start: Annotated[
        str | None, typer.Option(help="First delivery date (default: config train start).")
    ] = None,
    end: Annotated[
        str, typer.Option(help="Last delivery date, inclusive (YYYY-MM-DD, today, tomorrow).")
    ] = "tomorrow",
    lenient_outages: Annotated[
        bool,
        typer.Option(
            "--lenient-outages",
            help="Oracle experiment: also use outage notices revised after issue time. "
            "Writes a separate *_lenient_outages table; never use for headline results.",
        ),
    ] = False,
) -> None:
    """Build the aligned, leakage-free feature table."""
    from damf.features.build import LeakageError, build_features, save_table

    cfg = _config()
    if resolution not in (None, "60min", "15min"):
        raise typer.BadParameter("resolution must be 60min or 15min")
    res: Literal["60min", "15min"] | None = resolution  # type: ignore[assignment]
    first = _parse_date(start) if start else cfg.periods.train_start
    try:
        table = build_features(
            cfg,
            first,
            _parse_date(end),
            resolution=res,
            zone=zone,
            variant="lenient_outages" if lenient_outages else "default",
        )
    except LeakageError as e:
        log.error("%s", e)
        raise typer.Exit(code=1) from None
    path = save_table(cfg, table)
    df = table.data
    per_day = df.groupby("delivery_date").size().value_counts().sort_index()
    nan = df[table.features].isna().mean().sort_values(ascending=False)
    typer.echo(f"Saved {path}")
    typer.echo(
        f"{len(df)} rows, {df['delivery_date'].nunique()} days "
        f"({df['delivery_date'].min():%Y-%m-%d} .. {df['delivery_date'].max():%Y-%m-%d}), "
        f"{len(table.features)} features "
        f"(A: {len(table.columns_for({'A'}))}, B: {len(table.columns_for({'B'}))})"
    )
    typer.echo("periods per day: " + ", ".join(f"{k}: {v} days" for k, v in per_day.items()))
    typer.echo(
        f"days without target price: {df.groupby('delivery_date')['price'].count().eq(0).sum()}"
    )
    typer.echo("features with > 5% missing:")
    typer.echo(nan[nan > 0.05].round(3).to_string() if (nan > 0.05).any() else "  none")
    if table.is_oracle:
        typer.echo(
            f"ORACLE table: {len(table.leaky)} outage features may use data published after "
            "issue time (experiment only); all other features passed the leakage check"
        )
    else:
        typer.echo("leakage check: passed (no feature uses data published after its issue time)")


@app.command()
def backtest(
    models: Annotated[
        str, typer.Option(help="Comma-separated model names (naive_mix is always added).")
    ] = "naive_d1,naive_d7,naive_mix,lear,lgbm_global,lgbm_per_period,lgbm_quantile",
    period: Annotated[str, typer.Option(help="Period name from config.")] = "test_a",
    resolution: Annotated[str | None, typer.Option(help="60min or 15min.")] = None,
    variant: Annotated[
        str, typer.Option(help="Feature table variant (default or lenient_outages).")
    ] = "default",
    jobs: Annotated[int, typer.Option(help="Parallel worker processes (-1 = all cores).")] = -1,
) -> None:
    """Run a walk-forward backtest and print the metrics table."""
    from damf.backtest.walk_forward import run_backtest
    from damf.features.build import load_table
    from damf.models.base import available_models

    cfg = _config()
    names = _csv(models) or []
    unknown = set(names) - set(available_models())
    if unknown:
        raise typer.BadParameter(
            f"unknown models {sorted(unknown)}; available: {', '.join(available_models())}"
        )
    if period not in type(cfg.periods).model_fields or period == "train_start":
        raise typer.BadParameter(f"unknown period {period!r}")
    try:
        table = load_table(cfg, resolution=resolution, variant=variant)
    except FileNotFoundError as e:
        log.error("%s", e)
        raise typer.Exit(code=1) from None
    if resolution and resolution != cfg.resolution:
        cfg = cfg.model_copy(update={"resolution": resolution})
    res = run_backtest(cfg, table, names, period, n_jobs=jobs)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        typer.echo(
            f"\nRun {res.run_id} ({table.resolution}, {period})"
            + ("  [ORACLE table]" if table.is_oracle else "")
        )
        typer.echo(res.metrics.to_string())
    typer.echo(f"\nSaved forecasts, metrics.csv and dm_pvalues.csv to {res.path}")


@app.command()
def tune(
    model: Annotated[str, typer.Option(help="lgbm_global or lgbm_per_period.")] = "lgbm_global",
    trials: Annotated[int | None, typer.Option(help="Number of trials (default: config).")] = None,
    resolution: Annotated[str | None, typer.Option(help="60min or 15min.")] = None,
    jobs: Annotated[
        int, typer.Option(help="Trials run in parallel threads (-1 = all cores).")
    ] = -1,
    timeout: Annotated[float | None, typer.Option(help="Stop after this many seconds.")] = None,
) -> None:
    """Tune LightGBM hyperparameters with optuna on the validation period."""
    import os

    from damf.backtest.tune import tune as run_tune
    from damf.features.build import load_table

    cfg = _config()
    try:
        table = load_table(cfg, resolution=resolution)
    except FileNotFoundError as e:
        log.error("%s", e)
        raise typer.Exit(code=1) from None
    if resolution and resolution != cfg.resolution:
        cfg = cfg.model_copy(update={"resolution": resolution})
    n_jobs = (os.cpu_count() or 1) if jobs == -1 else jobs
    try:
        rec = run_tune(cfg, table, model, trials=trials, n_jobs=n_jobs, timeout_s=timeout)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    typer.echo(
        f"\n{model} ({rec['resolution']}): validation MAE {rec['best_mae']:.3f} "
        f"(defaults {rec['default_mae']:.3f}), trials {rec['trials']}"
    )
    typer.echo(json.dumps(rec["params"], indent=2))


@app.command()
def ablation(
    model: Annotated[str, typer.Option(help="Model family for the ablation.")] = "lgbm_global",
    period: Annotated[str, typer.Option(help="Period name from config.")] = "test_a",
) -> None:
    """Run the feature-group ablation (A, A+B, A+B+C, A+B+C+D, A+B+D)."""
    _not_yet("ablation", 5)


@app.command()
def report(run_id: Annotated[str, typer.Option(help="Backtest run id.")]) -> None:
    """Render the results report for a run."""
    _not_yet("report", 7)


@app.command()
def forecast(
    date: Annotated[str, typer.Option(help="Delivery date or 'tomorrow'.")] = "tomorrow",
) -> None:
    """Live forecast: fetch latest data, predict, store."""
    _not_yet("forecast", 8)


@app.command("show-config")
def show_config() -> None:
    """Validate and print the resolved configuration (no secrets)."""
    cfg = _config()
    typer.echo(cfg.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
