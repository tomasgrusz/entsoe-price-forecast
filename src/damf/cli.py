"""``damf`` command-line entrypoint.

Commands are stubs until their phase is implemented; they exit with code 2 and say which
phase delivers them.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated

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


@app.command()
def fetch(
    source: Annotated[Source, typer.Option(help="Data source to fetch.")] = Source.all,
    start: Annotated[str | None, typer.Option(help="Start date (YYYY-MM-DD).")] = None,
    end: Annotated[str, typer.Option(help="End date (YYYY-MM-DD or 'today').")] = "today",
    report: Annotated[bool, typer.Option("--report", help="Print a data-quality summary.")] = False,
) -> None:
    """Fetch raw data into the parquet cache."""
    _not_yet("fetch", 1)


@app.command()
def build(
    zone: Annotated[str | None, typer.Option(help="Target zone (default from config).")] = None,
    resolution: Annotated[str | None, typer.Option(help="60min or 15min.")] = None,
) -> None:
    """Build the aligned, leakage-free feature table."""
    _not_yet("build", 2)


@app.command()
def backtest(
    models: Annotated[str | None, typer.Option(help="Comma-separated model names.")] = None,
    period: Annotated[str, typer.Option(help="Period name from config.")] = "test_a",
) -> None:
    """Run a walk-forward backtest."""
    _not_yet("backtest", 3)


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
