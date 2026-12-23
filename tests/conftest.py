from __future__ import annotations

from pathlib import Path

import pytest

from damf.config import AppConfig, load_config


@pytest.fixture
def cfg(tmp_path: Path) -> AppConfig:
    """Default config with data written to a temp dir and no request throttling."""
    base = load_config()
    entsoe = base.entsoe.model_copy(update={"min_request_interval_s": 0.0, "max_attempts": 3})
    return base.model_copy(update={"data_dir": tmp_path / "data", "entsoe": entsoe})


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retries back off for real in production; in tests they must be instant."""
    import damf.fetchers.base as base

    orig = base.with_retries

    def fast(fn, max_attempts, wait_min_s=0.0, wait_max_s=0.0):  # type: ignore[no-untyped-def]
        return orig(fn, max_attempts, wait_min_s=0.0, wait_max_s=0.0)

    monkeypatch.setattr("damf.fetchers.entsoe.with_retries", fast)


@pytest.fixture(autouse=True)
def _cli_uses_temp_data(cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI commands in tests read and write the temp data dir, never the real ``data/``."""
    monkeypatch.setattr("damf.cli._config", lambda: cfg)
