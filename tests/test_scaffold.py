"""Phase 0: config loading, secret handling, CLI wiring."""

from __future__ import annotations

import logging

import pytest
from typer.testing import CliRunner

from damf.cli import app
from damf.config import Secrets, load_config
from damf.logging_utils import RedactSecretsFilter

runner = CliRunner()


def test_default_config_loads() -> None:
    cfg = load_config()
    assert cfg.zones.target == "CZ"
    assert cfg.resolution == "60min"
    assert cfg.fuels.settlement_lag_days >= 2
    assert cfg.periods.test_a.start.isoformat() == "2024-01-01"


def test_hu_present_but_disabled() -> None:
    cfg = load_config()
    assert "HU" in cfg.zones.zones
    assert not cfg.zones.zones["HU"].enabled
    assert "HU" not in cfg.zones.enabled
    assert list(cfg.zones.enabled)[0] == "CZ"
    assert set(cfg.zones.neighbours) == {"DE_LU", "AT", "PL", "SK"}


def test_eic_codes_match_entsoe_py() -> None:
    from entsoe.mappings import Area

    cfg = load_config()
    for name, zone in cfg.zones.zones.items():
        assert Area[zone.entsoe_area].code == zone.eic, name


def test_secret_not_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENTSOE_API_KEY", "super-secret-token")
    s = Secrets(_env_file=None)  # type: ignore[call-arg]
    assert "super-secret-token" not in repr(s)
    assert "super-secret-token" not in str(s.model_dump())
    assert s.require_entsoe_key() == "super-secret-token"


def test_missing_secret_error_is_helpful(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    s = Secrets(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(RuntimeError, match="ENTSOE_API_KEY is not set"):
        s.require_entsoe_key()


def test_log_redaction() -> None:
    rec = logging.LogRecord(
        "x",
        logging.INFO,
        __file__,
        1,
        "GET https://web-api.tp.entsoe.eu/api?securityToken=abc123&documentType=A44",
        None,
        None,
    )
    RedactSecretsFilter().filter(rec)
    assert "abc123" not in rec.getMessage()
    assert "securityToken=***" in rec.getMessage()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ["fetch", "build", "backtest", "ablation", "report", "forecast"]:
        assert cmd in result.output


def test_cli_show_config() -> None:
    result = runner.invoke(app, ["show-config"])
    assert result.exit_code == 0
    assert '"target": "CZ"' in result.output


def test_cli_stub_exits_nonzero() -> None:
    result = runner.invoke(app, ["ablation"])
    assert result.exit_code == 2
