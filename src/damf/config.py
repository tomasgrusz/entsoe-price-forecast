"""Configuration: YAML experiment config + zone registry + secrets from the environment.

The ENTSO-E API key is read only from the environment (or a local ``.env`` file) and is held
as a :class:`pydantic.SecretStr`, so it never appears in reprs, logs or tracebacks.
"""

from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from damf.features.availability import PublicationRule

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"

Resolution = Literal["60min", "15min"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- secrets


class Secrets(BaseSettings):
    """Secrets loaded from environment variables or ``.env``. Never log these."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    entsoe_api_key: SecretStr | None = Field(default=None, alias="ENTSOE_API_KEY")

    def require_entsoe_key(self) -> str:
        """Return the ENTSO-E key or raise a helpful error (without echoing any value)."""
        if self.entsoe_api_key is None or not self.entsoe_api_key.get_secret_value().strip():
            raise RuntimeError(
                "ENTSOE_API_KEY is not set. Copy .env.example to .env and add your token."
            )
        return self.entsoe_api_key.get_secret_value().strip()


# --------------------------------------------------------------------------- zones


class WeatherPoint(_Strict):
    name: str
    lat: float
    lon: float
    weight: float = Field(gt=0)


class Zone(_Strict):
    eic: str
    entsoe_area: str
    timezone: str
    role: Literal["target", "neighbour"]
    enabled: bool = True
    holidays_country: str
    weather_points: dict[str, list[WeatherPoint]] = Field(default_factory=dict)


class ZoneRegistry(_Strict):
    target: str
    zones: dict[str, Zone]

    @field_validator("zones")
    @classmethod
    def _one_target(cls, v: dict[str, Zone]) -> dict[str, Zone]:
        targets = [k for k, z in v.items() if z.role == "target"]
        if len(targets) != 1:
            raise ValueError(f"exactly one zone must have role 'target', got {targets}")
        return v

    def model_post_init(self, __context: object) -> None:
        if self.target not in self.zones:
            raise ValueError(f"target zone {self.target!r} not defined in zones")
        if not self.zones[self.target].enabled:
            raise ValueError(f"target zone {self.target!r} is disabled")

    @property
    def enabled(self) -> dict[str, Zone]:
        """Enabled zones, target first."""
        out = {self.target: self.zones[self.target]}
        out.update({k: z for k, z in self.zones.items() if z.enabled and k != self.target})
        return out

    @property
    def neighbours(self) -> dict[str, Zone]:
        return {k: z for k, z in self.enabled.items() if k != self.target}


# --------------------------------------------------------------------------- experiment


class IssueTime(_Strict):
    day_offset: int = -1
    local_time: dt.time = dt.time(11, 0)
    timezone: str = "Europe/Prague"


class Period(_Strict):
    start: dt.date
    end: dt.date | None = None


class Periods(_Strict):
    train_start: dt.date
    validation: Period
    test_a: Period
    test_b: Period
    stress_2022: Period


class FetchConfig(_Strict):
    start: dt.date
    chunk: Literal["month", "year"] = "month"
    refetch_recent_days: int = 7


class EntsoeConfig(_Strict):
    series: list[str] = [
        "da_prices",
        "load_forecast",
        "load_actual",
        "wind_solar_forecast",
        "generation_forecast",
        "generation_actual",
        "installed_capacity",
        "ntc_dayahead",
        "scheduled_exchanges",
        "unavailability_generation",
    ]
    timeout_s: int = 60
    min_request_interval_s: float = Field(default=0.25, ge=0)
    max_attempts: int = Field(default=6, ge=1)
    workers: int = Field(default=6, ge=1, le=16)


class FeatureGroups(_Strict):
    entsoe_core: bool = True
    calendar: bool = True
    fuels: bool = True
    weather: bool = True


class FeaturesConfig(_Strict):
    groups: FeatureGroups = FeatureGroups()
    price_transform: Literal["asinh", "median_mad", "none"] = "asinh"
    residual_load_zones: list[str] = ["CZ", "DE_LU"]
    outage_business_types: list[str] = ["Planned maintenance"]


class FuelsConfig(_Strict):
    source: Literal["csv"] = "csv"
    csv_dir: Path = Path("data/manual")
    settlement_lag_days: int = Field(default=2, ge=2)


class LearConfig(_Strict):
    calibration_windows: list[int] = [56, 84, 364, 728]
    exogenous: list[str] = ["load_fc_CZ", "res_load_fc_DE_LU"]


class GbmTuneConfig(_Strict):
    period: str = "validation"  # must end before the test periods start
    trials: int = 40
    refit_every_days: int = 28  # coarser than the backtest, to keep trials cheap
    seed: int = 0


class GbmConfig(_Strict):
    retrain_every_days: int = 7
    quantiles: list[float] = [0.05, 0.25, 0.5, 0.75, 0.95]
    num_threads: int = 1  # per model; the backtest runs blocks in parallel processes
    tuned_dir: Path = Path("config/tuned")  # optuna results, <model>_<resolution>.json
    params: dict[str, float | int | str] = Field(default_factory=dict)  # overrides defaults
    tune: GbmTuneConfig = GbmTuneConfig()


class NnConfig(_Strict):
    device: Literal["cpu"] = "cpu"
    prefer: list[str] = ["nhits"]
    max_epochs: int = 50
    max_train_days: int = 728


class ModelsConfig(_Strict):
    backtest: list[str]
    lear: LearConfig = LearConfig()
    gbm: GbmConfig = GbmConfig()
    nn: NnConfig = NnConfig()


class AppConfig(_Strict):
    data_dir: Path = Path("data")
    issue_time: IssueTime = IssueTime()
    resolution: Resolution = "60min"
    market_15min_go_live: dt.date
    fetch: FetchConfig
    entsoe: EntsoeConfig = EntsoeConfig()
    periods: Periods
    features: FeaturesConfig = FeaturesConfig()
    fuels: FuelsConfig = FuelsConfig()
    models: ModelsConfig
    zones: ZoneRegistry
    # overrides of damf.features.availability.DEFAULT_RULES, per raw series
    availability: dict[str, PublicationRule] = Field(default_factory=dict)

    def resolve_path(self, p: Path) -> Path:
        """Resolve a config-relative path against the project root."""
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.data_dir)


def _read_yaml(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at top level")
    return data


def load_config(config_path: Path | None = None, zones_path: Path | None = None) -> AppConfig:
    """Load the experiment config and zone registry.

    ``config_path`` defaults to ``$DAMF_CONFIG`` or ``config/default.yaml``;
    ``zones_path`` defaults to ``config/zones.yaml``.
    """
    if config_path is None:
        env = os.environ.get("DAMF_CONFIG")
        config_path = Path(env) if env else CONFIG_DIR / "default.yaml"
    zones_path = zones_path or CONFIG_DIR / "zones.yaml"
    raw = _read_yaml(config_path)
    raw["zones"] = _read_yaml(zones_path)
    return AppConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_secrets() -> Secrets:
    """Secrets singleton (env vars take precedence over ``.env``)."""
    return Secrets()
