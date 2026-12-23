"""Common model interface and registry.

A model sees the feature table in day-ahead fashion: to forecast delivery day D it is fitted
on ``history`` (rows with ``delivery_date < D`` and a known target) and asked to predict the
rows of day D. Rows of day D carry only features available at D's issue time (enforced by the
feature builder), so a model can't leak by construction as long as it uses only its arguments.

``predict`` returns a DataFrame indexed like ``day`` with a ``point`` column, optional quantile
columns ``q05``, ``q25``, ... and optional extra point forecasts named ``component:<model>``,
which the backtest stores as separate models (e.g. the individual LEAR windows).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

import pandas as pd

from damf.config import AppConfig

TARGET = "price"
COMPONENT_PREFIX = "component:"


def quantile_column(q: float) -> str:
    return f"q{round(q * 100):02d}"


class Forecaster(ABC):
    """Base class for all models."""

    name: ClassVar[str] = "base"
    #: refit every this many days in the walk-forward backtest (1 = daily recalibration)
    refit_every: int = 1
    #: True if per-day forecasts are independent given the history, so the backtest may run
    #: days in parallel worker processes
    parallel_days: bool = False
    quantiles: tuple[float, ...] = ()

    def __init__(self, cfg: AppConfig, features: list[str], **params: Any) -> None:
        self.cfg = cfg
        self.features = features
        self.params = params

    def fit(self, history: pd.DataFrame) -> None:  # noqa: B027  (optional for naive models)
        """Fit on rows with ``delivery_date < D`` and a known target."""

    @abstractmethod
    def predict(self, day: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        """Forecast the rows of one delivery day."""

    def describe(self) -> dict[str, Any]:
        """Settings worth recording with a run (hyperparameters etc.)."""
        return {"refit_every": self.refit_every, **self.params}


ModelFactory = Callable[..., Forecaster]
_REGISTRY: dict[str, tuple[type[Forecaster], dict[str, Any]]] = {}


def register(name: str, **params: Any) -> Callable[[type[Forecaster]], type[Forecaster]]:
    """Class decorator registering a model under ``name`` with fixed constructor params.

    The same class can be registered several times with different params.
    """

    def deco(cls: type[Forecaster]) -> type[Forecaster]:
        if name in _REGISTRY:
            raise ValueError(f"model {name!r} registered twice")
        _REGISTRY[name] = (cls, params)
        return cls

    return deco


def available_models() -> list[str]:
    _load_builtin()
    return sorted(_REGISTRY)


def create(name: str, cfg: AppConfig, features: list[str], **overrides: Any) -> Forecaster:
    """Instantiate a registered model; ``overrides`` are extra constructor params."""
    _load_builtin()
    if name not in _REGISTRY:
        raise ValueError(f"unknown model {name!r}; available: {', '.join(sorted(_REGISTRY))}")
    cls, params = _REGISTRY[name]
    model = cls(cfg, features, **{**params, **overrides})
    model.name = name  # type: ignore[misc]
    return model


def _load_builtin() -> None:
    # importing the modules runs their @register decorators
    from damf.models import gbm, lear, naive  # noqa: F401
