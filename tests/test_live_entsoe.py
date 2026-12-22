"""Live API smoke tests. Skipped by default; run with ``uv run pytest -m live``."""

from __future__ import annotations

import datetime as dt

import pytest

from damf.config import AppConfig
from damf.fetchers.entsoe import SOURCE, EntsoeFetcher
from damf.storage import RawStore

pytestmark = pytest.mark.live


def test_live_cz_prices_one_month(cfg: AppConfig) -> None:
    s = EntsoeFetcher(cfg).run(
        dt.date(2024, 6, 1), dt.date(2024, 6, 30), series=["da_prices"], zones=["CZ"]
    )
    assert s.fetched == 1 and not s.failed
    df = RawStore(cfg.data_path).read(SOURCE, "da_prices", "CZ")
    assert len(df) == 30 * 24
    assert str(df.index.tz) == "UTC"
