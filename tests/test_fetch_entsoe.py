"""ENTSO-E fetcher against a fake client: caching, incremental updates, error mapping."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest
import requests

from damf.config import AppConfig
from damf.fetchers.base import Chunk, is_retryable, needs_fetch
from damf.fetchers.entsoe import SOURCE, AuthError, EntsoeFetcher, borders
from damf.storage import ChunkMeta, RawStore, duckdb_views
from tests.fakes import FakeEntsoeClient, http_error

JAN, MAR = dt.date(2024, 1, 1), dt.date(2024, 3, 31)


def _fetcher(cfg: AppConfig, client: FakeEntsoeClient) -> EntsoeFetcher:
    return EntsoeFetcher(cfg, client=client)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- planning


def test_borders_are_directed_and_skip_disabled_zones(cfg: AppConfig) -> None:
    b = borders(cfg)
    assert len(b) == 8
    assert ("CZ", "DE_LU") in b and ("DE_LU", "CZ") in b
    assert not any("HU" in pair for pair in b)


def test_targets_exclude_disabled_hu(cfg: AppConfig) -> None:
    keys = {key for _, key, _ in EntsoeFetcher(cfg).targets(["da_prices"])}
    assert keys == {"CZ", "DE_LU", "AT", "PL", "SK"}


def test_unknown_series_or_zone_is_an_error(cfg: AppConfig) -> None:
    f = EntsoeFetcher(cfg)
    with pytest.raises(ValueError, match="unknown series"):
        f.targets(["nope"])
    with pytest.raises(ValueError, match="unknown zones"):
        f.targets(["da_prices"], ["XX"])


def _meta(fetched: str, end: str) -> ChunkMeta:
    return ChunkMeta(fetched, "2024-01-01T00:00:00+00:00", end, "ok", 1)


def test_needs_fetch_rule() -> None:
    chunk = Chunk("2024-01", pd.Timestamp("2023-12-31 23:00Z"), pd.Timestamp("2024-01-31 23:00Z"))
    now, settle = pd.Timestamp("2024-06-01 00:00Z"), pd.Timedelta(days=7)
    assert needs_fetch(None, chunk, now, settle, force=False)
    final = _meta("2024-02-10T00:00:00+00:00", chunk.end.isoformat())
    assert not needs_fetch(final, chunk, now, settle, force=False)
    assert needs_fetch(final, chunk, now, settle, force=True)
    provisional = _meta("2024-02-03T00:00:00+00:00", chunk.end.isoformat())
    assert needs_fetch(provisional, chunk, now, settle, force=False)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (http_error(429), True),
        (http_error(503), True),
        (http_error(400), False),
        (http_error(401), False),
        (requests.Timeout(), True),
        (requests.ConnectionError(), True),
        (ValueError(), False),
    ],
)
def test_retryable_errors(exc: Exception, expected: bool) -> None:
    assert is_retryable(exc) is expected


# --------------------------------------------------------------------------- fetching


def test_fetch_writes_utc_clipped_chunks_and_rerun_hits_cache(cfg: AppConfig) -> None:
    client = FakeEntsoeClient()
    s1 = _fetcher(cfg, client).run(JAN, MAR, series=["da_prices"], zones=["CZ"])
    assert s1.fetched == 3 and s1.cached == 0 and not s1.failed

    store = RawStore(cfg.data_path)
    df = store.read(SOURCE, "da_prices", "CZ")
    assert str(df.index.tz) == "UTC"
    assert df.index.is_monotonic_increasing and df.index.is_unique
    # whole local months: 2024-01-01 00:00 Prague .. 2024-03-31 23:00 Prague, hourly
    assert df.index[0] == pd.Timestamp("2023-12-31 23:00Z")
    assert df.index[-1] == pd.Timestamp("2024-03-31 21:00Z")
    assert len(df) == (31 + 29 + 31) * 24 - 1  # spring-forward hour missing on 2024-03-31

    client2 = FakeEntsoeClient()
    s2 = _fetcher(cfg, client2).run(JAN, MAR, series=["da_prices"], zones=["CZ"])
    assert s2.fetched == 0 and s2.cached == 3
    assert sum(client2.calls.values()) == 0


def test_recent_chunk_is_always_refetched(cfg: AppConfig) -> None:
    today = pd.Timestamp.now(tz="Europe/Prague").date()
    first = (today.replace(day=1) - dt.timedelta(days=40)).replace(day=1)
    _fetcher(cfg, FakeEntsoeClient()).run(first, today, series=["load_forecast"], zones=["CZ"])
    client = FakeEntsoeClient()
    s = _fetcher(cfg, client).run(first, today, series=["load_forecast"], zones=["CZ"])
    # the current month (and the previous one if it ended < 7 days ago) is refetched;
    # older months come from the cache
    assert 1 <= s.fetched <= 2
    assert s.cached >= 1


def test_native_15min_resolution_kept(cfg: AppConfig) -> None:
    _fetcher(cfg, FakeEntsoeClient()).run(
        dt.date(2025, 9, 1), dt.date(2025, 10, 31), series=["da_prices"], zones=["CZ"]
    )
    df = RawStore(cfg.data_path).read(SOURCE, "da_prices", "CZ")
    steps = df.index.to_series().diff().dropna()
    go_live = pd.Timestamp("2025-09-30 22:00Z")
    assert (steps[steps.index < go_live] == pd.Timedelta("1h")).all()
    assert (steps[steps.index > go_live] == pd.Timedelta("15min")).all()


def test_multiindex_columns_are_flattened(cfg: AppConfig) -> None:
    _fetcher(cfg, FakeEntsoeClient()).run(JAN, JAN, series=["generation_actual"], zones=["CZ"])
    df = RawStore(cfg.data_path).read(SOURCE, "generation_actual", "CZ")
    assert list(df.columns) == [
        "Solar|Actual Aggregated",
        "Hydro Pumped Storage|Actual Consumption",
    ]


def test_no_data_and_unavailable_are_cached_not_errors(cfg: AppConfig) -> None:
    f = _fetcher(cfg, FakeEntsoeClient())
    s = f.run(JAN, JAN, series=["scheduled_exchanges", "ntc_dayahead"], zones=["CZ"])
    assert not s.failed
    assert s.empty == 8 and s.unavailable == 8  # 8 directed borders each
    store = RawStore(cfg.data_path)
    meta = store.read_meta(SOURCE, "ntc_dayahead", "CZ-DE_LU", "2024-01")
    assert meta is not None and meta.status == "unavailable"
    client = FakeEntsoeClient()
    s2 = _fetcher(cfg, client).run(JAN, JAN, series=["scheduled_exchanges", "ntc_dayahead"])
    assert s2.fetched == 0 and sum(client.calls.values()) == 0


def test_rate_limit_and_server_errors_are_retried(cfg: AppConfig) -> None:
    client = FakeEntsoeClient(fail={"query_day_ahead_prices": [http_error(429), http_error(503)]})
    s = _fetcher(cfg, client).run(JAN, JAN, series=["da_prices"], zones=["CZ"])
    assert s.fetched == 1 and not s.failed
    assert client.calls["query_day_ahead_prices"] == 3


def _serial(cfg: AppConfig) -> AppConfig:
    return cfg.model_copy(update={"entsoe": cfg.entsoe.model_copy(update={"workers": 1})})


def test_persistent_failure_is_reported_and_other_chunks_continue(cfg: AppConfig) -> None:
    cfg = _serial(cfg)  # injected failures are consumed in order, so keep the order fixed
    client = FakeEntsoeClient(fail={"query_day_ahead_prices": [http_error(503)] * 3})
    s = _fetcher(cfg, client).run(JAN, dt.date(2024, 2, 1), series=["da_prices"], zones=["CZ"])
    assert s.failed == ["da_prices/CZ/2024-01"]
    assert s.fetched == 1  # February still fetched
    assert RawStore(cfg.data_path).read_meta(SOURCE, "da_prices", "CZ", "2024-01") is None


def test_parallel_fetch_matches_serial(cfg: AppConfig) -> None:
    assert cfg.entsoe.workers > 1
    client = FakeEntsoeClient()
    s = _fetcher(cfg, client).run(JAN, dt.date(2024, 12, 31), series=["da_prices", "load_forecast"])
    assert s.fetched == 2 * 5 * 12 and not s.failed
    assert sum(client.calls.values()) == 120
    store = RawStore(cfg.data_path)
    assert len(store.read(SOURCE, "da_prices", "PL")) == 366 * 24


def test_throttle_spaces_requests_across_threads() -> None:
    import threading
    import time

    from damf.fetchers.base import Throttle

    t = Throttle(0.02)
    stamps: list[float] = []
    lock = threading.Lock()

    def hit() -> None:
        t.wait()
        with lock:
            stamps.append(time.monotonic())

    threads = [threading.Thread(target=hit) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    stamps.sort()
    assert stamps[-1] - stamps[0] >= 0.02 * 5 * 0.9


def test_bad_token_aborts(cfg: AppConfig) -> None:
    client = FakeEntsoeClient(fail={"query_day_ahead_prices": [http_error(401)]})
    with pytest.raises(AuthError, match="ENTSOE_API_KEY"):
        _fetcher(cfg, client).run(JAN, JAN, series=["da_prices"], zones=["CZ"])


def test_pagination_splits_window(cfg: AppConfig) -> None:
    client = FakeEntsoeClient(paginate_over_days=10)
    s = _fetcher(cfg, client).run(JAN, JAN, series=["unavailability_generation"], zones=["CZ"])
    assert s.fetched == 1 and not s.failed
    windows = [w for w in client.windows if w[0] == "query_unavailability_of_generation_units"]
    ok = [(a, b) for _, a, b in windows if b - a <= pd.Timedelta(days=10)]
    assert ok[0][0] == pd.Timestamp("2023-12-31 23:00Z")
    assert ok[-1][1] == pd.Timestamp("2024-01-31 23:00Z")
    df = RawStore(cfg.data_path).read(SOURCE, "unavailability_generation", "CZ")
    assert len(df) == len(ok)
    assert str(df["created_doc_time"].dt.tz) == "UTC"
    assert str(df["start"].dt.tz) == "UTC"


def test_mixed_column_shapes_split_at_utc_month(cfg: AppConfig) -> None:
    client = FakeEntsoeClient()
    client.mixed_generation = True
    s = _fetcher(cfg, client).run(
        dt.date(2024, 10, 1), dt.date(2024, 10, 31), series=["generation_actual"], zones=["SK"]
    )
    assert s.fetched == 1 and not s.failed
    windows = [(a, b) for m, a, b in client.windows if m == "query_generation"]
    assert windows[1:] == [
        (pd.Timestamp("2024-09-30 22:00Z"), pd.Timestamp("2024-10-01 00:00Z")),
        (pd.Timestamp("2024-10-01 00:00Z"), pd.Timestamp("2024-10-31 23:00Z")),
    ]
    df = RawStore(cfg.data_path).read(SOURCE, "generation_actual", "SK")
    assert df.index[0] == pd.Timestamp("2024-09-30 22:00Z")
    assert "Solar" in df.columns and "Solar|Actual Aggregated" in df.columns
    assert df.index.is_unique and len(df) == 31 * 24 + 1  # Oct has 25-hour DST day


def test_duckdb_views(cfg: AppConfig) -> None:
    import duckdb

    _fetcher(cfg, FakeEntsoeClient()).run(JAN, JAN, series=["da_prices"], zones=["CZ", "AT"])
    con = duckdb.connect()
    for sql in duckdb_views(cfg.data_path).values():
        con.execute(sql)
    rows = con.execute(
        "SELECT key, count(*) FROM raw_entsoe_da_prices GROUP BY key ORDER BY key"
    ).fetchall()
    assert rows == [("AT", 744), ("CZ", 744)]


def test_missing_key_gives_clear_error(cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    from damf.config import Secrets

    monkeypatch.setattr(
        "damf.fetchers.entsoe.get_secrets",
        lambda: Secrets(_env_file=None, ENTSOE_API_KEY=None),  # type: ignore[call-arg]
    )
    with pytest.raises(RuntimeError, match="ENTSOE_API_KEY is not set"):
        EntsoeFetcher(cfg).run(JAN, JAN, series=["da_prices"], zones=["CZ"])
