"""ENTSO-E Transparency Platform fetcher.

This is the only module that talks to ``entsoe-py``. It knows which series exist, how to
query each one, and how to map ENTSO-E's error conventions onto cache statuses:

- "No matching data found"           -> ``empty``       (cached; nothing published)
- invalid business parameter / PSR   -> ``unavailable`` (cached; not offered for this key)
- HTTP 400 for a series/key          -> ``unavailable`` (e.g. NTC on flow-based borders)
- too many documents (pagination)    -> the window is split in halves and retried
- HTTP 429 / 5xx / timeouts          -> retried with exponential backoff
- HTTP 401 / 403                     -> abort the run (bad or missing token)
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
import requests
from entsoe import EntsoePandasClient
from entsoe.exceptions import (
    InvalidBusinessParameterError,
    InvalidPSRTypeError,
    NoMatchingDataError,
    PaginationError,
)
from entsoe.mappings import NEIGHBOURS

from damf.config import AppConfig, get_secrets
from damf.fetchers.base import (
    Chunk,
    ChunkSize,
    Throttle,
    clip,
    make_chunks,
    meta_for,
    needs_fetch,
    normalize_events,
    normalize_timeseries,
    with_retries,
)
from damf.storage import RawStore
from damf.timeutils import utc_now

log = logging.getLogger(__name__)

# entsoe-py parses XML with BeautifulSoup's HTML parser, which warns on every response.
try:
    from bs4 import XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except ImportError:  # pragma: no cover
    pass

SOURCE = "entsoe"
MIN_SPLIT = pd.Timedelta(days=1)


class AuthError(RuntimeError):
    """The token is missing or the API rejected it (HTTP 401/403). Aborts the run."""


# --------------------------------------------------------------------------- series registry

Query = Callable[..., pd.Series | pd.DataFrame]


@dataclass(frozen=True)
class SeriesSpec:
    """How to fetch and store one ENTSO-E series."""

    name: str
    kind: Literal["zone", "border"]
    shape: Literal["timeseries", "events"]
    query: Query  # (client, *areas, start, end) -> Series | DataFrame
    chunk: ChunkSize | None = None  # None: use config default
    description: str = ""


def _q(method: str, **kwargs: Any) -> Query:
    def call(client: EntsoePandasClient, *areas: str, start: pd.Timestamp, end: pd.Timestamp):
        return getattr(client, method)(*areas, start=start, end=end, **kwargs)

    call.__name__ = method
    return call


SERIES: dict[str, SeriesSpec] = {
    s.name: s
    for s in [
        SeriesSpec(
            "da_prices",
            "zone",
            "timeseries",
            _q("query_day_ahead_prices"),
            description="SDAC day-ahead prices (EUR/MWh), native resolution",
        ),
        SeriesSpec(
            "load_forecast",
            "zone",
            "timeseries",
            _q("query_load_forecast"),
            description="day-ahead total load forecast (MW)",
        ),
        SeriesSpec(
            "load_actual",
            "zone",
            "timeseries",
            _q("query_load"),
            description="actual total load (MW)",
        ),
        SeriesSpec(
            "wind_solar_forecast",
            "zone",
            "timeseries",
            _q("query_wind_and_solar_forecast", psr_type=None),
            description="day-ahead wind and solar generation forecast (MW)",
        ),
        SeriesSpec(
            "generation_forecast",
            "zone",
            "timeseries",
            _q("query_generation_forecast"),
            description="day-ahead aggregated generation forecast (MW)",
        ),
        SeriesSpec(
            "generation_actual",
            "zone",
            "timeseries",
            _q("query_generation", psr_type=None),
            description="actual generation per production type (MW)",
        ),
        SeriesSpec(
            "installed_capacity",
            "zone",
            "timeseries",
            _q("query_installed_generation_capacity", psr_type=None),
            chunk="year",
            description="installed capacity per production type (MW), yearly",
        ),
        SeriesSpec(
            "ntc_dayahead",
            "border",
            "timeseries",
            _q("query_net_transfer_capacity_dayahead"),
            description="day-ahead NTC (MW); missing on flow-based (CORE) borders",
        ),
        SeriesSpec(
            "scheduled_exchanges",
            "border",
            "timeseries",
            _q("query_scheduled_exchanges", dayahead=False),
            description="total scheduled commercial exchanges (MW)",
        ),
        SeriesSpec(
            "unavailability_generation",
            "zone",
            "events",
            _q("query_unavailability_of_generation_units"),
            description="unavailability notices of generation units (event table)",
        ),
    ]
}


def border_key(a: str, b: str) -> str:
    return f"{a}-{b}"


def borders(cfg: AppConfig) -> list[tuple[str, str]]:
    """Directed borders between the target and each enabled neighbour it physically touches."""
    t = cfg.zones.target
    t_area = cfg.zones.zones[t].entsoe_area
    touching = set(NEIGHBOURS.get(t_area, []))
    out: list[tuple[str, str]] = []
    for name, z in cfg.zones.neighbours.items():
        if z.entsoe_area in touching:
            out += [(t, name), (name, t)]
    return out


# --------------------------------------------------------------------------- fetcher


@dataclass
class FetchSummary:
    fetched: int = 0
    cached: int = 0
    empty: int = 0
    unavailable: int = 0
    failed: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"fetched={self.fetched} cached={self.cached} empty={self.empty} "
            f"unavailable={self.unavailable} failed={len(self.failed)}"
        )


@dataclass
class _Result:
    df: pd.DataFrame
    status: Literal["ok", "empty", "unavailable"]
    note: str = ""


class EntsoeFetcher:
    """Fetches ENTSO-E series into the raw parquet store, incrementally."""

    def __init__(
        self,
        cfg: AppConfig,
        client: EntsoePandasClient | None = None,
        store: RawStore | None = None,
    ) -> None:
        self.cfg = cfg
        self._injected = client  # tests inject a fake shared by all workers
        self._local = threading.local()
        self.store = store or RawStore(cfg.data_path)
        self.throttle = Throttle(cfg.entsoe.min_request_interval_s)
        self.tz = cfg.issue_time.timezone

    @property
    def client(self) -> EntsoePandasClient:
        """One entsoe-py client (and HTTP session) per worker thread."""
        if self._injected is not None:
            return self._injected
        client = getattr(self._local, "client", None)
        if client is None:
            try:
                key = get_secrets().require_entsoe_key()
            except RuntimeError as e:
                raise AuthError(str(e)) from None
            # entsoe-py's own retry is disabled (retry_count=1); retries happen in with_retries.
            client = EntsoePandasClient(
                api_key=key, retry_count=1, timeout=self.cfg.entsoe.timeout_s
            )
            self._local.client = client
        return client

    # -- planning ---------------------------------------------------------------------------

    def targets(
        self, series: Iterable[str] | None = None, zones: Iterable[str] | None = None
    ) -> list[tuple[SeriesSpec, str, tuple[str, ...]]]:
        """(spec, storage key, entsoe area args) for every series/zone or series/border."""
        names = list(series) if series else self.cfg.entsoe.series
        unknown = set(names) - SERIES.keys()
        if unknown:
            raise ValueError(f"unknown series {sorted(unknown)}; known: {sorted(SERIES)}")
        enabled = self.cfg.zones.enabled
        zone_filter = set(zones) if zones else set(enabled)
        bad = zone_filter - set(self.cfg.zones.zones)
        if bad:
            raise ValueError(f"unknown zones {sorted(bad)}")
        area = {k: z.entsoe_area for k, z in self.cfg.zones.zones.items()}
        out: list[tuple[SeriesSpec, str, tuple[str, ...]]] = []
        for name in names:
            spec = SERIES[name]
            if spec.kind == "zone":
                for z in enabled:
                    if z in zone_filter:
                        out.append((spec, z, (area[z],)))
            else:
                for a, b in borders(self.cfg):
                    if a in zone_filter or b in zone_filter:
                        out.append((spec, border_key(a, b), (area[a], area[b])))
        return out

    # -- running ----------------------------------------------------------------------------

    def run(
        self,
        start: dt.date,
        end: dt.date,
        series: Iterable[str] | None = None,
        zones: Iterable[str] | None = None,
        force: bool = False,
    ) -> FetchSummary:
        """Fetch all missing or not-yet-final chunks for local dates ``start``..``end``.

        Chunks are fetched by ``cfg.entsoe.workers`` threads; the ENTSO-E API is slow per
        request (often ~20 s) but allows 400 requests/minute, so parallelism is what makes a
        full backfill feasible.
        """
        now = utc_now()
        horizon = now + pd.Timedelta(days=2)  # nothing is published further ahead
        settle = pd.Timedelta(days=self.cfg.fetch.refetch_recent_days)
        summary = FetchSummary()
        tasks: list[tuple[SeriesSpec, str, tuple[str, ...], Chunk]] = []
        for spec, key, areas in self.targets(series, zones):
            size = spec.chunk or self.cfg.fetch.chunk
            chunks = [c for c in make_chunks(start, end, size, self.tz) if c.start < horizon]
            todo = [
                c
                for c in chunks
                if needs_fetch(
                    self.store.read_meta(SOURCE, spec.name, key, c.label), c, now, settle, force
                )
            ]
            summary.cached += len(chunks) - len(todo)
            tasks += [(spec, key, areas, c) for c in todo]
        if not tasks:
            return summary
        workers = min(self.cfg.entsoe.workers, len(tasks))
        log.info(
            "%d chunk(s) to fetch, %d cached, %d worker(s)", len(tasks), summary.cached, workers
        )

        def work(task: tuple[SeriesSpec, str, tuple[str, ...], Chunk]) -> tuple[_Result, float]:
            spec, key, areas, chunk = task
            t0 = time.monotonic()
            res = self._fetch(spec, areas, chunk)
            meta = meta_for(chunk, res.status, len(res.df), res.note)
            self.store.write(SOURCE, spec.name, key, chunk.label, res.df, meta)
            return res, time.monotonic() - t0

        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="entsoe")
        try:
            futures = {pool.submit(work, t): t for t in tasks}
            started = time.monotonic()
            width = len(str(len(tasks)))
            for i, fut in enumerate(as_completed(futures), 1):
                spec, key, _, chunk = futures[fut]
                label = f"{spec.name}/{key}/{chunk.label}"
                counter = f"[{i:>{width}}/{len(tasks)}]"
                try:
                    res, took = fut.result()
                except AuthError:
                    raise
                except Exception as e:  # keep going; report at the end
                    log.error("%s %s FAILED: %s", counter, label, _describe(e))
                    summary.failed.append(label)
                    continue
                summary.fetched += 1
                summary.empty += res.status == "empty"
                summary.unavailable += res.status == "unavailable"
                detail = f"{len(res.df)} rows" if res.status == "ok" else res.status
                if res.note:
                    detail += f" ({res.note})"
                eta = (time.monotonic() - started) / i * (len(tasks) - i)
                log.info("%s %s: %s, %.0fs (ETA %s)", counter, label, detail, took, _fmt_eta(eta))
        finally:
            # on AuthError/KeyboardInterrupt: drop queued work, let running requests finish
            pool.shutdown(wait=True, cancel_futures=True)
        summary.failed.sort()
        return summary

    def _fetch(self, spec: SeriesSpec, areas: tuple[str, ...], chunk: Chunk) -> _Result:
        try:
            parts = self._request(spec, areas, chunk.start, chunk.end)
        except NoMatchingDataError:
            return _Result(pd.DataFrame(), "empty")
        except (InvalidBusinessParameterError, InvalidPSRTypeError) as e:
            return _Result(pd.DataFrame(), "unavailable", type(e).__name__)
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status in (401, 403):
                raise AuthError(
                    f"ENTSO-E rejected the API token (HTTP {status}). Check ENTSOE_API_KEY "
                    "and that Restful API access is enabled for your account."
                ) from None
            if status == 400:
                return _Result(pd.DataFrame(), "unavailable", "HTTP 400")
            raise
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            return _Result(pd.DataFrame(), "empty")
        if spec.shape == "events":
            frames = [p.to_frame() if isinstance(p, pd.Series) else p for p in parts]
            return _Result(normalize_events(pd.concat(frames)), "ok")
        # normalise each part before combining: parts may differ in column shape
        df = pd.concat([normalize_timeseries(p, spec.name) for p in parts])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = clip(df, chunk.start, chunk.end)
        return _Result(df, "ok" if len(df) else "empty")

    def _request(
        self, spec: SeriesSpec, areas: tuple[str, ...], start: pd.Timestamp, end: pd.Timestamp
    ) -> list[pd.Series | pd.DataFrame]:
        """One logical request, returned as one or more raw parts.

        The window is split and each piece requested separately when:

        - ENTSO-E reports too many documents (split in halves, down to one day);
        - entsoe-py fails to combine its own per-UTC-month sub-requests because they have
          different column shapes (flat vs MultiIndex, e.g. when a consumption column only
          exists in one of them). Our chunks are local months, so they straddle a UTC month
          boundary; splitting there lets each piece be parsed on its own.
        """

        def call() -> pd.Series | pd.DataFrame:
            self.throttle.wait()
            return spec.query(self.client, *areas, start=start, end=end)

        try:
            return [with_retries(call, self.cfg.entsoe.max_attempts)]
        except PaginationError:
            if end - start <= MIN_SPLIT:
                raise
            mid = (start + (end - start) / 2).floor("D")
            log.info("%s: too many documents, splitting %s..%s at %s", spec.name, start, end, mid)
            cuts = [mid]
        except NotImplementedError as e:
            cuts = _utc_month_starts_within(start, end)
            if "MultiIndex" not in str(e) or not cuts:
                raise
            log.info(
                "%s: mixed column shapes, splitting %s..%s at UTC month start(s)",
                spec.name,
                start,
                end,
            )
        bounds = [start, *cuts, end]
        parts: list[pd.Series | pd.DataFrame] = []
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            try:
                parts += self._request(spec, areas, a, b)
            except NoMatchingDataError:
                continue
        if not parts:
            raise NoMatchingDataError from None
        return parts


def _utc_month_starts_within(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """UTC month starts strictly inside ``(start, end)``."""
    first = (start.tz_convert("UTC") + pd.offsets.MonthBegin(1)).normalize()
    return [t for t in pd.date_range(first, end, freq="MS", tz="UTC") if start < t < end]


def _fmt_eta(seconds: float) -> str:
    m, sec = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{sec:02d}s"


def _describe(e: BaseException) -> str:
    """Exception summary without request URLs (which would contain the token)."""
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return f"HTTP {e.response.status_code}"
    return f"{type(e).__name__}: {str(e)[:200]}"
