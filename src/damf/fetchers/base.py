"""Source-agnostic fetch machinery: chunking, incremental-update planning, throttling, retries
and normalisation of fetched frames before they are written to the raw store."""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import pandas as pd
import requests
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from damf.storage import ChunkMeta
from damf.timeutils import UTC, add_months, local_midnight_utc, to_utc

log = logging.getLogger(__name__)

ChunkSize = Literal["month", "year"]


# --------------------------------------------------------------------------- chunks


@dataclass(frozen=True)
class Chunk:
    """A calendar month or year in the partition timezone, as a UTC ``[start, end)`` window."""

    label: str  # "YYYY-MM" or "YYYY"
    start: pd.Timestamp
    end: pd.Timestamp


def make_chunks(start: dt.date, end: dt.date, size: ChunkSize, tz: str) -> list[Chunk]:
    """Calendar chunks covering local dates ``start`` .. ``end`` inclusive.

    Chunks are always whole months/years, so a cached chunk is self-contained; whether it is
    complete is decided by :func:`needs_fetch`, not by how it was requested.
    """
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    chunks: list[Chunk] = []
    if size == "month":
        cur = start.replace(day=1)
        while cur <= end:
            nxt = add_months(cur, 1)
            chunks.append(
                Chunk(
                    cur.strftime("%Y-%m"), local_midnight_utc(cur, tz), local_midnight_utc(nxt, tz)
                )
            )
            cur = nxt
    else:
        for year in range(start.year, end.year + 1):
            a, b = dt.date(year, 1, 1), dt.date(year + 1, 1, 1)
            chunks.append(Chunk(str(year), local_midnight_utc(a, tz), local_midnight_utc(b, tz)))
    return chunks


def needs_fetch(
    meta: ChunkMeta | None, chunk: Chunk, now: pd.Timestamp, settle: pd.Timedelta, force: bool
) -> bool:
    """Whether a chunk must be (re)fetched.

    A chunk is final once it was fetched at least ``settle`` after it ended (ENTSO-E revises
    recent data, so the last ``settle`` days are always refetched). Missing or unreadable chunks
    are fetched; ``force`` refetches everything. Chunks lying entirely in the future are the
    caller's job to skip (``now`` is accepted for that symmetry and for tests).
    """
    if force or meta is None:
        return True
    return meta.fetched_at_ts < chunk.end + settle


# --------------------------------------------------------------------------- throttle + retry


class Throttle:
    """Enforces a minimum interval between consecutive requests."""

    def __init__(self, min_interval_s: float) -> None:
        self.min_interval_s = min_interval_s
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until this caller's request slot; thread-safe (slots are handed out in turn)."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.min_interval_s
        if slot > now:
            time.sleep(slot - now)


def is_retryable(exc: BaseException) -> bool:
    """HTTP 429 and 5xx, timeouts and connection errors are retried; anything else is not."""
    if isinstance(exc, requests.HTTPError):
        status = exc.response.status_code if exc.response is not None else None
        return status is None or status == 429 or status >= 500
    return isinstance(exc, requests.Timeout | requests.ConnectionError | TimeoutError)


def _log_retry(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    wait = state.next_action.sleep if state.next_action else 0
    status = getattr(getattr(exc, "response", None), "status_code", None)
    log.warning(
        "request failed (%s%s), attempt %d, retrying in %.0fs",
        type(exc).__name__,
        f" HTTP {status}" if status else "",
        state.attempt_number,
        wait,
    )


def with_retries[T](
    fn: Callable[[], T], max_attempts: int, wait_min_s: float = 5, wait_max_s: float = 120
) -> T:
    """Call ``fn`` with exponential backoff on retryable errors."""
    retrying = retry(
        retry=retry_if_exception(is_retryable),
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=wait_min_s, min=wait_min_s, max=wait_max_s),
        before_sleep=_log_retry,
        reraise=True,
    )
    return retrying(fn)()


# --------------------------------------------------------------------------- normalisation


def normalize_timeseries(obj: pd.Series | pd.DataFrame, default_name: str) -> pd.DataFrame:
    """Turn a fetched Series/DataFrame into a flat, UTC-indexed, de-duplicated DataFrame.

    Native resolution is kept. MultiIndex columns are joined with ``|``.
    """
    df = obj.to_frame(name=obj.name or default_name) if isinstance(obj, pd.Series) else obj.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(f"expected a DatetimeIndex, got {type(df.index).__name__}")
    df.index = to_utc(df.index)
    df.index.name = "timestamp"
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["|".join(str(p) for p in col if str(p)) for col in df.columns]
    else:
        df.columns = [str(c) for c in df.columns]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def normalize_events(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise an event table (e.g. unavailability notices) for parquet.

    The index is moved into columns, datetime-like columns are converted to UTC and remaining
    object columns to strings (mixed types otherwise break parquet).
    """
    df = df.reset_index() if df.index.name is not None else df.reset_index(drop=True)
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            df[col] = to_utc(s) if s.dt.tz is not None else s
        elif s.dtype == object:
            non_null = s.dropna()
            if len(non_null) and all(isinstance(v, pd.Timestamp | dt.datetime) for v in non_null):
                df[col] = pd.to_datetime(s, utc=True)
            else:
                df[col] = s.astype("string")
    df.columns = [str(c) for c in df.columns]
    return df


def clip(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Keep rows of a time-indexed frame within ``[start, end)``."""
    return df[(df.index >= start) & (df.index < end)]


def meta_for(chunk: Chunk, status: str, rows: int, note: str = "") -> ChunkMeta:
    return ChunkMeta(
        fetched_at=pd.Timestamp.now(tz=UTC).isoformat(),
        chunk_start=chunk.start.isoformat(),
        chunk_end=chunk.end.isoformat(),
        status=status,  # type: ignore[arg-type]
        rows=rows,
        note=note,
    )
