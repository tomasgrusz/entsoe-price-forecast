"""Parquet layout for raw data, plus duckdb views over it.

Layout: ``<data_dir>/raw/<source>/<series>/<key>/<chunk>.parquet`` where ``key`` is a zone
(``CZ``) or a directed border (``CZ-DE_LU``) and ``chunk`` is ``YYYY-MM`` (monthly) or ``YYYY``
(yearly). Chunks are calendar months/years in the partition timezone (Europe/Prague).

Each file carries fetch metadata in its parquet schema metadata (see :class:`ChunkMeta`), which
drives incremental updates: a chunk is final only if it was fetched well after it ended.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

META_KEY = b"damf"
Status = Literal["ok", "empty", "unavailable"]


@dataclass(frozen=True)
class ChunkMeta:
    """Fetch metadata stored with each raw chunk."""

    fetched_at: str  # ISO UTC
    chunk_start: str  # ISO UTC, inclusive
    chunk_end: str  # ISO UTC, exclusive
    status: Status  # ok | empty (no data published) | unavailable (not offered for this key)
    rows: int
    note: str = ""

    @property
    def fetched_at_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.fetched_at)

    @property
    def chunk_end_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.chunk_end)


class RawStore:
    """Read/write raw parquet chunks under ``<data_dir>/raw``."""

    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir / "raw"

    def path(self, source: str, series: str, key: str, chunk: str) -> Path:
        return self.root / source / series / key / f"{chunk}.parquet"

    def write(
        self, source: str, series: str, key: str, chunk: str, df: pd.DataFrame, meta: ChunkMeta
    ) -> Path:
        """Atomically write a chunk with its metadata."""
        path = self.path(source, series, key, chunk)
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(df, preserve_index=True)
        md = dict(table.schema.metadata or {})
        md[META_KEY] = json.dumps(asdict(meta)).encode()
        table = table.replace_schema_metadata(md)
        tmp = path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(path)
        return path

    def read_meta(self, source: str, series: str, key: str, chunk: str) -> ChunkMeta | None:
        """Chunk metadata, or None if the chunk is missing or unreadable."""
        path = self.path(source, series, key, chunk)
        if not path.exists():
            return None
        try:
            md = pq.read_schema(path).metadata or {}
            return ChunkMeta(**json.loads(md[META_KEY]))
        except Exception:  # corrupt/foreign file: treat as missing so it gets refetched
            log.warning("unreadable chunk metadata, will refetch: %s", path)
            return None

    def read(
        self,
        source: str,
        series: str,
        key: str,
        start: pd.Timestamp | None = None,
        end: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Concatenate all chunks of a series/key, optionally sliced to ``[start, end)``.

        Time-indexed series come back with a sorted UTC index; event tables (no time index)
        are returned as stored.
        """
        d = self.root / source / series / key
        files = sorted(d.glob("*.parquet")) if d.exists() else []
        frames = [pd.read_parquet(f) for f in files]
        frames = [f for f in frames if len(f)]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames)
        if isinstance(df.index, pd.DatetimeIndex):
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if start is not None:
                df = df[df.index >= start]
            if end is not None:
                df = df[df.index < end]
        return df

    def keys(self, source: str, series: str) -> list[str]:
        d = self.root / source / series
        return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []

    def chunks(self, source: str, series: str, key: str) -> list[str]:
        d = self.root / source / series / key
        return sorted(p.stem for p in d.glob("*.parquet")) if d.exists() else []


def duckdb_views(data_dir: Path, source: str = "entsoe") -> dict[str, str]:
    """SQL ``CREATE VIEW`` statements, one per raw series, with a ``key`` column from the path.

    Usage: ``for sql in duckdb_views(dir).values(): con.execute(sql)``.
    """
    root = data_dir / "raw" / source
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for series_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        glob = (series_dir / "*" / "*.parquet").as_posix().replace("'", "''")
        name = f"raw_{source}_{series_dir.name}"
        out[name] = (
            f"CREATE OR REPLACE VIEW {name} AS "
            f"SELECT *, regexp_extract(filename, '.*/([^/]+)/[^/]+\\.parquet$', 1) AS key "
            f"FROM read_parquet('{glob}', filename=true, union_by_name=true)"
        )
    return out
