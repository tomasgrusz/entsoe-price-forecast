"""Data-quality summary of the raw store: coverage, resolution changes, gaps, NaNs."""

from __future__ import annotations

import logging
from collections import Counter

import pandas as pd

from damf.fetchers.entsoe import SERIES, SOURCE
from damf.storage import RawStore

log = logging.getLogger(__name__)

GAP_FACTOR = 1.5  # a step longer than 1.5x the local resolution counts as a gap


def _fmt_td(td: pd.Timedelta) -> str:
    mins = int(td.total_seconds() // 60)
    if mins % 1440 == 0 and mins >= 1440:
        return f"{mins // 1440}d"
    return f"{mins // 60}h" if mins % 60 == 0 and mins >= 60 else f"{mins}min"


def resolution_segments(index: pd.DatetimeIndex, tz: str) -> list[tuple[str, pd.Timedelta]]:
    """Runs of constant resolution as ``[(first local date, resolution), ...]``.

    Resolution is the median step within each local day, so a market-wide switch (e.g. to
    15-minute products) shows up as a new segment starting on the switch date.
    """
    if len(index) < 2:
        return []
    s = pd.Series(index[1:] - index[:-1], index=index[1:])
    daily = s.groupby(index[1:].tz_convert(tz).date).median()
    segs: list[tuple[str, pd.Timedelta]] = []
    for day, res in daily.items():
        if not segs or segs[-1][1] != res:
            segs.append((str(day), res))
    return segs


def find_gaps(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Gaps in a sorted UTC index: ``start`` (last present), ``end`` (next present), ``missing``.

    The expected step is the larger of the median step over the 8 steps before and the 8
    after, so a switch between resolutions isn't flagged as a gap.
    """
    if len(index) < 3:
        return pd.DataFrame(columns=["start", "end", "missing"])
    steps = pd.Series((index[1:] - index[:-1]).total_seconds())
    before = steps.shift(1).rolling(8, min_periods=1).median()
    after = steps[::-1].shift(1).rolling(8, min_periods=1).median()[::-1]
    expected = pd.concat([before, after], axis=1).max(axis=1).fillna(steps)
    mask = steps > GAP_FACTOR * expected
    starts, ends = index[:-1][mask.to_numpy()], index[1:][mask.to_numpy()]
    missing = (steps[mask] / expected[mask]).round().astype(int) - 1
    return pd.DataFrame({"start": starts, "end": ends, "missing": missing.to_numpy()})


def _compress_months(labels: list[str]) -> str:
    """['2019-01','2019-02','2019-05'] -> '2019-01..2019-02, 2019-05'."""
    if not labels:
        return ""
    periods = sorted(pd.Period(lab) for lab in labels)
    runs: list[list[pd.Period]] = [[periods[0]]]
    for p in periods[1:]:
        if p == runs[-1][-1] + 1:
            runs[-1].append(p)
        else:
            runs.append([p])
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]}..{r[-1]}" for r in runs)


def quality_report(store: RawStore, tz: str = "Europe/Prague") -> pd.DataFrame:
    """One row per (series, key) found in the raw store."""
    rows = []
    for name, spec in SERIES.items():
        for key in store.keys(SOURCE, name):
            labels = store.chunks(SOURCE, name, key)
            metas = {lab: store.read_meta(SOURCE, name, key, lab) for lab in labels}
            status = Counter(m.status if m else "unreadable" for m in metas.values())
            not_ok = [lab for lab, m in metas.items() if m is None or m.status != "ok"]
            row: dict[str, object] = {
                "series": name,
                "key": key,
                "chunks": len(labels),
                "ok": status.get("ok", 0),
                "empty": status.get("empty", 0),
                "unavailable": status.get("unavailable", 0),
                "no_data_chunks": _compress_months(not_ok),
            }
            df = store.read(SOURCE, name, key)
            row["rows"] = len(df)
            if spec.shape == "timeseries" and len(df) and isinstance(df.index, pd.DatetimeIndex):
                gaps = find_gaps(df.index)
                segs = resolution_segments(df.index, tz)
                biggest = gaps.iloc[int(gaps["missing"].to_numpy().argmax())] if len(gaps) else None
                row |= {
                    "first": df.index[0].tz_convert(tz).strftime("%Y-%m-%d %H:%M"),
                    "last": df.index[-1].tz_convert(tz).strftime("%Y-%m-%d %H:%M"),
                    "resolution": " -> ".join(
                        f"{_fmt_td(r)} from {d}" if i else _fmt_td(r)
                        for i, (d, r) in enumerate(_merge_noise(segs))
                    ),
                    "gaps": len(gaps),
                    "missing_periods": int(gaps["missing"].sum()) if len(gaps) else 0,
                    "largest_gap": (
                        f"{biggest['start'].tz_convert(tz):%Y-%m-%d %H:%M} "
                        f"+{int(biggest['missing'])}"
                        if biggest is not None
                        else ""
                    ),
                    "nan_share": round(float(df.isna().to_numpy().mean()), 4),
                }
            rows.append(row)
    return pd.DataFrame(rows)


def _merge_noise(segs: list[tuple[str, pd.Timedelta]]) -> list[tuple[str, pd.Timedelta]]:
    """Drop single-day blips (e.g. a day with a gap) so only lasting changes are reported."""
    if len(segs) <= 2:
        return segs
    out: list[tuple[str, pd.Timedelta]] = []
    for i, (day, res) in enumerate(segs):
        nxt = segs[i + 1][0] if i + 1 < len(segs) else None
        lasting = nxt is None or (pd.Timestamp(nxt) - pd.Timestamp(day)) > pd.Timedelta(days=2)
        if lasting and (not out or out[-1][1] != res):
            out.append((day, res))
    return out
