"""Unavailable generation capacity by fuel, as known at each delivery day's issue time.

ENTSO-E returns only the *latest* revision of each outage notice, with that revision's
``created_doc_time``. Two rules:

- **strict** (default, headline results): a notice is used for delivery day D only if its
  latest revision was published by ``issue_time(D)``. Never uses future information, but most
  notices are revised after the outage starts (on real data ~76-80% of planned-outage MW is
  dropped), so historical outage features are much weaker than live ones.
- **lenient** (oracle experiment, table variant ``lenient_outages``): every non-cancelled
  notice counts, whenever it was last revised. Close to what was known for planned
  maintenance, but end-date changes and cancellations made after the issue time leak through.

Cancelled notices are dropped under both rules.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

FUEL_GROUPS: dict[str, str] = {
    "Nuclear": "nuclear",
    "Fossil Brown coal/Lignite": "lignite",
    "Fossil Hard coal": "hard_coal",
    "Fossil Coal-derived gas": "hard_coal",
    "Fossil Gas": "gas",
    "Hydro Pumped Storage": "hydro",
    "Hydro Water Reservoir": "hydro",
    "Hydro Run-of-river and pondage": "hydro",
}
FUELS = ["nuclear", "lignite", "hard_coal", "gas", "hydro", "other"]


def clean_notices(events: pd.DataFrame, business_types: Sequence[str]) -> pd.DataFrame:
    """De-duplicated, typed notices with ``unavailable_mw`` and ``fuel``; cancellations dropped."""
    cols = ["created_doc_time", "start", "end", "unavailable_mw", "fuel"]
    if events.empty:
        return pd.DataFrame(columns=cols)
    ev = events.drop_duplicates()
    ev = ev[ev["businesstype"].isin(business_types)]
    ev = ev[ev["docstatus"].fillna("") != "Cancelled"]
    avail = pd.to_numeric(ev["avail_qty"], errors="coerce")
    nominal = pd.to_numeric(ev["nominal_power"], errors="coerce")
    out = pd.DataFrame(
        {
            "created_doc_time": ev["created_doc_time"],
            "start": ev["start"],
            "end": ev["end"],
            "unavailable_mw": (nominal - avail).clip(lower=0),
            "fuel": ev["plant_type"].map(FUEL_GROUPS).fillna("other"),
        }
    )
    return out.dropna(subset=["unavailable_mw", "start", "end"]).reset_index(drop=True)


def unavailable_capacity(
    notices: pd.DataFrame,
    period_start: pd.DatetimeIndex,
    period_len: pd.Timedelta,
    day: pd.Series,
    issue_time: pd.Series,
    known_at_issue: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Average unavailable MW per fuel group in each delivery period.

    ``known_at_issue=False`` is the *lenient* (oracle) rule: notices count whenever their
    latest revision was published, so cells can use information from after the issue time.

    ``day`` and ``issue_time`` are aligned with ``period_start`` (one entry per row). Each
    notice contributes its unavailable MW weighted by the fraction of the period it covers.
    Returns (values [rows x FUELS], provenance = latest ``created_doc_time`` used per row).
    """
    values = np.zeros((len(period_start), len(FUELS)))
    prov = np.full(len(period_start), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    if len(notices):
        n_start = notices["start"].to_numpy(dtype="datetime64[ns]")
        n_end = notices["end"].to_numpy(dtype="datetime64[ns]")
        n_created = notices["created_doc_time"].to_numpy(dtype="datetime64[ns]")
        n_mw = notices["unavailable_mw"].to_numpy(dtype=float)
        fuel_idx = pd.Categorical(notices["fuel"], categories=FUELS).codes
        p_start_all = period_start.tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]")
        plen = np.timedelta64(int(period_len.value), "ns")
        issue_all = issue_time.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
        for _day, rows in pd.Series(np.arange(len(day)), index=day.to_numpy()).groupby(level=0):
            r = rows.to_numpy()
            p0 = p_start_all[r]
            lo, hi = p0.min(), p0.max() + plen
            overlaps = (n_start < hi) & (n_end > lo)
            if known_at_issue:
                overlaps &= n_created <= issue_all[r[0]]
            sel = np.flatnonzero(overlaps)
            if not len(sel):
                continue
            ov = np.minimum(n_end[sel, None], p0[None, :] + plen) - np.maximum(
                n_start[sel, None], p0[None, :]
            )
            frac = np.clip(ov / plen, 0.0, 1.0)  # notices x periods
            contrib = frac * n_mw[sel, None]
            for f in range(len(FUELS)):
                m = fuel_idx[sel] == f
                if m.any():
                    values[r, f] = contrib[m].sum(axis=0)
            prov[r] = n_created[sel].max()
    out = pd.DataFrame(values, columns=FUELS, index=period_start)
    provenance = pd.Series(pd.DatetimeIndex(prov).tz_localize("UTC"), index=period_start)
    return out, provenance
