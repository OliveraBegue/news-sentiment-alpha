"""Listing segments of price files, and foreign segments of reused tickers.

A price file is split into segments at gaps of more than
:data:`nsa.data.prices.SEGMENT_GAP_SESSIONS` missed sessions (``segment_id`` from
:func:`nsa.data.prices.daily_returns`). Some files concatenate an unrelated, earlier company that
used the same symbol (BHF holds a penny stock from 2007 to 2015; CARR an unrelated 2017-2018
listing). A segment is **foreign** when it overlaps no S&P 500 membership session of the file's
canonical ticker while a later segment of the same file does. Files of non-members, and segments
after the last member segment, are never foreign.

Foreignness must not depend on whether holdout rows were loaded: membership is judged over a
fixed window ending at ``dates.data_end`` (:func:`nsa.data.loaders.segment_table`), and when the
rows stop at the holdout cut, a segment still running at the cut counts as running on
(``open_after``), so a member listing that straddles the cut is recognised either way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT_COLUMNS = [
    "ticker",
    "ticker_raw",
    "segment_id",
    "start",
    "end",
    "n_rows",
    "overlaps_membership",
    "foreign",
]


def listing_segments(
    rets: pd.DataFrame, membership: pd.DataFrame, *, open_after: pd.Timestamp | None = None
) -> pd.DataFrame:
    """One row per (ticker_raw, segment_id) of ``rets``.

    ``rets`` needs ``ticker`` (canonical), ``ticker_raw``, ``segment_id`` and ``date``;
    ``membership`` has one ``(session, ticker)`` row per canonical member session
    (:func:`nsa.data.coverage.membership_panel`). ``overlaps_membership`` is True when a member
    session of the ticker falls within ``[start, end]``; for a segment whose ``end`` is on or
    after ``open_after`` (rows cut at the holdout while the listing goes on), within
    ``[start, +inf)``. ``start``/``end`` stay the loaded dates. Columns: :data:`SEGMENT_COLUMNS`.
    """
    seg = (
        rets.groupby(["ticker_raw", "segment_id"], sort=True)
        .agg(
            ticker=("ticker", "first"),
            start=("date", "min"),
            end=("date", "max"),
            n_rows=("date", "size"),
        )
        .reset_index()
    )
    sessions = {
        t: np.sort(g.to_numpy(dtype="datetime64[ns]"))
        for t, g in membership.groupby("ticker")["session"]
    }
    empty = np.array([], dtype="datetime64[ns]")

    cut = None if open_after is None else np.datetime64(pd.Timestamp(open_after), "ns")

    def overlaps(row) -> bool:
        s = sessions.get(row.ticker, empty)
        i = np.searchsorted(s, np.datetime64(row.start, "ns"), side="left")
        end = np.datetime64(row.end, "ns")
        if cut is not None and end >= cut:
            return bool(i < len(s))
        return bool(i < len(s) and s[i] <= end)

    seg["overlaps_membership"] = [overlaps(r) for r in seg.itertuples(index=False)]
    # Foreign: no overlap, but some later segment of the same file overlaps.
    later = (
        seg.iloc[::-1]
        .groupby("ticker_raw")["overlaps_membership"]
        .transform(lambda x: x.astype(int).cumsum().shift(1, fill_value=0) > 0)
        .iloc[::-1]
    )
    seg["foreign"] = ~seg["overlaps_membership"] & later.astype(bool)
    seg["n_rows"] = seg["n_rows"].astype("int64")
    return seg[SEGMENT_COLUMNS].reset_index(drop=True)


def foreign_rows(rets: pd.DataFrame, segments: pd.DataFrame) -> pd.Series:
    """Boolean mask over ``rets`` (same index): rows in a foreign segment."""
    bad = segments.loc[segments["foreign"], ["ticker_raw", "segment_id"]]
    keys = pd.MultiIndex.from_frame(rets[["ticker_raw", "segment_id"]])
    mask = keys.isin(pd.MultiIndex.from_frame(bad))
    return pd.Series(mask, index=rets.index)
