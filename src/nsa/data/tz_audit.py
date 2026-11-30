"""Audit of the real timezone and time precision of FNSPID news timestamps.

Most FNSPID timestamps are date-only (exactly 00:00:00), so they carry no intraday
information. Everything that needs a time of day (``hour_histogram``, ``reaction_test``)
therefore uses only rows whose time component is not midnight.
"""

from __future__ import annotations

from datetime import time, timedelta

import numpy as np
import pandas as pd

from nsa.data.calendar import assign_session, trading_sessions
from nsa.data.prices import daily_returns

DEFAULT_PATTERN = r"shares are trading (higher|lower)"
_NULL_LABEL = "<null>"


def _has_time(ts: pd.Series) -> pd.Series:
    return ts != ts.dt.normalize()


def time_precision_table(news: pd.DataFrame) -> pd.DataFrame:
    """Per (source_file, year): rows, rows with date-only timestamps and their fraction."""
    ts = news["ts_source"]
    frame = pd.DataFrame(
        {
            "source_file": news["source_file"].to_numpy(),
            "year": ts.dt.year.to_numpy(),
            "date_only": (~_has_time(ts)).to_numpy(),
        }
    )
    out = (
        frame.groupby(["source_file", "year"], as_index=False)
        .agg(n=("date_only", "size"), n_date_only=("date_only", "sum"))
        .astype({"n_date_only": "int64"})
    )
    out["frac_date_only"] = out["n_date_only"] / out["n"]
    return out


def hour_histogram(news: pd.DataFrame, by: str = "publisher") -> pd.DataFrame:
    """Counts per hour of day (index 0-23, one column per ``by`` value) of ``ts_source``.

    Only rows with a time component enter; date-only rows are excluded. Null group
    values are labelled ``<null>``.
    """
    timed = news[_has_time(news["ts_source"])]
    group = timed[by].astype("object").where(timed[by].notna(), _NULL_LABEL)
    counts = pd.crosstab(timed["ts_source"].dt.hour, group)
    return counts.reindex(range(24), fill_value=0).rename_axis("hour")


def _sign_hits(sign: pd.Series, ret: pd.Series) -> tuple[int, float]:
    ok = ret.notna() & (ret != 0)
    n = int(ok.sum())
    if n == 0:
        return 0, float("nan")
    return n, float(((ret[ok] > 0) == (sign[ok] > 0)).mean())


def reaction_test(
    news: pd.DataFrame,
    prices: pd.DataFrame,
    candidate_tzs: list[str],
    pattern: str = DEFAULT_PATTERN,
    cutoff: time = time(15, 30),
    market_tz: str = "America/New_York",
) -> pd.DataFrame:
    """Sign agreement between 'shares are trading higher/lower' headlines and returns.

    Only rows with a time component and a title matching ``pattern`` (case-insensitive;
    group 1 must be higher/lower) are used. For each candidate source timezone the
    headline is assigned to a session and its direction is compared with that session's
    ``ret_cc`` (``hit_rate_same``) and with the previous session's (``hit_rate_prev``):
    a headline describing an intraday move belongs to the session it was published in,
    so a wrong timezone shifts the match to the adjacent session. Pure measurement.

    One row per candidate: ``tz``, ``n`` / ``hit_rate_same``, ``n_prev`` / ``hit_rate_prev``
    (zero returns and missing returns are dropped from each n).
    """
    rets = daily_returns(prices)[["ticker_raw", "date", "ret_cc"]]
    lo, hi = rets["date"].min(), rets["date"].max()
    cand = news[_has_time(news["ts_source"])]
    found = cand["title"].str.extract(f"(?i){pattern}", expand=True)[0].str.lower()
    cand = cand.assign(sign=found.map({"higher": 1, "lower": -1}))
    cand = cand[cand["sign"].notna()]
    day = cand["ts_source"].dt.normalize()
    cand = cand[(day >= lo - timedelta(days=2)) & (day <= hi + timedelta(days=2))]
    rows = []
    if len(cand) and len(rets):
        sessions = trading_sessions(
            (lo - timedelta(days=14)).date(), (hi + timedelta(days=14)).date()
        )
    for tz in candidate_tzs:
        if len(cand) == 0 or len(rets) == 0:
            rows.append((tz, 0, np.nan, 0, np.nan))
            continue
        assigned = assign_session(cand["ts_source"], sessions, tz, cutoff, market_tz)
        pos = np.searchsorted(sessions.to_numpy(), assigned.to_numpy(dtype="datetime64[ns]"))
        prev = pd.Series(pd.NaT, index=cand.index, dtype="datetime64[ns]")
        has_prev = assigned.notna().to_numpy() & (pos > 0)
        prev[has_prev] = sessions[pos[has_prev] - 1]
        res = []
        for sess in (assigned, prev):
            key = pd.DataFrame(
                {"ticker_raw": cand["ticker_raw"], "date": sess, "sign": cand["sign"]}
            ).dropna(subset=["date"])
            m = key.merge(rets, on=["ticker_raw", "date"], how="left")
            res.append(_sign_hits(m["sign"], m["ret_cc"]))
        rows.append((tz, res[0][0], res[0][1], res[1][0], res[1][1]))
    return pd.DataFrame(rows, columns=["tz", "n", "hit_rate_same", "n_prev", "hit_rate_prev"])
