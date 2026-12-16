"""NYSE trading calendar and assignment of news timestamps to trading sessions.

This is the look-ahead protection for news: a headline may only feed the signal of
session ``t`` if it was published strictly before the effective cutoff on ``t``.
"""

from __future__ import annotations

from datetime import date, time
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

if TYPE_CHECKING:
    from nsa.config import NewsCfg

_CLOSE_MARGIN = pd.Timedelta(30 * 60, unit="s")
# Under the date-only convention a stamp on day D counts as published at the end of D.
_END_OF_DAY = pd.Timedelta(hours=23, minutes=59, seconds=59)


def _schedule(start: date, end: date) -> pd.DataFrame:
    return mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)


def trading_sessions(start: date, end: date) -> pd.DatetimeIndex:
    """NYSE sessions in ``[start, end]`` as naive timestamps normalized to midnight."""
    index = pd.DatetimeIndex(_schedule(start, end).index)
    return index.tz_localize(None).normalize().astype("datetime64[ns]")


@lru_cache(maxsize=16)
def _session_closes(start: date, end: date, market_tz: str) -> pd.Series:
    schedule = _schedule(start, end)
    closes = schedule["market_close"].dt.tz_convert(market_tz)
    closes.index = pd.DatetimeIndex(schedule.index).tz_localize(None).normalize()
    closes.name = "close"
    return closes


def session_closes(start: date, end: date, market_tz: str = "America/New_York") -> pd.Series:
    """Official close of each NYSE session (early closes included).

    Index: naive session dates. Values: tz-aware close timestamps in ``market_tz``.
    """
    return _session_closes(start, end, market_tz).copy()


def assign_session(
    ts: pd.Series,
    sessions: pd.DatetimeIndex,
    source_tz: str,
    cutoff: time,
    market_tz: str,
) -> pd.Series:
    """Assign each news timestamp to the first session it may legitimately feed.

    ``ts`` holds naive datetimes interpreted in ``source_tz``. They are converted to
    ``market_tz``. If the local day is a session and the local time is strictly before
    the effective cutoff ``min(cutoff, close - 30 min)``, that session is assigned;
    otherwise the first session strictly after the local day. ``NaT`` in gives ``NaT``
    out, and so do timestamps after the last session and timestamps whose local date is
    strictly before ``sessions[0]`` (callers who want the overnight news of the first
    session must pass sessions starting one session earlier).

    ``sessions`` must be a tz-naive, midnight-normalized, strictly increasing, unique
    DatetimeIndex; otherwise ``ValueError`` is raised.

    DST-ambiguous local times in ``source_tz`` resolve to the non-DST (standard) reading
    and non-existent ones shift forward, so no row is silently lost.

    Returns naive datetime64[ns] midnight dates, same index as ``ts``, named "session".
    """
    sessions = pd.DatetimeIndex(sessions)
    if sessions.tz is not None:
        raise ValueError("sessions must be tz-naive")
    if not (sessions == sessions.normalize()).all():
        raise ValueError("sessions must be normalized to midnight")
    if not (sessions.is_monotonic_increasing and sessions.is_unique):
        raise ValueError("sessions must be strictly increasing and unique")
    sessions = sessions.astype("datetime64[ns]")
    stamps = pd.to_datetime(ts).astype("datetime64[ns]")
    local = (
        stamps.dt.tz_localize(source_tz, ambiguous=False, nonexistent="shift_forward")
        .dt.tz_convert(market_tz)
        .dt.tz_localize(None)
    )
    day = local.dt.normalize().to_numpy(dtype="datetime64[ns]")
    tod = (local.to_numpy(dtype="datetime64[ns]") - day).astype("timedelta64[ns]")
    sess = sessions.to_numpy(dtype="datetime64[ns]")
    nat = np.isnat(day)

    # Effective cutoff per session (as time of day since local midnight).
    cutoff_td = pd.Timedelta(cutoff.hour * 3600 + cutoff.minute * 60 + cutoff.second, unit="s")
    eff = np.full(len(sess), np.timedelta64(cutoff_td.value, "ns"))
    if len(sess):
        closes = session_closes(sessions.min().date(), sessions.max().date(), market_tz)
        closes = closes.reindex(sessions)
        close_tod = closes.dt.tz_localize(None) - sessions.to_series(index=sessions)
        limit = (close_tod - _CLOSE_MARGIN).to_numpy(dtype="timedelta64[ns]")
        eff = np.where(np.isnat(limit), eff, np.minimum(eff, limit))

    left = np.searchsorted(sess, day, side="left")
    right = np.searchsorted(sess, day, side="right")
    safe_left = np.minimum(left, max(len(sess) - 1, 0))
    on_session = (left < len(sess)) & (sess[safe_left] == day) if len(sess) else nat & False
    same = on_session & (tod < eff[safe_left]) if len(sess) else on_session
    pos = np.where(same, left, right)
    valid = ~nat & (pos < len(sess))
    if len(sess):
        valid &= day >= sess[0]
    out = np.full(len(day), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    if len(sess):
        out[valid] = sess[pos[valid]]
    return pd.Series(out, index=ts.index, name="session")


def news_sessions(stamps: pd.Series, sessions: pd.DatetimeIndex, news: NewsCfg) -> pd.Series:
    """The session each news timestamp feeds, under the configured convention (``settings.news``).

    THE news-to-session rule of the project (coverage panel, repeated headlines, scoring scope,
    sentiment panel). With ``news.date_only_convention`` a headline stamped on calendar date D
    (any time of day) counts as published at the end of D in ``market_tz`` and feeds the first
    session strictly after D; otherwise :func:`assign_session` reads ``stamps`` in
    ``news.source_tz`` with ``news.cutoff``. Distinct keys are assigned once.

    Returns naive datetime64[ns] sessions (``NaT`` outside ``sessions``), same index as
    ``stamps``, named "session".
    """
    ts = pd.Series(pd.to_datetime(stamps), index=stamps.index).astype("datetime64[ns]")
    keys = ts.dt.normalize() if news.date_only_convention else ts
    uniq = pd.Series(keys.dropna().unique()).astype("datetime64[ns]")
    if news.date_only_convention:
        # End of day D in market time: never before the cutoff, so it rolls to the next session.
        mapped = assign_session(
            uniq + _END_OF_DAY, sessions, news.market_tz, news.cutoff, news.market_tz
        )
    else:
        mapped = assign_session(uniq, sessions, news.source_tz, news.cutoff, news.market_tz)
    session = keys.map(dict(zip(uniq, mapped, strict=True)))
    return pd.Series(
        session.astype("datetime64[ns]").to_numpy(), index=stamps.index, name="session"
    )
