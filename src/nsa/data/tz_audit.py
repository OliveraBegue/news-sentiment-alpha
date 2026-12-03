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
from nsa.data.universe import DEFAULT_TICKER_MAP, TickerMap

DEFAULT_PATTERN = r"shares are trading (higher|lower)"
# Date-only reaction patterns: named groups ``up`` / ``down`` give the headline's sign.
SHARES_TRADING_PATTERN = r"shares are trading (?:(?P<up>higher)|(?P<down>lower))"
# Chosen from nasdaq_exteral_data.csv titles (see docs/data_notes.md): third-person verbs
# only, so nouns and forward-looking uses ("could surge", "a jump") mostly drop out, and
# "slides" is left out because of "Earnings Call Slides" titles.
MOVE_PATTERN = r"\b(?:(?P<up>soars|jumps|surges)|(?P<down>plunges|tumbles|sinks))\b"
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


def _norm_publisher(value: object) -> object:
    """Strip and collapse internal whitespace; blank strings become null."""
    if not isinstance(value, str):
        return value
    return " ".join(value.split()) or None


def hour_histogram(news: pd.DataFrame, by: str = "publisher") -> pd.DataFrame:
    """Counts per hour of day (index 0-23, one column per ``by`` value) of ``ts_source``.

    Only rows with a time component enter; date-only rows are excluded. Null group
    values are labelled ``<null>``.
    """
    timed = news[_has_time(news["ts_source"])]
    values = timed[by].astype("object")
    if by == "publisher":
        values = values.map(_norm_publisher)
    group = values.where(values.notna(), _NULL_LABEL)
    counts = pd.crosstab(timed["ts_source"].dt.hour, group)
    return counts.reindex(range(24), fill_value=0).rename_axis("hour")


def _sign_hits(sign: pd.Series, ret: pd.Series) -> tuple[int, float]:
    ok = ret.notna() & (ret != 0)
    n = int(ok.sum())
    if n == 0:
        return 0, float("nan")
    return n, float(((ret[ok] > 0) == (sign[ok] > 0)).mean())


def _prep_returns(returns: pd.DataFrame, tmap: TickerMap) -> pd.DataFrame:
    rets = returns[["ticker_raw", "date", "ret_cc"]].copy()
    rets["ret_cc"] = rets["ret_cc"].where(returns["ret_cc_valid"].astype(bool))
    rets["ticker_raw"] = tmap.canonical_series(rets["ticker_raw"])
    return rets.drop_duplicates(["ticker_raw", "date"])


_COLUMNS = [
    "tz",
    "n_candidates",
    "n_out_of_price_range",
    "n_tickers_absent",
    "n_assigned",
    "n_dedup",
    "n_unmatched",
    "n_zero_or_nan_ret",
    "n",
    "hit_rate_same",
    "n_prev",
    "hit_rate_prev",
]


def reaction_test(
    news: pd.DataFrame,
    returns: pd.DataFrame,
    candidate_tzs: list[str],
    pattern: str = DEFAULT_PATTERN,
    cutoff: time = time(15, 30),
    market_tz: str = "America/New_York",
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """Sign agreement between 'shares are trading higher/lower' headlines and returns.

    Only rows with a time component and a title matching ``pattern`` (case-insensitive;
    group 1 must be higher/lower) are used. For each candidate source timezone the
    headline is assigned to a session and its direction is compared with that session's
    ``ret_cc`` (``hit_rate_same``) and with the previous session's (``hit_rate_prev``):
    a headline describing an intraday move belongs to the session it was published in,
    so a wrong timezone shifts the match to the adjacent session. Pure measurement.

    ``returns`` is :func:`nsa.data.loaders.load_returns` output (or ``daily_returns`` output
    passed through ``apply_return_validity``): ``ticker_raw``, ``date``, ``ret_cc`` and
    ``ret_cc_valid``. An invalid return counts as missing (``n_zero_or_nan_ret``).

    Tickers on both sides are canonicalised with ``ticker_map`` (default: the repo map) before
    any comparison, so price file stems (lower-case) join with upper-case news tickers and
    renamed symbols resolve to one id. ``ticker_raw`` in the output logic means that id.

    Headlines are deduplicated on (ticker_raw, headline_hash, assigned session) before
    the hit rates (``title`` stands in when there is no ``headline_hash`` column).

    One row per candidate. Accounting, so a high hit rate cannot hide a selected subset:
    ``n_candidates`` timed pattern matches; ``n_out_of_price_range`` of them outside the
    price date span; ``n_tickers_absent`` distinct candidate tickers missing from prices;
    ``n_assigned`` in range with a session; ``n_dedup`` after deduplication;
    ``n_unmatched`` without a price row in the assigned session; ``n_zero_or_nan_ret``
    with a zero or NaN return; ``n`` / ``hit_rate_same`` the rest; ``n_prev`` /
    ``hit_rate_prev`` the same for the previous session.
    """
    tmap = ticker_map or TickerMap.from_yaml(DEFAULT_TICKER_MAP)
    rets = _prep_returns(returns, tmap)
    cand = news[_has_time(news["ts_source"])].copy()
    cand["ticker_raw"] = tmap.canonical_series(cand["ticker_raw"])
    found = cand["title"].str.extract(f"(?i){pattern}", expand=True)[0].str.lower()
    cand = cand.assign(sign=found.map({"higher": 1, "lower": -1}))
    cand = cand[cand["sign"].notna()]
    hash_col = "headline_hash" if "headline_hash" in cand.columns else "title"
    n_cand = len(cand)
    absent = int((~cand["ticker_raw"].drop_duplicates().isin(set(rets["ticker_raw"]))).sum())
    sessions = None
    if len(rets):
        lo, hi = rets["date"].min(), rets["date"].max()
        day = cand["ts_source"].dt.normalize()
        in_range = (day >= lo - timedelta(days=2)) & (day <= hi + timedelta(days=2))
        cand = cand[in_range]
        sessions = trading_sessions(
            (lo - timedelta(days=14)).date(), (hi + timedelta(days=14)).date()
        )
    else:
        cand = cand.iloc[0:0]
    n_out = n_cand - len(cand)
    rows = []
    for tz in candidate_tzs:
        base = (tz, n_cand, n_out, absent)
        if len(cand) == 0:
            rows.append((*base, 0, 0, 0, 0, 0, np.nan, 0, np.nan))
            continue
        assigned = assign_session(cand["ts_source"], sessions, tz, cutoff, market_tz)
        ok = assigned.notna()
        work = cand[ok].assign(session=assigned[ok], hash=cand.loc[ok, hash_col])
        n_assigned = len(work)
        work = work.drop_duplicates(["ticker_raw", "hash", "session"])
        pos = np.searchsorted(sessions.to_numpy(), work["session"].to_numpy(dtype="datetime64[ns]"))
        prev = pd.Series(pd.NaT, index=work.index, dtype="datetime64[ns]")
        has_prev = pos > 0
        prev[has_prev] = sessions[pos[has_prev] - 1]
        res = []
        for sess in (work["session"], prev):
            key = pd.DataFrame(
                {"ticker_raw": work["ticker_raw"], "date": sess, "sign": work["sign"]}
            ).dropna(subset=["date"])
            m = key.merge(rets, on=["ticker_raw", "date"], how="left", indicator=True)
            res.append((m, _sign_hits(m["sign"], m["ret_cc"])))
        m_same = res[0][0]
        unmatched = int((m_same["_merge"] == "left_only").sum())
        bad = (m_same["_merge"] == "both") & (m_same["ret_cc"].isna() | (m_same["ret_cc"] == 0))
        rows.append(
            (*base, n_assigned, len(work), unmatched, int(bad.sum()), *res[0][1], *res[1][1])
        )
    return pd.DataFrame(rows, columns=_COLUMNS)


def wilson_interval(hits: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for ``hits`` successes out of ``n`` (NaN, NaN when ``n`` is 0)."""
    if n == 0:
        return float("nan"), float("nan")
    p = hits / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def _title_sign(title: pd.Series, pattern: str) -> pd.Series:
    """+1 / -1 when the title matches only ``up`` / only ``down`` groups, 0 when both, NaN
    when ``pattern`` does not match."""
    flat = title.reset_index(drop=True)  # positional: the caller's index may repeat
    found = flat.str.extractall(f"(?i){pattern}")
    has = found[["up", "down"]].notna().groupby(level=0).any()
    sign = (has["up"].astype(int) - has["down"].astype(int)).reindex(flat.index)
    return pd.Series(sign.to_numpy(dtype="float64"), index=title.index)


def _period(year: pd.Series) -> pd.Series:
    return year.map(lambda y: "2009-2019" if y <= 2019 else str(y))


_OFFSETS = {"dm1": -1, "d": 0, "dp1": 1}


def date_only_reaction(
    news: pd.DataFrame,
    returns: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    pattern: str = MOVE_PATTERN,
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """Which session does a date-only headline dated D describe: D-1, D or D+1?

    Only date-only rows (``ts_source`` at midnight) whose title matches ``pattern``
    (case-insensitive) enter. ``pattern`` names groups ``up`` and ``down``; a title with
    both is ambiguous and dropped. The headline sign is compared with ``ret_cc`` of the
    session on D (D must be a trading session), the previous session (D-1) and the next
    one (D+1). A headline describing a move peaks at the session it was written about, so
    a stamp that is the publication day peaks at D and one that runs a day early at D+1.
    Pure measurement; ``returns`` as in :func:`reaction_test` (invalid returns are missing,
    tickers canonicalised with ``ticker_map``). Pass only pre-holdout rows.

    One row per (``source_file``, ``period``) plus ``period == "all"`` per source; periods
    are ``2009-2019`` (every year up to 2019) and each later year. Accounting:
    ``n_candidates`` date-only pattern matches, ``n_ambiguous`` with both signs,
    ``n_not_session`` dated on a non-session day, ``n_dedup`` after deduplication on
    (ticker, ``headline_hash``, D). Per offset ``k`` in ``dm1``/``d``/``dp1``: ``n_k`` rows
    with a non-zero valid return, ``hit_k`` sign agreement and ``lo_k``/``hi_k`` its Wilson
    95% interval.
    """
    tmap = ticker_map or TickerMap.from_yaml(DEFAULT_TICKER_MAP)
    rets = _prep_returns(returns, tmap)
    sess = pd.DatetimeIndex(sessions).normalize()
    cand = news[~_has_time(news["ts_source"])].copy()
    cand["sign"] = _title_sign(cand["title"], pattern).to_numpy()
    cand = cand[cand["sign"].notna()]
    cand["ticker_raw"] = tmap.canonical_series(cand["ticker_raw"])
    cand["day"] = cand["ts_source"].dt.normalize()
    cand["period"] = _period(cand["day"].dt.year).to_numpy()
    hash_col = "headline_hash" if "headline_hash" in cand.columns else "title"
    pos = sess.get_indexer(cand["day"])
    cand["pos"] = pos
    for name, off in _OFFSETS.items():
        p = pos + off
        ok = (pos >= 0) & (p >= 0) & (p < len(sess))
        col = pd.Series(pd.NaT, index=cand.index, dtype="datetime64[ns]")
        col[ok] = sess[p[ok]]
        cand[f"date_{name}"] = col.to_numpy()
    rows = []
    groups = [(k, g) for k, g in cand.groupby(["source_file", "period"])]
    groups += [((src, "all"), g) for src, g in cand.groupby("source_file")]
    for (src, period), g in groups:
        n_cand = len(g)
        n_amb = int((g["sign"] == 0).sum())
        g = g[g["sign"] != 0]
        n_not = int((g["pos"] < 0).sum())
        g = g[g["pos"] >= 0].drop_duplicates(["ticker_raw", hash_col, "day"])
        row = {
            "source_file": src,
            "period": period,
            "n_candidates": n_cand,
            "n_ambiguous": n_amb,
            "n_not_session": n_not,
            "n_dedup": len(g),
        }
        for name in _OFFSETS:
            key = pd.DataFrame(
                {"ticker_raw": g["ticker_raw"], "date": g[f"date_{name}"], "sign": g["sign"]}
            ).dropna(subset=["date"])
            m = key.merge(rets, on=["ticker_raw", "date"], how="left")
            n, hit = _sign_hits(m["sign"], m["ret_cc"])
            lo, hi = wilson_interval(hit * n, n) if n else (np.nan, np.nan)
            row |= {f"n_{name}": n, f"hit_{name}": hit, f"lo_{name}": lo, f"hi_{name}": hi}
        rows.append(row)
    cols = ["source_file", "period", "n_candidates", "n_ambiguous", "n_not_session", "n_dedup"]
    cols += [f"{s}_{k}" for k in _OFFSETS for s in ("n", "hit", "lo", "hi")]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["source_file", "period"], ignore_index=True)
