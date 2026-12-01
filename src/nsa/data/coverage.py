"""Study universe: daily news panel, news coverage of S&P 500 members, and the go/no-go gate.

Everything here is keyed by the canonical ticker id (``nsa.data.universe.TickerMap``) and uses
news COUNTS only. No price or return is read, so the holdout audit cannot leak outcomes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from nsa.config import Settings
from nsa.data.calendar import assign_session, trading_sessions
from nsa.data.universe import DEFAULT_TICKER_MAP, TickerMap

SOURCE_PREFIX = "n_headlines_"
_KNOWN_SOURCES = {"All_external.csv": "all_external", "nasdaq_exteral_data.csv": "nasdaq"}
_NEWS_COLUMNS = ["ts_source", "ticker_raw", "headline_hash", "publisher", "source_file"]
_MIN_YEAR = 2009
_END_OF_DAY = pd.Timedelta(hours=23, minutes=59, seconds=59)


def source_slug(source_file: str) -> str:
    """Short column-safe name of a news source file (``All_external.csv`` -> ``all_external``)."""
    if source_file in _KNOWN_SOURCES:
        return _KNOWN_SOURCES[source_file]
    stem = Path(source_file).stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def _source_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(SOURCE_PREFIX)]


def panel_sessions(dev_start: date, data_end: date) -> pd.DatetimeIndex:
    """NYSE sessions from ONE session before ``dev_start`` through ``data_end``.

    ``assign_session`` drops news dated before ``sessions[0]``; starting one session early lets
    the first development session receive the news of the day before it.
    """
    sessions = trading_sessions(dev_start - timedelta(days=30), data_end)
    first = int(np.searchsorted(sessions, pd.Timestamp(dev_start), side="left"))
    if first == 0:
        raise ValueError(f"no NYSE session in the 30 days before {dev_start}")
    return sessions[first - 1 :]


def membership_panel(
    constituents: pd.DataFrame, sessions: pd.DatetimeIndex, ticker_map: TickerMap
) -> pd.DataFrame:
    """One row ``(session, ticker)`` per canonical member on each session.

    The snapshot in force on a session is the latest one dated on or before it. Source duplicates
    (two raw symbols with one canonical id) collapse to one row; renamed companies keep one id.
    """
    sess = pd.DatetimeIndex(sessions).astype("datetime64[ns]")
    snaps = np.sort(constituents["date"].astype("datetime64[ns]").unique())
    idx = np.searchsorted(snaps, sess.to_numpy(), side="right") - 1
    ok = idx >= 0
    keys = pd.DataFrame({"session": sess[ok], "date": snaps[idx[ok]]})
    canon = constituents.assign(
        date=constituents["date"].astype("datetime64[ns]"),
        ticker=ticker_map.canonical_series(constituents["ticker_raw"]),
    )[["date", "ticker"]].drop_duplicates()
    out = keys.merge(canon, on="date")[["session", "ticker"]]
    return out.sort_values(["session", "ticker"], kind="stable").reset_index(drop=True)


def _sql_str(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _news_source(con: duckdb.DuckDBPyConnection, news: pd.DataFrame | str | Path) -> str:
    if isinstance(news, pd.DataFrame):
        con.register("news_df", news[_NEWS_COLUMNS])
        return "news_df"
    return f"read_parquet({_sql_str(Path(news).as_posix())}, hive_partitioning=true)"


def build_news_daily(
    news: pd.DataFrame | str | Path,
    sessions: pd.DatetimeIndex,
    settings: Settings,
    *,
    constituents: pd.DataFrame | None = None,
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """Aggregate headlines to one row per ``(session, ticker)`` (canonical ticker).

    ``news`` is a DataFrame or a Parquet path/glob with columns ``ts_source, ticker_raw,
    headline_hash, publisher, source_file`` (other columns are never read). Aggregation runs in
    DuckDB; only distinct timestamps and tickers are mapped in pandas.

    Session assignment: with ``settings.news.date_only_convention`` every headline stamped on
    calendar date D counts as published at the end of D in ``market_tz`` and feeds the first
    session strictly after D. Otherwise ``assign_session`` is applied to ``ts_source`` read in
    ``settings.news.source_tz`` with ``settings.news.cutoff``.

    Rows with ``ts_source`` year < 2009 are dropped (junk dates). Output columns: ``session,
    ticker, n_headlines, n_unique_headlines`` (distinct headline_hash), ``publishers`` (number of
    distinct non-null publishers), one ``n_headlines_<source>`` per source file and, when
    ``constituents`` is given, ``is_member`` (canonical member on that session). All tickers are
    kept. The accounting is in ``.attrs["report"]``; ``rows_in == rows_assigned +
    rows_dropped_pre2009 + rows_unassigned``.
    """
    cfg = settings.news
    tmap = ticker_map or TickerMap.from_yaml(DEFAULT_TICKER_MAP)
    sessions = pd.DatetimeIndex(sessions)
    con = duckdb.connect()
    src = _news_source(con, news)
    # Session key: the calendar day under the date-only convention, else the full timestamp.
    if cfg.date_only_convention:
        key_sql = "CAST(date_trunc('day', ts_source) AS TIMESTAMP)"
    else:
        key_sql = "CAST(ts_source AS TIMESTAMP)"
    cols = ", ".join(_NEWS_COLUMNS)  # titles and urls are never read
    con.execute(
        f"CREATE TEMP VIEW kept AS SELECT {cols}, {key_sql} AS _key FROM {src} "
        f"WHERE ts_source IS NULL OR year(ts_source) >= {_MIN_YEAR}"
    )
    rows_in = con.sql(f"SELECT count(*) FROM {src}").fetchall()[0][0]
    rows_kept = con.sql("SELECT count(*) FROM kept").fetchall()[0][0]

    keys = con.sql("SELECT DISTINCT _key AS key FROM kept WHERE _key IS NOT NULL").df()
    stamps = keys["key"].astype("datetime64[ns]")
    if cfg.date_only_convention:
        # End of day D in market time: never before the cutoff, so it rolls to the next session.
        keys["session"] = assign_session(
            stamps + _END_OF_DAY, sessions, cfg.market_tz, cfg.cutoff, cfg.market_tz
        )
    else:
        keys["session"] = assign_session(stamps, sessions, cfg.source_tz, cfg.cutoff, cfg.market_tz)
    keys["key"] = keys["key"].astype("datetime64[ns]")
    con.register("keymap", keys.dropna(subset=["session"]))

    raw = con.sql("SELECT DISTINCT ticker_raw FROM kept WHERE ticker_raw IS NOT NULL").df()
    raw["ticker"] = tmap.canonical_series(raw["ticker_raw"])
    con.register("tickers", raw)

    sources = [r[0] for r in con.sql("SELECT DISTINCT source_file FROM kept ORDER BY 1").fetchall()]
    slugs = [source_slug(str(s)) for s in sources]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"source files map to clashing column names: {sources}")
    per_source = "".join(
        f", count(*) FILTER (WHERE n.source_file = {_sql_str(s)}) AS {SOURCE_PREFIX}{slug}"
        for s, slug in zip(sources, slugs, strict=True)
    )
    daily = con.sql(
        "SELECT k.session, t.ticker, count(*) AS n_headlines, "
        "count(DISTINCT n.headline_hash) AS n_unique_headlines, "
        f"count(DISTINCT n.publisher) AS publishers{per_source} "
        "FROM kept n "
        "JOIN keymap k ON CAST(k.key AS TIMESTAMP) = n._key "
        "LEFT JOIN tickers t ON n.ticker_raw = t.ticker_raw "
        "GROUP BY ALL ORDER BY k.session, t.ticker"
    ).df()
    con.close()
    daily["session"] = daily["session"].astype("datetime64[ns]")
    for col in ["n_headlines", "n_unique_headlines", "publishers", *_source_columns(daily)]:
        daily[col] = daily[col].astype("int64")

    rows_assigned = int(daily["n_headlines"].sum())
    not_member: int | None = None
    if constituents is not None:
        members = membership_panel(constituents, sessions, tmap)
        daily = daily.merge(members, on=["session", "ticker"], how="left", indicator=True)
        daily["is_member"] = daily.pop("_merge").eq("both")
        not_member = int(daily.loc[~daily["is_member"], "n_headlines"].sum())

    daily.attrs["report"] = {
        "rows_in": int(rows_in),
        "rows_dropped_pre2009": int(rows_in - rows_kept),
        "rows_unassigned": int(rows_kept - rows_assigned),
        "rows_assigned": rows_assigned,
        "rows_not_member_on_session": not_member,
        "n_tickers": int(daily["ticker"].nunique()),
        "n_sessions": int(daily["session"].nunique()),
        "date_only_convention": bool(cfg.date_only_convention),
        "sources": dict(zip(slugs, map(str, sources), strict=True)),
    }
    return daily


def _member_panel_with_news(
    news_daily: pd.DataFrame,
    constituents: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    ticker_map: TickerMap | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Every member ``(session, ticker)`` with its headline counts (0 when it had no news)."""
    tmap = ticker_map or TickerMap.from_yaml(DEFAULT_TICKER_MAP)
    members = membership_panel(constituents, sessions, tmap)
    src_cols = _source_columns(news_daily)
    counts = news_daily[["session", "ticker", "n_headlines", *src_cols]]
    panel = members.merge(counts, on=["session", "ticker"], how="left")
    cols = ["n_headlines", *src_cols]
    panel[cols] = panel[cols].fillna(0).astype("int64")  # no row = no headline that session
    return panel, src_cols


def coverage_table(
    news_daily: pd.DataFrame,
    constituents: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    dev_end: date,
    *,
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """Per-ticker news coverage over DEVELOPMENT sessions (strictly before ``dev_end``; pass the
    holdout start) on which the ticker was an S&P 500 member.

    Columns: ``ticker, days_member, days_with_news, frac_days_with_news, first_news, last_news``
    plus ``frac_days_with_news_<source>`` per source.
    """
    sess = pd.DatetimeIndex(sessions)
    sess = sess[sess < pd.Timestamp(dev_end)]
    panel, src_cols = _member_panel_with_news(news_daily, constituents, sess, ticker_map)
    has = panel["n_headlines"] > 0
    panel["news_session"] = panel["session"].where(has)
    panel["has_news"] = has.astype("int64")
    for col in src_cols:
        panel[f"has_{col}"] = (panel[col] > 0).astype("int64")
    g = panel.groupby("ticker", sort=True)
    out = pd.DataFrame(
        {
            "days_member": g.size(),
            "days_with_news": g["has_news"].sum(),
            "first_news": g["news_session"].min(),
            "last_news": g["news_session"].max(),
        }
    )
    out.insert(2, "frac_days_with_news", out["days_with_news"] / out["days_member"])
    for col in src_cols:
        slug = col.removeprefix(SOURCE_PREFIX)
        out[f"frac_days_with_news_{slug}"] = g[f"has_{col}"].sum() / out["days_member"]
    out["days_member"] = out["days_member"].astype("int64")
    return out.reset_index()


def holdout_coverage(
    news_daily: pd.DataFrame,
    constituents: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    holdout_start: date,
    *,
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """Monthly news counts over holdout sessions (on or after ``holdout_start``).

    Counts headlines and distinct tickers with news, restricted to tickers that were members on
    the session, in total and per source. Months with no news appear with zeros. It takes no
    price or return input and outputs counts only.
    """
    sess = pd.DatetimeIndex(sessions)
    sess = sess[sess >= pd.Timestamp(holdout_start)]
    panel, src_cols = _member_panel_with_news(news_daily, constituents, sess, ticker_map)
    panel["month"] = panel["session"].dt.strftime("%Y-%m")
    months = pd.Index(sorted(set(sess.strftime("%Y-%m"))), name="month")
    g = panel.groupby("month")
    data = {
        "n_headlines": g["n_headlines"].sum(),
        "n_tickers_with_news": panel[panel["n_headlines"] > 0].groupby("month")["ticker"].nunique(),
    }
    for col in src_cols:
        slug = col.removeprefix(SOURCE_PREFIX)
        data[col] = g[col].sum()
        with_news = panel[panel[col] > 0].groupby("month")["ticker"].nunique()
        data[f"n_tickers_with_news_{slug}"] = with_news
    out = pd.DataFrame({k: v.reindex(months) for k, v in data.items()}, index=months)
    return out.fillna(0).astype("int64").reset_index()


def coverage_by_year(
    news_daily: pd.DataFrame,
    constituents: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    *,
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """Per calendar year: member names, member-days, share of member-days with news (total and
    per source) and the median number of members with news per session. Counts only."""
    panel, src_cols = _member_panel_with_news(news_daily, constituents, sessions, ticker_map)
    panel["year"] = panel["session"].dt.year
    panel["has_news"] = (panel["n_headlines"] > 0).astype("int64")
    for col in src_cols:
        panel[f"has_{col}"] = (panel[col] > 0).astype("int64")
    g = panel.groupby("year")
    out = pd.DataFrame(
        {
            "n_member_names": g["ticker"].nunique(),
            "member_days": g.size(),
            "n_headlines_members": g["n_headlines"].sum(),
            "frac_member_days_with_news": g["has_news"].mean(),
        }
    )
    for col in src_cols:
        slug = col.removeprefix(SOURCE_PREFIX)
        out[f"frac_member_days_with_news_{slug}"] = g[f"has_{col}"].mean()
    per_session = panel.groupby(["year", "session"])["has_news"].sum()
    out["median_names_with_news_per_session"] = per_session.groupby("year").median()
    return out.reset_index()


def holdout_month_min_tickers(min_names: int) -> int:
    """Member tickers with news needed for a holdout month to count as covered."""
    return min_names // 2


@dataclass
class GateResult:
    passed: bool
    n_eligible: int
    holdout_months_covered: int
    reasons: list[str] = field(default_factory=list)


def evaluate_gate(
    cov: pd.DataFrame,
    hold: pd.DataFrame,
    min_names: int = 100,
    min_frac: float = 0.30,
    min_holdout_months: int = 18,
) -> GateResult:
    """Go/no-go for the cross-sectional design.

    Eligible names: ``frac_days_with_news >= min_frac`` over development member days. A holdout
    month is covered if at least ``min_names // 2`` member tickers had news in it. ``reasons``
    lists each failed criterion (empty when the gate passes).
    """
    n_eligible = int((cov["frac_days_with_news"] >= min_frac).sum())
    min_tickers = holdout_month_min_tickers(min_names)
    months = int((hold["n_tickers_with_news"] >= min_tickers).sum())
    reasons = []
    if n_eligible < min_names:
        reasons.append(
            f"only {n_eligible} names have news on >= {min_frac:.0%} of their development member "
            f"days; need {min_names}"
        )
    if months < min_holdout_months:
        reasons.append(
            f"only {months} holdout months have >= {min_tickers} member tickers with news; "
            f"need {min_holdout_months}"
        )
    return GateResult(not reasons, n_eligible, months, reasons)
