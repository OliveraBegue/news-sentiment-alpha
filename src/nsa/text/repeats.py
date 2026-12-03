"""Headlines repeated across many tickers in one session.

One headline (same ``headline_hash``) is often attached to many tickers on the same session:
market wraps, sector round-ups, or a story about another company. Such a headline says little
about each ticker it is attached to, so rows whose headline sits on more than ``max_tickers``
distinct canonical tickers in the same session are removed before scoring.

Tickers are counted by canonical id (``TickerMap``: FB and META are one company), and each
``(canonical ticker, headline_hash, session)`` counts once whatever the number of raw rows or
sources. Sessions follow the news date convention of ``settings.news`` (date-only: news stamped
D feeds the first session strictly after D). Headlines carry no returns: nothing here reads
prices or returns, so holdout headlines may be counted and filtered.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from nsa.config import Settings
from nsa.data import loaders
from nsa.data.calendar import assign_session
from nsa.data.coverage import panel_sessions
from nsa.data.universe import TickerMap

NEWS_COLUMNS = ["ts_source", "ticker_raw", "headline_hash", "source_file"]
_KEYS = ["headline_hash", "session"]
_END_OF_DAY = pd.Timedelta(hours=23, minutes=59, seconds=59)
# Upper bounds of the n_tickers buckets reported in the distribution table.
BUCKETS: list[tuple[str, int, float]] = [
    ("1", 1, 1),
    ("2", 2, 2),
    ("3", 3, 3),
    ("4-5", 4, 5),
    ("6-10", 6, 10),
    (">10", 11, float("inf")),
]


def key_news(
    news: pd.DataFrame,
    settings: Settings,
    sessions: pd.DatetimeIndex,
    ticker_map: TickerMap,
) -> pd.DataFrame:
    """Add ``session`` (first session the headline may feed) and ``ticker`` (canonical id).

    Same session rule as ``nsa.data.coverage.build_news_daily``. Rows outside ``sessions``
    get ``NaT``. Distinct stamps and raw tickers are mapped once.
    """
    cfg = settings.news
    stamps = pd.to_datetime(news["ts_source"]).astype("datetime64[ns]")
    if cfg.date_only_convention:
        # End of day D in market time: never before the cutoff, so it rolls to the next session.
        days = stamps.dt.normalize()
        uniq = pd.Series(days.dropna().unique()).astype("datetime64[ns]")
        mapped = assign_session(
            uniq + _END_OF_DAY, sessions, cfg.market_tz, cfg.cutoff, cfg.market_tz
        )
        session = days.map(dict(zip(uniq, mapped, strict=True)))
    else:
        uniq = pd.Series(stamps.dropna().unique()).astype("datetime64[ns]")
        mapped = assign_session(uniq, sessions, cfg.source_tz, cfg.cutoff, cfg.market_tz)
        session = stamps.map(dict(zip(uniq, mapped, strict=True)))
    return news.assign(
        session=session.astype("datetime64[ns]"),
        ticker=ticker_map.canonical_series(news["ticker_raw"]),
    )


def count_tickers(keyed: pd.DataFrame) -> pd.DataFrame:
    """``headline_hash, session, n_tickers``: distinct canonical tickers per headline-session.

    Rows without a session or ticker are not counted.
    """
    ok = keyed.dropna(subset=["session", "ticker", "headline_hash"])
    distinct = ok[[*_KEYS, "ticker"]].drop_duplicates()
    out = distinct.groupby(_KEYS, sort=True).size().rename("n_tickers").reset_index()
    out["n_tickers"] = out["n_tickers"].astype("int64")
    return out


def _with_counts(keyed: pd.DataFrame) -> pd.Series:
    """``n_tickers`` aligned with ``keyed`` (0 where the row has no session or ticker)."""
    counts = count_tickers(keyed)
    merged = keyed[_KEYS].merge(counts, on=_KEYS, how="left")
    return pd.Series(merged["n_tickers"].fillna(0).astype("int64").to_numpy(), index=keyed.index)


def load_keyed_news(
    settings: Settings,
    *,
    news: pd.DataFrame | None = None,
    sessions: pd.DatetimeIndex | None = None,
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """Headline rows (``NEWS_COLUMNS``, via ``nsa.data.loaders``) keyed by :func:`key_news`.

    Default sessions run from one session before ``dates.dev_start`` to ``dates.data_end``.
    """
    if news is None:
        news = loaders.load_news(NEWS_COLUMNS, settings)
    if sessions is None:
        sessions = panel_sessions(settings.dates.dev_start, settings.dates.data_end)
    tmap = ticker_map or loaders.ticker_map(settings)
    return key_news(news, settings, sessions, tmap)


def headline_ticker_counts(
    settings: Settings,
    *,
    news: pd.DataFrame | None = None,
    sessions: pd.DatetimeIndex | None = None,
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """``headline_hash, session, n_tickers`` over all headlines (see :func:`load_keyed_news`)."""
    keyed = load_keyed_news(settings, news=news, sessions=sessions, ticker_map=ticker_map)
    return count_tickers(keyed)


def filter_repeated(news: pd.DataFrame, max_tickers: int) -> tuple[pd.DataFrame, dict]:
    """Drop rows whose headline sits on more than ``max_tickers`` tickers in its session.

    ``news`` needs ``headline_hash, session, ticker`` (canonical) and ``source_file``
    (:func:`key_news` output). Rows without a session or ticker are kept (they are not counted
    and feed no session). Returns the kept rows and a report: ``max_tickers``, ``rows_in``,
    ``rows_removed`` and ``by_source_year`` (records ``source_file, year`` (session year),
    ``rows_in, rows_removed, share_removed``).
    """
    if max_tickers < 1:
        raise ValueError(f"max_tickers must be >= 1, got {max_tickers}")
    drop = _with_counts(news) > max_tickers
    per = pd.DataFrame(
        {
            "source_file": news["source_file"],
            "year": news["session"].dt.year.astype("Int64"),
            "removed": drop,
        }
    )
    table = (
        per.groupby(["source_file", "year"], dropna=False)["removed"]
        .agg(rows_in="size", rows_removed="sum")
        .reset_index()
    )
    table["rows_removed"] = table["rows_removed"].astype("int64")
    table["share_removed"] = table["rows_removed"] / table["rows_in"]
    table["year"] = table["year"].astype(object).where(table["year"].notna(), None)
    report = {
        "max_tickers": int(max_tickers),
        "rows_in": int(len(news)),
        "rows_removed": int(drop.sum()),
        "by_source_year": table.to_dict(orient="records"),
    }
    return news.loc[~drop], report


def bucket_of(n: pd.Series) -> pd.Series:
    """Bucket label (``BUCKETS``) of each ``n_tickers`` value (>= 1)."""
    labels = pd.Series(pd.NA, index=n.index, dtype="string")
    for label, lo, hi in BUCKETS:
        labels[(n >= lo) & (n <= hi)] = label
    return labels


def distribution_table(keyed: pd.DataFrame, *, until: date) -> pd.DataFrame:
    """Distribution of ``n_tickers`` per ``source_file`` over sessions before ``until``.

    ``n_tickers`` is counted over all sources. Per source and bucket: ``rows`` (headline rows),
    ``headlines`` (distinct headline-sessions), and their shares within the source. Every
    bucket is listed, with zeros where empty.
    """
    n = _with_counts(keyed)
    dev = keyed.assign(n_tickers=n)
    dev = dev[dev["session"].notna() & (dev["session"] < pd.Timestamp(until)) & (n > 0)]
    dev = dev.assign(bucket=bucket_of(dev["n_tickers"]))
    labels = [b[0] for b in BUCKETS]
    parts = []
    for source, grp in dev.groupby("source_file", sort=True):
        rows = grp["bucket"].value_counts().reindex(labels, fill_value=0)
        heads = grp.drop_duplicates(_KEYS)["bucket"].value_counts().reindex(labels, fill_value=0)
        parts.append(
            pd.DataFrame(
                {
                    "source_file": source,
                    "bucket": labels,
                    "rows": rows.to_numpy(dtype="int64"),
                    "share_rows": (rows / rows.sum()).to_numpy(),
                    "headlines": heads.to_numpy(dtype="int64"),
                    "share_headlines": (heads / heads.sum()).to_numpy(),
                }
            )
        )
    cols = ["source_file", "bucket", "rows", "share_rows", "headlines", "share_headlines"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
