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

import numpy as np
import pandas as pd

from nsa.config import Settings
from nsa.data import loaders
from nsa.data.calendar import assign_session
from nsa.data.coverage import panel_sessions
from nsa.data.universe import TickerMap
from nsa.text.names import title_names_company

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


def count_tickers(keyed: pd.DataFrame, *, per_source: bool = False) -> pd.DataFrame:
    """``headline_hash, session, n_tickers``: distinct canonical tickers per headline-session.

    Counted jointly over all sources by default (a headline attached to A in one file and to B
    in the other sits on 2 tickers). ``per_source=True`` counts within each ``source_file``
    (output gains a ``source_file`` column). Rows without a session or ticker are not counted.
    """
    keys = _keys(per_source)
    ok = keyed.dropna(subset=["session", "ticker", "headline_hash"])
    distinct = ok[[*keys, "ticker"]].drop_duplicates()
    out = distinct.groupby(keys, sort=True).size().rename("n_tickers").reset_index()
    out["n_tickers"] = out["n_tickers"].astype("int64")
    return out


def _keys(per_source: bool) -> list[str]:
    return [*_KEYS, "source_file"] if per_source else list(_KEYS)


def _with_counts(
    keyed: pd.DataFrame, counts: pd.DataFrame | None = None, *, per_source: bool = False
) -> pd.Series:
    """``n_tickers`` aligned with ``keyed`` (0 where the row has no session or ticker).

    ``counts`` (from :func:`count_tickers`) defaults to the counts of ``keyed`` itself.
    """
    if counts is None:
        counts = count_tickers(keyed, per_source=per_source)
    keys = _keys(per_source)
    merged = keyed[keys].merge(counts[[*keys, "n_tickers"]], on=keys, how="left")
    n = merged["n_tickers"].fillna(0).astype("int64").to_numpy()
    n[keyed["ticker"].isna().to_numpy()] = 0  # a row without a ticker is never filtered
    return pd.Series(n, index=keyed.index)


def load_keyed_news(
    settings: Settings,
    *,
    news: pd.DataFrame | None = None,
    sessions: pd.DatetimeIndex | None = None,
    ticker_map: TickerMap | None = None,
    columns: tuple[str, ...] | list[str] = tuple(NEWS_COLUMNS),
) -> pd.DataFrame:
    """Headline rows (``columns``, via ``nsa.data.loaders``) keyed by :func:`key_news`.

    Default sessions run from one session before ``dates.dev_start`` to ``dates.data_end``.
    """
    if news is None:
        news = loaders.load_news(list(columns), settings)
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


def filter_repeated(
    news: pd.DataFrame,
    max_tickers: int | None,
    *,
    rescue_max: int | None = None,
    name_table: dict[str, set[tuple[str, ...]]] | None = None,
    counts: pd.DataFrame | None = None,
    per_source: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Drop rows whose headline sits on more than ``max_tickers`` tickers in its session.

    ``news`` needs ``headline_hash, session, ticker`` (canonical) and ``source_file``
    (:func:`key_news` output); with a rescue also ``title`` and ``ticker_raw``.

    Rule: keep a row if ``n_tickers <= max_tickers``; with ``rescue_max``, also keep it if
    ``n_tickers <= rescue_max`` and its title names the attached company
    (:func:`nsa.text.names.title_names_company` with ``name_table``). ``max_tickers=None`` is no
    filter. Rows without a session or ticker are kept (they are not counted and feed no session).

    **n_tickers needs the full keyed news.** It is a property of a headline over ALL rows of
    both sources on all dates. Passing a subset (one source, one year, a sample) without
    ``counts`` undercounts it: then pass ``counts`` = :func:`count_tickers` (or
    :func:`headline_ticker_counts`) of the full keyed news, with the same ``per_source``.

    Returns the kept rows and a report: ``max_tickers, rescue_max, counting`` (``joint`` or
    ``per_source``), ``rows_in, rows_removed, rows_rescued`` and ``by_source_year`` (records
    ``source_file, year`` (session year), ``rows_in, rows_removed, rows_rescued,
    share_removed``).
    """
    if max_tickers is not None and max_tickers < 1:
        raise ValueError(f"max_tickers must be >= 1 or None, got {max_tickers}")
    if rescue_max is not None:
        if max_tickers is None or rescue_max <= max_tickers:
            raise ValueError(f"rescue_max ({rescue_max}) must exceed max_tickers ({max_tickers})")
        if name_table is None:
            raise ValueError("a rescue needs name_table (ticker -> company names)")
    n = _with_counts(news, counts, per_source=per_source)
    if max_tickers is None:
        drop = pd.Series(False, index=news.index)
    else:
        drop = n > max_tickers
    rescued = pd.Series(False, index=news.index)
    if rescue_max is not None:
        cand = drop & (n <= rescue_max)
        if cand.any():
            named = title_names_company(news.loc[cand], name_table)
            rescued.loc[named.index[named.to_numpy()]] = True
        drop = drop & ~rescued
    per = pd.DataFrame(
        {
            "source_file": news["source_file"],
            "year": news["session"].dt.year.astype("Int64"),
            "removed": drop,
            "rescued": rescued,
        }
    )
    table = (
        per.groupby(["source_file", "year"], dropna=False)
        .agg(
            rows_in=("removed", "size"),
            rows_removed=("removed", "sum"),
            rows_rescued=("rescued", "sum"),
        )
        .reset_index()
    )
    for col in ("rows_removed", "rows_rescued"):
        table[col] = table[col].astype("int64")
    table["share_removed"] = table["rows_removed"] / table["rows_in"]
    table["year"] = table["year"].astype(object).where(table["year"].notna(), None)
    report = {
        "max_tickers": None if max_tickers is None else int(max_tickers),
        "rescue_max": None if rescue_max is None else int(rescue_max),
        "counting": "per_source" if per_source else "joint",
        "rows_in": int(len(news)),
        "rows_removed": int(drop.sum()),
        "rows_rescued": int(rescued.sum()),
        "by_source_year": table.to_dict(orient="records"),
    }
    return news.loc[~drop], report


def trailing_news_days(
    kept: pd.DataFrame,
    members: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    *,
    window: int = 252,
) -> pd.Series:
    """News days of each member ticker-session over the ``window`` sessions strictly before it.

    ``kept``: news rows (``session, ticker``) after the filter; ``members``: ``session, ticker``
    rows (:func:`nsa.data.coverage.membership_panel`). A news day is a session with at least
    one kept row of the ticker. Only member rows with a full window inside ``sessions``
    (position >= ``window``) are returned, in ``members`` order (index reset).
    """
    sess = pd.DatetimeIndex(sessions).astype("datetime64[ns]")
    big = len(sess) + 1
    news = kept.dropna(subset=["session", "ticker"])[["session", "ticker"]].drop_duplicates()
    codes = pd.Index(pd.unique(pd.concat([news["ticker"], members["ticker"]])))
    npos = sess.get_indexer(news["session"].astype("datetime64[ns]"))
    nkey = codes.get_indexer(news["ticker"]).astype("int64") * big + npos
    nkey = np.sort(nkey[npos >= 0])
    mpos = sess.get_indexer(members["session"].astype("datetime64[ns]"))
    full = mpos >= window
    mbase = codes.get_indexer(members["ticker"]).astype("int64")[full] * big
    mpos = mpos[full]
    lo = np.searchsorted(nkey, mbase + mpos - window, side="left")
    hi = np.searchsorted(nkey, mbase + mpos, side="left")
    return pd.Series(hi - lo, dtype="int64")


def artifact_name(
    *, max_tickers: int | None, rescue_max: int | None, default: tuple[int, int | None]
) -> str:
    """``repeated_headlines.csv`` for the configured rule, a suffixed name for any variant."""
    if (max_tickers, rescue_max) == default:
        return "repeated_headlines.csv"
    if max_tickers is None:
        return "repeated_headlines_nofilter.csv"
    suffix = f"_max{max_tickers}" + ("" if rescue_max is None else f"_rescue{rescue_max}")
    return f"repeated_headlines{suffix}.csv"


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


def _removed_section(report: dict) -> pd.DataFrame:
    table = pd.DataFrame(report["by_source_year"])
    return table.assign(
        section="removed",
        counting=report["counting"],
        max_tickers=report["max_tickers"],
        rescue_max=report["rescue_max"],
    )


def build_report(
    keyed: pd.DataFrame,
    *,
    max_tickers: int | None,
    rescue_max: int | None,
    name_table: dict[str, set[tuple[str, ...]]] | None,
    members: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    holdout_start: date,
    window: int = 252,
) -> tuple[pd.DataFrame, dict]:
    """Long table for ``results/repeated_headlines*.csv`` and a summary dict.

    ``keyed``: ALL keyed news (both sources, all dates; ``title`` and ``ticker_raw`` when
    ``rescue_max`` is set). ``members``: ``session, ticker`` member rows. Sections:

    - ``dev_distribution``: :func:`distribution_table` over development sessions;
    - ``removed``: per ``source_file`` and session year, ``counting`` = ``joint`` (n_tickers over
      both sources, the rule applied) and ``per_source`` (n_tickers within each file, for
      comparison);
    - ``coverage``: ``median_trailing_news_days`` = median over development member
      ticker-sessions with a full window of :func:`trailing_news_days` after the joint filter;
    - ``name_table`` (with a rescue): share of development member tickers with a company name.
    """
    holdout = pd.Timestamp(holdout_start)
    dist = distribution_table(keyed, until=holdout_start)
    parts = [dist.assign(section="dev_distribution")]
    summary: dict = {}
    for per_source in (False, True):
        counts = count_tickers(keyed, per_source=per_source)
        kept, report = filter_repeated(
            keyed,
            max_tickers,
            rescue_max=rescue_max,
            name_table=name_table,
            counts=counts,
            per_source=per_source,
        )
        parts.append(_removed_section(report))
        summary[report["counting"]] = {k: v for k, v in report.items() if k != "by_source_year"}
        if not per_source:
            dev_members = members[members["session"] < holdout]
            days = trailing_news_days(kept, dev_members, sessions, window=window)
            median = float(days.median()) if len(days) else float("nan")
            summary["median_trailing_news_days"] = median
            parts.append(
                pd.DataFrame(
                    {
                        "section": ["coverage"],
                        "metric": ["median_trailing_news_days"],
                        "value": [median],
                        "n": [len(days)],
                    }
                )
            )
    if name_table is not None:
        tickers = pd.Index(members.loc[members["session"] < holdout, "ticker"].unique())
        share = float(tickers.isin(list(name_table)).mean()) if len(tickers) else float("nan")
        summary["name_coverage"] = share
        parts.append(
            pd.DataFrame(
                {
                    "section": ["name_table"],
                    "metric": ["dev_members_with_name"],
                    "value": [share],
                    "n": [len(tickers)],
                }
            )
        )
    first = ["section", "counting", "source_file", "bucket", "year", "max_tickers", "rescue_max"]
    table = pd.concat(parts, ignore_index=True)
    for col in first + ["metric", "value", "n"]:
        if col not in table.columns:
            table[col] = pd.NA
    table = table[first + [c for c in table.columns if c not in first]]
    ints = ["year", "max_tickers", "rescue_max", "rows", "headlines", "rows_in"]
    ints += ["rows_removed", "rows_rescued", "n"]
    table[ints] = table[ints].astype("Int64")  # blanks, not floats, in the long table
    return table, summary


def run_repeated_headlines(
    settings: Settings, *, max_tickers: int | None, rescue_max: int | None
) -> tuple[pd.DataFrame, dict]:
    """Load all headlines (no prices or returns), members and names; :func:`build_report`."""
    from nsa.data.coverage import membership_panel
    from nsa.data.download import sp500_names_path
    from nsa.data.universe import load_constituents
    from nsa.text.names import load_name_table

    columns = [*NEWS_COLUMNS, "title"] if rescue_max is not None else list(NEWS_COLUMNS)
    tmap = loaders.ticker_map(settings)
    sessions = panel_sessions(settings.dates.dev_start, settings.dates.data_end)
    keyed = load_keyed_news(settings, sessions=sessions, ticker_map=tmap, columns=columns)
    constituents = load_constituents(loaders.constituents_path(settings))
    members = membership_panel(constituents, sessions, tmap)
    members = members[members["session"] >= pd.Timestamp(settings.dates.dev_start)]
    name_table = None
    if rescue_max is not None:
        raw = settings.paths.raw
        paths = [sp500_names_path(raw, c) for c in settings.sources.sp500_names_commits]
        name_table = load_name_table(paths)
    return build_report(
        keyed,
        max_tickers=max_tickers,
        rescue_max=rescue_max,
        name_table=name_table,
        members=members,
        sessions=sessions,
        holdout_start=settings.dates.holdout_start,
    )
