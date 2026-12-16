"""The single gate through which code reads ``data/processed``.

Every loader that can return prices, returns or other outcome-bearing rows takes a
:class:`~nsa.validation.holdout.HoldoutGuard`. By default it calls ``guard.check``: rows dated on
or after the holdout start raise :class:`~nsa.validation.holdout.HoldoutLockedError` unless the
guard was unlocked (``nsa --unlock-holdout REASON ...``, which is logged). ``truncate=True`` drops
those rows instead, and must be asked for explicitly.

Headlines (:func:`load_news`) carry no returns and need no guard; they are read through DuckDB
with column projection, so titles are only loaded when a caller names them.

Return validity rule: returns used as data come from :func:`load_returns`, or from
``daily_returns`` output passed through :func:`apply_return_validity` (source joins, Yahoo jump
flags, vendor splice dates). Only diagnostics of the raw files (jump check, crosschecks, splice
counts) read unvalidated returns.

Writers of processed data (ingestion, panel building) live in their own modules; reading
processed files anywhere else is forbidden by ``tests/data/test_loaders.py``.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from nsa.config import Settings
from nsa.data.download import SP500_FILENAME
from nsa.data.prices import daily_returns, invalidate_dates, sessions_covering
from nsa.data.schemas import PriceSchema
from nsa.data.segments import foreign_rows, listing_segments
from nsa.data.universe import TickerMap, load_constituents
from nsa.validation.holdout import HoldoutGuard

# Columns stored in data/processed/news (``year`` is the hive partition key).
NEWS_COLUMNS = (
    "ts_source",
    "ticker_raw",
    "title",
    "title_norm",
    "headline_hash",
    "publisher",
    "url",
    "source_file",
    "year",
)
_PRICE_COLUMNS = list(PriceSchema.columns)
SOURCE_FNSPID = "fnspid"
SOURCE_YAHOO = "yahoo"


# --------------------------------------------------------------------------------------------
# Locations (no reads)
# --------------------------------------------------------------------------------------------


def prices_dir(settings: Settings) -> Path:
    return settings.paths.processed / "prices"


def prices_ext_dir(settings: Settings) -> Path:
    """Yahoo extensions of truncated FNSPID price files (``nsa data extend-prices``), one file
    per FNSPID file stem."""
    return settings.paths.processed / "prices_ext"


def news_glob(settings: Settings) -> str:
    return (settings.paths.processed / "news" / "**" / "*.parquet").as_posix()


def news_daily_path(settings: Settings) -> Path:
    return settings.paths.processed / "news_daily.parquet"


SENTIMENT_FILES = {
    "daily": "sentiment_daily.parquet",
    "by_source": "sentiment_daily_by_source.parquet",
    "shift": "sentiment_daily_shift.parquet",
}


def sentiment_path(settings: Settings, variant: str = "daily") -> Path:
    """Daily sentiment panel: ``daily`` (canonical), ``by_source`` or ``shift`` (Nasdaq
    2009-2019 date-only stamps moved one day later; robustness)."""
    if variant not in SENTIMENT_FILES:
        raise ValueError(f"variant must be one of {sorted(SENTIMENT_FILES)}, got {variant!r}")
    return settings.paths.processed / SENTIMENT_FILES[variant]


def factors_path(settings: Settings) -> Path:
    return settings.paths.processed / "factors_daily.parquet"


def ticker_map(settings: Settings) -> TickerMap:
    return TickerMap.from_yaml(settings.paths.root / "configs" / "ticker_map.yaml")


def price_files(directory: Path) -> dict[str, Path]:
    """Price files by file stem (as stored; some stems are lowercase), sorted. Lists names only."""
    return {p.stem: p for p in sorted(Path(directory).glob("*.parquet"))}


def _guarded(df: pd.DataFrame, guard: HoldoutGuard, date_col: str, truncate: bool) -> pd.DataFrame:
    return guard.truncate(df, date_col) if truncate else guard.check(df, date_col)


# --------------------------------------------------------------------------------------------
# Prices and returns (guarded)
# --------------------------------------------------------------------------------------------


def load_prices(
    tickers: list[str] | None,
    settings: Settings,
    guard: HoldoutGuard,
    *,
    truncate: bool = False,
    include_extensions: bool = True,
) -> pd.DataFrame:
    """Daily prices with a canonical ``ticker`` column first, then the ``PriceSchema`` columns,
    then ``source`` (``fnspid`` or ``yahoo``).

    ``tickers`` are canonical ids (case-insensitive; ``FB`` and ``fb`` both mean ``META``);
    ``None`` loads every price file. ``ticker_raw`` keeps the file stem as stored. Raises
    ``ValueError`` for a requested ticker with no price file and for two files that map to the
    same canonical id on the same date. Rows are sorted by ``ticker, date``.

    ``include_extensions`` (default) appends, per FNSPID file, its Yahoo extension from
    :func:`prices_ext_dir` (same ``ticker_raw``). FNSPID wins: extension rows dated on or before
    the FNSPID file's last pre-holdout date (the date ``nsa data extend-prices`` extends from) are
    dropped, so the sources never interleave; an extension left with no row raises
    ``ValueError`` (stale: re-run ``nsa data extend-prices``), and so does any extension row on
    or after the holdout start, even with ``truncate``. Price levels are not comparable
    across the join (adjustment bases differ); :func:`load_returns` marks the join day's returns
    invalid. Extension files without an FNSPID file are ignored.
    """
    tmap = ticker_map(settings)
    files = price_files(prices_dir(settings))
    canon = {stem: tmap.canonical(stem, date.min) for stem in files}
    if tickers is None:
        chosen = list(files)
    else:
        wanted = {tmap.canonical(t, date.min) for t in tickers}
        missing = sorted(wanted - set(canon.values()))
        if missing:
            raise ValueError(f"no price file for ticker(s): {', '.join(missing)}")
        chosen = [stem for stem in files if canon[stem] in wanted]
    ext = price_files(prices_ext_dir(settings)) if include_extensions else {}
    frames = []
    for stem in chosen:
        own = pd.read_parquet(files[stem]).assign(source=SOURCE_FNSPID)
        frames.append(own)
        if stem in ext:
            more = pd.read_parquet(ext[stem]).assign(ticker_raw=stem)
            holdout = pd.Timestamp(guard.holdout_start)
            if (more["date"] >= holdout).any():  # never truncated away: extensions stop before
                raise ValueError(
                    f"Yahoo extension of {stem} has rows on or after {holdout.date()} "
                    "(the holdout); re-run `nsa data extend-prices`"
                )
            pre = own.loc[own["date"] < holdout, "date"]
            if len(pre):
                more = more[more["date"] > pre.max()]
            if more.empty:
                raise ValueError(
                    f"Yahoo extension of {stem} has no row after its FNSPID data; "
                    "re-run `nsa data extend-prices`"
                )
            frames.append(more.assign(source=SOURCE_YAHOO))
    if frames:
        df = pd.concat(frames, ignore_index=True)
    else:
        df = pd.DataFrame({c: pd.Series(dtype="float64") for c in _PRICE_COLUMNS})
        df = df.astype({"date": "datetime64[ns]", "ticker_raw": "object"})
        df["source"] = pd.Series(dtype="object")
    df = _guarded(df, guard, "date", truncate)
    PriceSchema.validate(df.drop(columns="source"))  # strict: no unknown column
    df = df[[*_PRICE_COLUMNS, "source"]].copy()
    df.insert(0, "ticker", df["ticker_raw"].map(canon))
    dup = df.duplicated(["ticker", "date"], keep=False)
    if dup.any():
        clash = sorted(df.loc[dup, "ticker"].unique())
        raise ValueError(f"several price files map to the same ticker and date: {clash}")
    return df.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def load_returns(
    tickers: list[str] | None,
    settings: Settings,
    guard: HoldoutGuard,
    *,
    truncate: bool = False,
    exclude_foreign_segments: bool = True,
    exclude_jump_flags: bool = True,
    include_extensions: bool = True,
) -> pd.DataFrame:
    """``daily_returns`` over :func:`load_prices` (same guard semantics), with ``ticker`` first.

    Sessions come from the NYSE calendar over the loaded date range, so gaps are measured only
    within the data actually loaded (never beyond the holdout cut).

    ``exclude_foreign_segments`` (default) drops the rows of foreign listing segments (an
    unrelated earlier company that used the same symbol; see :mod:`nsa.data.segments`), judged
    against the S&P 500 constituents file (:func:`segment_table`) the same way whether or not
    the holdout is unlocked. Lookbacks must still count sessions and stop at a ``segment_id``
    change.

    Returns on ``prices.vendor_splice_dates`` are always invalid
    (:func:`invalidate_vendor_splices`).

    ``exclude_jump_flags`` (default) sets ``ret_cc_valid`` and ``ret_co_valid`` to False on the
    (ticker, date) days listed in ``results/jump_flags.csv`` (``nsa data jump-check``: local and
    Yahoo returns disagree); a missing artifact raises ``FileNotFoundError``.

    ``include_extensions`` is passed to :func:`load_prices`; the ``source`` column is carried
    over, and the returns of each file's first Yahoo row (the join with FNSPID) are invalid
    (:func:`invalidate_joins`).
    """
    prices = load_prices(
        tickers, settings, guard, truncate=truncate, include_extensions=include_extensions
    )
    rets = daily_returns(prices, sessions_covering(prices))
    rets["source"] = prices["source"]  # daily_returns keeps the index of prices
    canon = prices.drop_duplicates("ticker_raw").set_index("ticker_raw")["ticker"]
    rets.insert(0, "ticker", rets["ticker_raw"].map(canon))
    if exclude_foreign_segments and len(rets):
        cut = truncate or not guard.unlocked  # no row on or after the holdout start was loaded
        seg = segment_table(rets, settings, cut_at_holdout=cut)
        rets = rets[~foreign_rows(rets, seg)].copy()
    return apply_return_validity(rets, settings, exclude_jump_flags=exclude_jump_flags)


def apply_return_validity(
    rets: pd.DataFrame, settings: Settings, *, exclude_jump_flags: bool = True
) -> pd.DataFrame:
    """THE validity rules on top of :func:`~nsa.data.prices.daily_returns` (gaps, segment starts
    and off-session days are already there), in this order: source joins
    (:func:`invalidate_joins`), Yahoo jump flags (``results/jump_flags.csv``, keyed by canonical
    ``ticker``; skipped with ``exclude_jump_flags=False``), vendor splice dates
    (:func:`invalidate_vendor_splices`).

    ``rets`` needs ``ticker``, ``ticker_raw``, ``date``, ``source`` and the validity columns,
    in date order within each ``ticker_raw`` (as :func:`load_returns` builds it). Any consumer
    of ``daily_returns`` output that uses returns as data (not a diagnostic of the raw files)
    must go through :func:`load_returns` or this helper.
    """
    flags = _jump_flag_keys(settings) if exclude_jump_flags else None
    out = invalidate_joins(rets)
    if flags is not None and len(flags) and len(out):
        hit = pd.MultiIndex.from_frame(out[["ticker", "date"]]).isin(flags)
        out.loc[hit, ["ret_cc_valid", "ret_co_valid"]] = False
    return invalidate_vendor_splices(out, settings)


def invalidate_joins(rets: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``rets`` with ``ret_cc_valid`` and ``ret_co_valid`` False on each file's first
    ``source == "yahoo"`` row: the previous close comes from FNSPID, on another adjustment
    basis. ``rets`` must be in date order within each ``ticker_raw`` (as from load_prices)."""
    out = rets.copy()
    yahoo = out["source"].eq(SOURCE_YAHOO)
    prev = yahoo.groupby(out["ticker_raw"]).shift(1, fill_value=False).astype(bool)
    out.loc[yahoo & ~prev, ["ret_cc_valid", "ret_co_valid"]] = False
    return out


def invalidate_vendor_splices(rets: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Mark ``ret_cc`` and ``ret_co`` invalid on ``prices.vendor_splice_dates`` for every file.

    FNSPID splices downloads with different adjustment bases on those dates, so the return
    across the splice is meaningless whether or not Yahoo confirms it. Part of
    :func:`apply_return_validity`. Rows with
    ``source == "yahoo"`` (a Yahoo extension) are left alone: the splice is FNSPID's.
    """
    hit = invalidate_dates(rets, settings.prices.vendor_splice_dates)
    if "source" not in rets.columns:
        return hit
    yahoo = rets["source"].eq(SOURCE_YAHOO)
    cols = ["ret_cc_valid", "ret_co_valid"]
    hit.loc[yahoo, cols] = rets.loc[yahoo, cols]
    return hit


def jump_flags_path(settings: Settings) -> Path:
    return settings.paths.results / "jump_flags.csv"


def _jump_flag_keys(settings: Settings) -> pd.MultiIndex:
    path = jump_flags_path(settings)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing {path}: run `nsa data jump-check`, or pass exclude_jump_flags=False"
        )
    df = pd.read_csv(path, usecols=["ticker", "date"], dtype={"ticker": str})  # results/
    return pd.MultiIndex.from_arrays(
        [df["ticker"], pd.to_datetime(df["date"]).astype("datetime64[ns]")]
    )


def constituents_path(settings: Settings) -> Path:
    return settings.paths.raw / "sp500" / SP500_FILENAME


def listing_segments_path(settings: Settings) -> Path:
    return settings.paths.results / "listing_segments.csv"


def load_listing_segments(settings: Settings) -> pd.DataFrame:
    """``results/listing_segments.csv`` (``nsa data listing-segments``): one row per listing
    segment of the scoring universe's price files, ``start``/``end`` as datetimes. Dates only,
    no prices; a missing artifact raises ``FileNotFoundError``."""
    path = listing_segments_path(settings)
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}: run `nsa data listing-segments`")
    df = pd.read_csv(path, dtype={"ticker": str, "ticker_raw": str})  # results/
    for col in ("start", "end"):
        df[col] = pd.to_datetime(df[col]).astype("datetime64[ns]")
    df["foreign"] = df["foreign"].astype(bool)
    return df


def segment_table(
    rets: pd.DataFrame, settings: Settings, *, cut_at_holdout: bool = False
) -> pd.DataFrame:
    """:func:`~nsa.data.segments.listing_segments` of ``rets`` (as :func:`load_returns` returns
    them) against S&P 500 membership from the constituents file.

    Membership is judged over a fixed window, the NYSE sessions from the earlier of the first
    loaded date and ``dates.dev_start`` through ``dates.data_end``, not over the loaded dates.
    ``cut_at_holdout`` says the rows stop at the holdout start (truncated or locked load): a
    segment reaching the last session before it is open-ended (``open_after``), so a listing
    that runs into the holdout is judged as when the holdout rows are loaded.
    """
    from nsa.data.calendar import trading_sessions
    from nsa.data.coverage import membership_panel  # coverage imports this module

    path = constituents_path(settings)
    if not path.is_file():
        raise FileNotFoundError(f"missing constituents file: {path}")
    dates = settings.dates
    first = min(rets["date"].min().date(), dates.dev_start) if len(rets) else dates.dev_start
    window = trading_sessions(first, dates.data_end)
    membership = membership_panel(load_constituents(path), window, ticker_map(settings))
    open_after = None
    if cut_at_holdout:
        before = trading_sessions(dates.holdout_start - timedelta(days=14), dates.holdout_start)
        open_after = before[before < pd.Timestamp(dates.holdout_start)].max()
    return listing_segments(rets, membership, open_after=open_after)


# --------------------------------------------------------------------------------------------
# News panel and factors (guarded)
# --------------------------------------------------------------------------------------------


def load_news_daily(
    settings: Settings, guard: HoldoutGuard, *, truncate: bool = False
) -> pd.DataFrame:
    """The daily news panel (``data/processed/news_daily.parquet``), guarded on ``session``."""
    df = pd.read_parquet(news_daily_path(settings))
    return _guarded(df, guard, "session", truncate)


def load_factors(
    settings: Settings, guard: HoldoutGuard, *, truncate: bool = False
) -> pd.DataFrame:
    """Fama-French daily factors indexed by ``date``, guarded on that index."""
    df = pd.read_parquet(factors_path(settings))
    flat = _guarded(df.reset_index(), guard, "date", truncate)
    return flat.set_index("date")


def load_sentiment(
    settings: Settings, guard: HoldoutGuard, *, variant: str = "daily", truncate: bool = False
) -> pd.DataFrame:
    """The daily sentiment panel (:func:`sentiment_path`), guarded on ``session``.

    Sentiment carries no returns, but holdout sessions stay behind the guard so later plans
    cannot use holdout sentiment rows without unlocking.
    """
    df = pd.read_parquet(sentiment_path(settings, variant))
    return _guarded(df, guard, "session", truncate)


def factor_calendar(path: Path) -> tuple[pd.DatetimeIndex, list[str]]:
    """Dates and column names of a factors file, without reading any factor value.

    For data-layer audits, which report the file's date range (holdout included) but must not
    read holdout returns.
    """
    meta = pq.read_schema(path).pandas_metadata or {}
    index_cols = [c for c in meta.get("index_columns", []) if isinstance(c, str)]
    dates = pd.read_parquet(path, columns=[]).index
    cols = [c for c in pq.read_schema(path).names if c not in index_cols]
    return pd.DatetimeIndex(dates), cols


# --------------------------------------------------------------------------------------------
# Headlines (no returns, no guard)
# --------------------------------------------------------------------------------------------


def _sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def news_query(columns: list[str], glob: str, *, until: date | None = None) -> str:
    """DuckDB SQL selecting ``columns`` from the headline Parquet files matching ``glob``.

    Only the named columns are read (projection). ``until`` keeps rows with
    ``ts_source < until`` (exclusive). Use as ``FROM (<query>)`` in aggregations.
    """
    if not columns:
        raise ValueError("columns must name at least one news column")
    unknown = [c for c in columns if c not in NEWS_COLUMNS]
    if unknown:
        raise ValueError(f"unknown news column(s): {unknown}; known: {list(NEWS_COLUMNS)}")
    cols = ", ".join(f'"{c}"' for c in columns)
    sql = f"SELECT {cols} FROM read_parquet({_sql_str(glob)}, hive_partitioning=true)"
    if until is not None:
        sql += f" WHERE ts_source < TIMESTAMP {_sql_str(pd.Timestamp(until).isoformat(' '))}"
    return sql


def load_news(columns: list[str], settings: Settings, *, until: date | None = None) -> pd.DataFrame:
    """Headline rows with only ``columns`` (see :func:`news_query`); ``until`` is exclusive."""
    con = duckdb.connect()
    try:
        return con.sql(news_query(columns, news_glob(settings), until=until)).df()
    finally:
        con.close()
