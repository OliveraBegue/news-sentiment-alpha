"""The single gate through which code reads ``data/processed``.

Every loader that can return prices, returns or other outcome-bearing rows takes a
:class:`~nsa.validation.holdout.HoldoutGuard`. By default it calls ``guard.check``: rows dated on
or after the holdout start raise :class:`~nsa.validation.holdout.HoldoutLockedError` unless the
guard was unlocked (``nsa --unlock-holdout REASON ...``, which is logged). ``truncate=True`` drops
those rows instead, and must be asked for explicitly.

Headlines (:func:`load_news`) carry no returns and need no guard; they are read through DuckDB
with column projection, so titles are only loaded when a caller names them.

Writers of processed data (ingestion, panel building) live in their own modules; reading
processed files anywhere else is forbidden by ``tests/data/test_loaders.py``.
"""

from __future__ import annotations

from datetime import date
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


# --------------------------------------------------------------------------------------------
# Locations (no reads)
# --------------------------------------------------------------------------------------------


def prices_dir(settings: Settings) -> Path:
    return settings.paths.processed / "prices"


def news_glob(settings: Settings) -> str:
    return (settings.paths.processed / "news" / "**" / "*.parquet").as_posix()


def news_daily_path(settings: Settings) -> Path:
    return settings.paths.processed / "news_daily.parquet"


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
) -> pd.DataFrame:
    """Daily prices with a canonical ``ticker`` column first, then the ``PriceSchema`` columns.

    ``tickers`` are canonical ids (case-insensitive; ``FB`` and ``fb`` both mean ``META``);
    ``None`` loads every price file. ``ticker_raw`` keeps the file stem as stored. Raises
    ``ValueError`` for a requested ticker with no price file and for two files that map to the
    same canonical id on the same date. Rows are sorted by ``ticker, date``.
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
    if chosen:
        df = pd.concat([pd.read_parquet(files[s]) for s in chosen], ignore_index=True)
    else:
        df = pd.DataFrame({c: pd.Series(dtype="float64") for c in _PRICE_COLUMNS})
        df = df.astype({"date": "datetime64[ns]", "ticker_raw": "object"})
    df = _guarded(df, guard, "date", truncate)
    PriceSchema.validate(df)
    df = df[_PRICE_COLUMNS].copy()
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
) -> pd.DataFrame:
    """``daily_returns`` over :func:`load_prices` (same guard semantics), with ``ticker`` first.

    Sessions come from the NYSE calendar over the loaded date range, so gaps are measured only
    within the data actually loaded (never beyond the holdout cut).

    ``exclude_foreign_segments`` (default) drops the rows of foreign listing segments (an
    unrelated earlier company that used the same symbol; see :mod:`nsa.data.segments`), judged
    against the S&P 500 constituents file. Lookbacks must still count sessions and stop at a
    ``segment_id`` change.

    Returns on ``prices.vendor_splice_dates`` are always invalid
    (:func:`invalidate_vendor_splices`).

    ``exclude_jump_flags`` (default) sets ``ret_cc_valid`` and ``ret_co_valid`` to False on the
    (ticker, date) days listed in ``results/jump_flags.csv`` (``nsa data jump-check``: local and
    Yahoo returns disagree); a missing artifact raises ``FileNotFoundError``.
    """
    flags = _jump_flag_keys(settings) if exclude_jump_flags else None
    prices = load_prices(tickers, settings, guard, truncate=truncate)
    rets = daily_returns(prices, sessions_covering(prices))
    canon = prices.drop_duplicates("ticker_raw").set_index("ticker_raw")["ticker"]
    rets.insert(0, "ticker", rets["ticker_raw"].map(canon))
    if exclude_foreign_segments and len(rets):
        rets = rets[~foreign_rows(rets, segment_table(rets, settings))].copy()
    if flags is not None and len(flags):
        hit = pd.MultiIndex.from_frame(rets[["ticker", "date"]]).isin(flags)
        rets.loc[hit, ["ret_cc_valid", "ret_co_valid"]] = False
    return invalidate_vendor_splices(rets, settings)


def invalidate_vendor_splices(rets: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Mark ``ret_cc`` and ``ret_co`` invalid on ``prices.vendor_splice_dates`` for every file.

    FNSPID splices downloads with different adjustment bases on those dates, so the return
    across the splice is meaningless whether or not Yahoo confirms it. :func:`load_returns`
    always applies this; other consumers of :func:`daily_returns` output must too.
    """
    return invalidate_dates(rets, settings.prices.vendor_splice_dates)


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


def segment_table(rets: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """:func:`~nsa.data.segments.listing_segments` of ``rets`` (as :func:`load_returns` returns
    them) against S&P 500 membership from the constituents file over the sessions of ``rets``."""
    from nsa.data.coverage import membership_panel  # coverage imports this module

    path = constituents_path(settings)
    if not path.is_file():
        raise FileNotFoundError(f"missing constituents file: {path}")
    membership = membership_panel(
        load_constituents(path), sessions_covering(rets), ticker_map(settings)
    )
    return listing_segments(rets, membership)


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
