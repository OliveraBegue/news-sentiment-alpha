"""Daily price ingestion (FNSPID), cross-source comparison and leak-free daily returns.

Storage layout: one Parquet file per ticker, ``<out_dir>/<TICKER>.parquet``, sorted ascending by
date. Chosen over initial-letter partitions because downstream code reads per-ticker series.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from nsa.data.calendar import trading_sessions
from nsa.data.schemas import PriceSchema

_PRICE_COLS = ["open", "high", "low", "close", "adj_close"]
_RENAME = {"adj close": "adj_close"}
_COLUMNS = ["date", "ticker_raw", *_PRICE_COLS, "volume"]


@dataclass
class PriceIngestReport:
    """Row accounting. Each rejected row is counted under exactly one reason, in this order:
    unparseable date or duplicate date (detected on parsed dates, before any NaN filter), then
    NaN values, then non-positive price.

    Price policy: a row whose ``close``, ``high``, ``low`` or ``adj_close`` is missing or <= 0 is
    dropped and counted; a row whose only defect is ``open <= 0`` is KEPT with ``open = NaN`` and
    counted in ``rows_open_set_nan`` (not a rejection). A missing (already NaN) open is not a
    defect and is not counted anywhere. No value is interpolated.

    rows_written = rows_read - rejected_nan - rejected_duplicate_date - rejected_nonpositive.
    members_ignored counts junk/directory/non-CSV ZIP entries; files_skipped counts CSVs that
    could not be used (listed with a reason in skipped_files); tickers_empty lists tickers with
    no valid row left.
    """

    files_read: int = 0
    files_skipped: int = 0
    members_ignored: int = 0
    skipped_files: list[str] = field(default_factory=list)
    tickers_empty: list[str] = field(default_factory=list)
    rows_read: int = 0
    rows_rejected_nonpositive: int = 0  # close/high/low/adj_close <= 0 (or volume < 0)
    rows_open_set_nan: int = 0  # kept rows whose open <= 0 was set to NaN
    rows_rejected_duplicate_date: int = 0
    rows_rejected_nan: int = 0
    rows_written: int = 0
    tickers_written: int = 0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _is_csv_member(info: zipfile.ZipInfo) -> bool:
    parts = PurePosixPath(info.filename).parts
    if info.is_dir() or not parts or parts[0] == "__MACOSX":
        return False
    name = parts[-1]
    return name.lower().endswith(".csv") and not name.startswith("._")


_REQUIRED_COLS = ["high", "low", "close", "adj_close", "volume"]  # a NaN here rejects the row
_STRICT_PRICE_COLS = ["high", "low", "close", "adj_close"]  # <= 0 here rejects the row


def _classify_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Parse one ticker's raw CSV frame and give each row its disposition (or NA = kept as is).

    Each rejected row gets exactly one reason, in this order: ``duplicate_date`` (detected on
    parsed dates before the NaN filter: a duplicated date is ambiguous, so every one of its rows
    is dropped even if only one has valid values), then ``nan`` (unparseable date, or a missing
    close/high/low/adj_close/volume; a missing ``open`` does NOT reject the row), then
    ``nonpositive`` (close/high/low/adj_close <= 0 or volume < 0). A row that survives all of
    these but has ``open <= 0`` gets the non-rejecting tag ``open_set_nan``: it is kept and
    :func:`_clean_one` sets its open to NaN. The returned frame holds the parsed values as read
    (open not yet blanked), so ``open <= 0`` stays visible for rejected rows too.
    """
    df = pd.DataFrame({"date": pd.to_datetime(raw["date"], errors="coerce", format="%Y-%m-%d")})
    for col in [*_PRICE_COLS, "volume"]:
        df[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)
    reason = pd.Series(pd.NA, index=df.index, dtype="object")
    dup_mask = df["date"].notna() & df.duplicated("date", keep=False)
    reason[dup_mask] = "duplicate_date"
    nan_mask = reason.isna() & df[["date", *_REQUIRED_COLS]].isna().any(axis=1)
    reason[nan_mask] = "nan"
    bad = reason.isna() & ((df[_STRICT_PRICE_COLS] <= 0).any(axis=1) | (df["volume"] < 0))
    reason[bad] = "nonpositive"
    reason[reason.isna() & (df["open"] <= 0)] = "open_set_nan"
    return df, reason


def _clean_one(raw: pd.DataFrame, ticker: str, report: PriceIngestReport) -> pd.DataFrame:
    """Validate and clean one ticker's raw CSV frame, updating the report counters."""
    report.rows_read += len(raw)
    df, reason = _classify_rows(raw)
    report.rows_rejected_duplicate_date += int((reason == "duplicate_date").sum())
    report.rows_rejected_nan += int((reason == "nan").sum())
    report.rows_rejected_nonpositive += int((reason == "nonpositive").sum())
    open_fix = reason == "open_set_nan"
    report.rows_open_set_nan += int(open_fix.sum())
    df.loc[open_fix, "open"] = np.nan
    df = df[reason.isna() | open_fix]
    df = df.sort_values("date").reset_index(drop=True)
    df.insert(1, "ticker_raw", ticker)
    df["date"] = df["date"].astype("datetime64[ns]")
    return df[_COLUMNS]


def _iter_price_csvs(zip_path: Path) -> Iterator[tuple[str, str, pd.DataFrame | None, str]]:
    """Yield ``(member_name, ticker, raw_frame, problem)`` for each ZIP member.

    ``raw_frame`` is None and ``problem`` explains why for junk members (``problem == "junk"``)
    and unusable CSVs; otherwise ``problem`` is empty and columns are already renamed.
    """
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if not _is_csv_member(info):
                yield info.filename, "", None, "junk"
                continue
            ticker = PurePosixPath(info.filename).stem
            with zf.open(info) as fh:
                try:
                    raw = pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8"), dtype=str)
                except (
                    pd.errors.ParserError,
                    pd.errors.EmptyDataError,
                    UnicodeDecodeError,
                ) as exc:
                    yield info.filename, ticker, None, f"unreadable ({exc})"
                    continue
            raw = raw.rename(columns=_RENAME)
            missing = {"date", *_PRICE_COLS, "volume"} - set(raw.columns)
            if missing:
                yield info.filename, ticker, None, f"missing columns {sorted(missing)}"
                continue
            yield info.filename, ticker, raw, ""


def ingest_fnspid_prices(zip_path: Path, out_dir: Path) -> PriceIngestReport:
    """Read the FNSPID price ZIP member by member (no extraction) into per-ticker Parquet."""
    report = PriceIngestReport()
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ticker, raw, problem in _iter_price_csvs(zip_path):
        if problem == "junk":
            report.members_ignored += 1
            continue
        if raw is None:
            report.files_skipped += 1
            report.skipped_files.append(f"{name}: {problem}")
            continue
        report.files_read += 1
        df = _clean_one(raw, ticker, report)
        if df.empty:
            report.tickers_empty.append(ticker)
            continue
        PriceSchema.validate(df)
        df.to_parquet(out_dir / f"{ticker}.parquet", index=False)
        report.rows_written += len(df)
        report.tickers_written += 1
    return report


def price_rejects(zip_path: Path) -> pd.DataFrame:
    """Rows rejected by price ingestion, counted per ticker, calendar year and reason.

    Uses the same reader and the same rejection rules as :func:`ingest_fnspid_prices`, so the
    totals per reason equal the ingestion report. ``reason`` is ``duplicate_date``, ``nan`` or
    ``nonpositive`` (dropped rows) or ``open_set_nan`` (rows KEPT with open set to NaN, listed
    so the policy action is visible). Columns: ``ticker_raw, year, reason, n_rows, n_open_le0``
    (rows among them whose open is <= 0). ``year`` is missing when the date did not parse.
    Read-only: nothing is written.
    """
    frames = []
    for _, ticker, raw, _problem in _iter_price_csvs(zip_path):
        if raw is None:
            continue
        df, reason = _classify_rows(raw)
        bad = reason.notna()
        if not bad.any():
            continue
        frames.append(
            pd.DataFrame(
                {
                    "ticker_raw": ticker,
                    "year": df.loc[bad, "date"].dt.year.astype("Int64"),
                    "reason": reason[bad],
                    "open_le0": (df.loc[bad, "open"] <= 0).astype("int64"),
                }
            )
        )
    cols = ["ticker_raw", "year", "reason", "n_rows", "n_open_le0"]
    if not frames:
        return pd.DataFrame(columns=cols)
    allr = pd.concat(frames, ignore_index=True)
    out = (
        allr.groupby(["ticker_raw", "year", "reason"], dropna=False)
        .agg(n_rows=("open_le0", "size"), n_open_le0=("open_le0", "sum"))
        .reset_index()
        .sort_values(["year", "ticker_raw", "reason"], na_position="first")
        .reset_index(drop=True)
    )
    return out[cols]


# Last yfinance error text per symbol that came back empty (see :func:`yfinance_error`).
_YF_ERRORS: dict[str, str] = {}


def yfinance_error(symbol: str) -> str | None:
    """yfinance's error text for ``symbol`` from the last :func:`fetch_yfinance` call that
    returned nothing for it (e.g. "possibly delisted; no timezone found"), else None."""
    return _YF_ERRORS.get(symbol)


class _LogCapture(logging.Handler):
    """Collects the messages yfinance logs (its per-symbol failure reasons)."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def fetch_yfinance(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    """Download daily bars from yfinance with ``auto_adjust=False``; ``end`` is inclusive.

    A symbol that comes back empty is skipped; the reason yfinance logs for it (e.g. "possibly
    delisted; no timezone found") is kept for :func:`yfinance_error`."""
    import yfinance as yf

    frames = []
    for ticker in tickers:
        _YF_ERRORS.pop(ticker, None)
        capture = _LogCapture()
        yf_logger = logging.getLogger("yfinance")
        yf_logger.addHandler(capture)
        try:
            raw = yf.download(
                ticker,
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                auto_adjust=False,
                progress=False,
                multi_level_index=False,
            )
        finally:
            yf_logger.removeHandler(capture)
        if raw is None or raw.empty:
            said = [m for m in capture.messages if ticker in m] or capture.messages
            text = said[-1] if said else "empty response"
            for prefix in (f"${ticker}:", f"['{ticker}']:"):
                text = text.replace(prefix, "")
            _YF_ERRORS[ticker] = " ".join(text.split())
            continue
        df = raw.reset_index().rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).astype("datetime64[ns]")
        df["ticker_raw"] = ticker
        df = df[_COLUMNS].dropna()
        for col in [*_PRICE_COLS, "volume"]:
            df[col] = df[col].astype(float)
        frames.append(df)
    if not frames:
        empty = pd.DataFrame({c: pd.Series(dtype="float64") for c in _COLUMNS})
        return empty.astype({"date": "datetime64[ns]", "ticker_raw": "object"})
    out = pd.concat(frames, ignore_index=True).sort_values(["ticker_raw", "date"])
    out = out.reset_index(drop=True)
    PriceSchema.validate(out)
    return out


def sessions_covering(prices: pd.DataFrame, margin_days: int = 14) -> pd.DatetimeIndex:
    """NYSE sessions spanning the dates of ``prices`` (plus a margin), for :func:`daily_returns`."""
    if prices.empty:
        return pd.DatetimeIndex([], dtype="datetime64[ns]")
    margin = timedelta(days=margin_days)
    lo, hi = prices["date"].min(), prices["date"].max()
    return trading_sessions((lo - margin).date(), (hi + margin).date())


# More missed sessions than this between two rows starts a new listing segment.
SEGMENT_GAP_SESSIONS = 20


def daily_returns(prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-ticker log returns that only use the current and previous rows.

    ret_cc: log(adj_close_t / adj_close_{t-1}); ret_oc: log(close_t / open_t), intraday;
    ret_co: log(open_t / close_{t-1}), overnight. Open and close are rescaled by
    adj_close / close so splits and dividends do not distort ret_co. ret_oc and ret_co are NaN
    when the open is missing. First row per ticker is NaN.

    Gaps are never filled. ``gap_sessions`` is the number of NYSE sessions (from ``sessions``)
    strictly between the previous row's date and this row's date, per ticker (0 on the first
    row). ``ret_cc`` is still computed across a gap, but ``ret_cc_valid`` is False when
    ``gap_sessions > 0``, when either adj_close is missing, on the first row, and on a row with
    ``on_session`` False (dated on a non-session day; kept, not dropped). ``ret_co_valid`` applies
    the same rules to ``ret_co`` (so it is also False when the open is missing). Weekends and
    holidays are not gaps because they are not sessions.

    ``segment_id`` (0, 1, ... per ticker_raw) numbers listing segments: a new segment starts
    after more than :data:`SEGMENT_GAP_SESSIONS` missed sessions (a reused ticker or a long
    halt). Returns are never valid on a segment's first row.

    ``sessions`` must cover every date in ``prices`` (:func:`sessions_covering` builds one);
    otherwise ``ValueError``. Raises ``ValueError`` on a duplicate (ticker_raw, date). The output
    has the input's index and row order.
    """
    if prices.duplicated(["ticker_raw", "date"]).any():
        raise ValueError("duplicate (ticker_raw, date) rows in prices")
    sess = pd.DatetimeIndex(sessions).sort_values()
    if len(prices) and (
        len(sess) == 0 or prices["date"].min() < sess[0] or prices["date"].max() > sess[-1]
    ):
        raise ValueError("sessions do not cover the date range of prices")
    df = prices.reset_index(drop=True)
    df = df.loc[df.sort_values(["ticker_raw", "date"]).index]
    adj_open = df["open"] * (df["adj_close"] / df["close"])
    grouped = df.groupby("ticker_raw")
    prev_adj_close = grouped["adj_close"].shift(1)
    prev_date = grouped["date"].shift(1)
    first = prev_date.isna()
    between = sess.searchsorted(df["date"], side="left") - sess.searchsorted(
        prev_date.fillna(df["date"]), side="right"
    )
    out = df[["ticker_raw", "date"]].copy()
    out["ret_cc"] = np.log(df["adj_close"] / prev_adj_close)
    out["ret_oc"] = np.log(df["adj_close"] / adj_open)
    out["ret_co"] = np.log(adj_open / prev_adj_close)
    out["gap_sessions"] = np.where(first, 0, np.maximum(between, 0)).astype("int64")
    out["on_session"] = df["date"].isin(sess)
    seg_start = first | (out["gap_sessions"] > SEGMENT_GAP_SESSIONS)
    out["segment_id"] = seg_start.astype("int64").groupby(df["ticker_raw"]).cumsum() - 1
    clean = (out["gap_sessions"] == 0) & ~seg_start & out["on_session"]
    out["ret_cc_valid"] = clean & out["ret_cc"].notna()
    out["ret_co_valid"] = clean & out["ret_co"].notna()
    out = out.sort_index()  # back to input order (df had a fresh 0..n-1 index)
    out.index = prices.index
    return out


def gap_summary(
    prices: pd.DataFrame, sessions: pd.DatetimeIndex, start: date, end: date
) -> pd.DataFrame:
    """Per-ticker count of missing opens and missed sessions for rows dated in ``[start, end]``.

    Returns are computed over all of ``prices`` first, so the first window row's gap is measured
    against the row before the window. Columns: ``ticker, n_rows, n_open_nan, n_gaps`` (rows
    with ``gap_sessions > 0``), ``max_gap_sessions``, ``n_off_session`` (rows on a non-session
    day). ``prices`` needs a canonical ``ticker`` column (as :func:`nsa.data.loaders.load_prices`
    returns).
    """
    rets = daily_returns(prices, sessions)
    inside = (prices["date"] >= pd.Timestamp(start)) & (prices["date"] <= pd.Timestamp(end))
    w = pd.DataFrame(
        {
            "ticker": prices["ticker"],
            "open_nan": prices["open"].isna(),
            "gap": rets["gap_sessions"] > 0,
            "gap_sessions": rets["gap_sessions"],
            "off": ~rets["on_session"],
        }
    )[inside]
    out = w.groupby("ticker").agg(
        n_rows=("gap", "size"),
        n_open_nan=("open_nan", "sum"),
        n_gaps=("gap", "sum"),
        max_gap_sessions=("gap_sessions", "max"),
        n_off_session=("off", "sum"),
    )
    return out.astype("int64").reset_index()


def compare_sources(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker agreement of two price sources on overlapping dates (ret_cc based).

    Returns are computed within each source first, then compared on common dates where both are
    defined. ``n_overlap`` counts common dates; correlation and differences use days with returns.
    """
    ra = daily_returns(a, sessions_covering(a))[["ticker_raw", "date", "ret_cc"]]
    rb = daily_returns(b, sessions_covering(b))[["ticker_raw", "date", "ret_cc"]]
    m = ra.merge(rb, on=["ticker_raw", "date"], suffixes=("_a", "_b"))
    rows = []
    for ticker, g in m.groupby("ticker_raw"):
        valid = g.dropna(subset=["ret_cc_a", "ret_cc_b"])
        diff = (valid["ret_cc_a"] - valid["ret_cc_b"]).abs()
        corr = valid["ret_cc_a"].corr(valid["ret_cc_b"]) if len(valid) > 1 else np.nan
        rows.append(
            {
                "ticker_raw": ticker,
                "n_overlap": len(g),
                "return_corr": corr,
                "max_abs_ret_diff": diff.max() if len(diff) else np.nan,
                "n_days_abs_diff_gt_1pct": int((diff > 0.01).sum()),
            }
        )
    cols = ["ticker_raw", "n_overlap", "return_corr", "max_abs_ret_diff", "n_days_abs_diff_gt_1pct"]
    return pd.DataFrame(rows, columns=cols)


def invalidate_dates(rets: pd.DataFrame, dates: list[date]) -> pd.DataFrame:
    """Copy of ``rets`` (:func:`daily_returns` output) with ``ret_cc_valid`` and
    ``ret_co_valid`` False on every row dated on one of ``dates`` (all tickers)."""
    out = rets.copy()
    hit = out["date"].isin(pd.DatetimeIndex([pd.Timestamp(d) for d in dates]))
    out.loc[hit, ["ret_cc_valid", "ret_co_valid"]] = False
    return out


def splice_jump_counts(
    rets: pd.DataFrame,
    dates: list[date],
    sessions: pd.DatetimeIndex,
    threshold: float = 0.10,
) -> pd.DataFrame:
    """How many files jump by more than ``threshold`` (absolute log return) on each date of
    ``dates`` and on the session before it, among rows with a computable one-session return
    (``ret_cc`` not NaN, ``gap_sessions == 0``, ``on_session``; validity flags are ignored).

    Columns: ``splice_date, prev_session`` (ISO strings), ``n_returns, n_abs_gt_10pct,
    prev_n_returns, prev_n_abs_gt_10pct``.
    """
    sess = pd.DatetimeIndex(sessions).sort_values()
    ok = rets["ret_cc"].notna() & (rets["gap_sessions"] == 0) & rets["on_session"]
    r = rets[ok]

    def counts(day: pd.Timestamp) -> tuple[int, int]:
        x = r.loc[r["date"] == day, "ret_cc"]
        return len(x), int((x.abs() > threshold).sum())

    rows = []
    for d in dates:
        day = pd.Timestamp(d)
        i = sess.searchsorted(day, side="left")
        if i == 0:
            raise ValueError(f"no session before {d} in sessions")
        prev = sess[i - 1]
        n, big = counts(day)
        pn, pbig = counts(prev)
        rows.append(
            {
                "splice_date": day.date().isoformat(),
                "prev_session": prev.date().isoformat(),
                "n_returns": n,
                "n_abs_gt_10pct": big,
                "prev_n_returns": pn,
                "prev_n_abs_gt_10pct": pbig,
            }
        )
    return pd.DataFrame(rows)
