"""Daily price ingestion (FNSPID), cross-source comparison and leak-free daily returns.

Storage layout: one Parquet file per ticker, ``<out_dir>/<TICKER>.parquet``, sorted ascending by
date. Chosen over initial-letter partitions because downstream code reads per-ticker series.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from nsa.data.schemas import PriceSchema

_PRICE_COLS = ["open", "high", "low", "close", "adj_close"]
_RENAME = {"adj close": "adj_close"}
_COLUMNS = ["date", "ticker_raw", *_PRICE_COLS, "volume"]


@dataclass
class PriceIngestReport:
    """Row accounting. Each rejected row is counted under exactly one reason, in this order:
    unparseable date or duplicate date (detected on parsed dates, before any NaN filter), then
    NaN values, then non-positive price.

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
    rows_rejected_nonpositive: int = 0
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


def _clean_one(raw: pd.DataFrame, ticker: str, report: PriceIngestReport) -> pd.DataFrame:
    """Validate and clean one ticker's raw CSV frame, updating the report counters."""
    report.rows_read += len(raw)
    df = pd.DataFrame({"date": pd.to_datetime(raw["date"], errors="coerce", format="%Y-%m-%d")})
    for col in [*_PRICE_COLS, "volume"]:
        df[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)
    # Duplicates are detected on parsed dates before the NaN filter: a duplicated date is
    # ambiguous, so every one of its rows is dropped even if only one has valid values.
    dup_mask = df["date"].notna() & df.duplicated("date", keep=False)
    report.rows_rejected_duplicate_date += int(dup_mask.sum())
    df = df[~dup_mask]
    nan_mask = df.isna().any(axis=1)
    report.rows_rejected_nan += int(nan_mask.sum())
    df = df[~nan_mask]
    bad = (df[_PRICE_COLS] <= 0).any(axis=1) | (df["volume"] < 0)
    report.rows_rejected_nonpositive += int(bad.sum())
    df = df[~bad]
    df = df.sort_values("date").reset_index(drop=True)
    df.insert(1, "ticker_raw", ticker)
    df["date"] = df["date"].astype("datetime64[ns]")
    return df[_COLUMNS]


def ingest_fnspid_prices(zip_path: Path, out_dir: Path) -> PriceIngestReport:
    """Read the FNSPID price ZIP member by member (no extraction) into per-ticker Parquet."""
    report = PriceIngestReport()
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if not _is_csv_member(info):
                report.members_ignored += 1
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
                    report.files_skipped += 1
                    report.skipped_files.append(f"{info.filename}: unreadable ({exc})")
                    continue
            raw = raw.rename(columns=_RENAME)
            missing = {"date", *_PRICE_COLS, "volume"} - set(raw.columns)
            if missing:
                report.files_skipped += 1
                report.skipped_files.append(f"{info.filename}: missing columns {sorted(missing)}")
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


def fetch_yfinance(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    """Download daily bars from yfinance with ``auto_adjust=False``; ``end`` is inclusive."""
    import yfinance as yf

    frames = []
    for ticker in tickers:
        raw = yf.download(
            ticker,
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=False,
            progress=False,
            multi_level_index=False,
        )
        if raw is None or raw.empty:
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


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker log returns that only use the current and previous rows.

    ret_cc: log(adj_close_t / adj_close_{t-1}); ret_oc: log(close_t / open_t), intraday;
    ret_co: log(open_t / close_{t-1}), overnight. Open and close are rescaled by
    adj_close / close so splits and dividends do not distort ret_co. First row per ticker is NaN.
    """
    df = prices.sort_values(["ticker_raw", "date"]).reset_index(drop=True)
    adj_open = df["open"] * (df["adj_close"] / df["close"])
    prev_adj_close = df.groupby("ticker_raw")["adj_close"].shift(1)
    out = df[["ticker_raw", "date"]].copy()
    out["ret_cc"] = np.log(df["adj_close"] / prev_adj_close)
    out["ret_oc"] = np.log(df["adj_close"] / adj_open)
    out["ret_co"] = np.log(adj_open / prev_adj_close)
    return out


def compare_sources(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker agreement of two price sources on overlapping dates (ret_cc based).

    Returns are computed within each source first, then compared on common dates where both are
    defined. ``n_overlap`` counts common dates; correlation and differences use days with returns.
    """
    ra = daily_returns(a)[["ticker_raw", "date", "ret_cc"]]
    rb = daily_returns(b)[["ticker_raw", "date", "ret_cc"]]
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
