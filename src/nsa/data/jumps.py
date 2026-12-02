"""Split and jump consistency check of local (FNSPID) prices against a reference (Yahoo).

Both sources are turned into close-to-close log returns within each source
(:func:`nsa.data.prices.daily_returns`) and compared on days where both returns are valid. A day
is flagged when the returns differ by more than ``threshold`` (log points). When the absolute
difference is within 0.01 of ``ln k`` for an integer k in 2..10 the day is a likely unadjusted
k-for-1 split (or reverse split) and ``likely_split_k`` is k; otherwise NaN.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd

from nsa.data.prices import daily_returns, fetch_yfinance, sessions_covering

JUMP_COLUMNS = ["ticker", "date", "local_ret", "ref_ret", "diff", "likely_split_k"]
SPLIT_KS = range(2, 11)
SPLIT_TOL = 0.01


def yahoo_symbol(ticker: str) -> str:
    """Yahoo Finance symbol of a canonical ticker (share classes use '-': BRK.B -> BRK-B)."""
    return ticker.replace(".", "-")


def _valid_returns(prices: pd.DataFrame) -> pd.DataFrame:
    r = daily_returns(prices, sessions_covering(prices))
    return r.loc[r["ret_cc_valid"], ["ticker_raw", "date", "ret_cc"]]


def _split_k(abs_diff: float) -> float:
    for k in SPLIT_KS:
        if abs(abs_diff - np.log(k)) < SPLIT_TOL:
            return float(k)
    return np.nan


def jump_flags(
    local: pd.DataFrame, reference: pd.DataFrame, threshold: float = 0.01
) -> pd.DataFrame:
    """Days where local and reference close-to-close returns differ by more than ``threshold``.

    ``local`` and ``reference`` are price frames (``PriceSchema`` columns) whose ``ticker_raw``
    holds the same label for the same security in both. ``diff`` is ``local_ret - ref_ret``.
    Only days with a valid return in both sources are compared. Columns: :data:`JUMP_COLUMNS`,
    sorted by ticker and date.
    """
    m = _valid_returns(local).merge(
        _valid_returns(reference), on=["ticker_raw", "date"], suffixes=("_l", "_r")
    )
    m = m.rename(columns={"ticker_raw": "ticker", "ret_cc_l": "local_ret", "ret_cc_r": "ref_ret"})
    m["diff"] = m["local_ret"] - m["ref_ret"]
    out = m[m["diff"].abs() > threshold].copy()
    out["likely_split_k"] = out["diff"].abs().map(_split_k).astype("float64")
    out = out.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    return out[JUMP_COLUMNS]


def missing_on_reference(local: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """Labels present in ``local`` with no row in ``reference``, sorted."""
    return sorted(set(local["ticker_raw"]) - set(reference["ticker_raw"]))


def fetch_reference(
    symbols: list[str],
    start: date,
    end: date,
    *,
    fetch: Callable[[list[str], date, date], pd.DataFrame] = fetch_yfinance,
    chunk_size: int = 25,
    retries: int = 3,
    pause: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch reference prices in chunks, politely.

    Each chunk is retried up to ``retries`` times with a growing pause when ``fetch`` raises;
    a chunk that keeps failing is retried one symbol at a time. Chunks are separated by
    ``pause`` seconds. Symbols that come back empty are asked once more,
    one at a time (a throttled request can look like a missing symbol). Returns the prices and
    the symbols whose request kept failing (sorted); symbols simply absent from the reference
    are neither in the prices nor in that list.
    """
    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    def attempt(chunk: list[str]) -> None:
        for i in range(retries + 1):
            try:
                frames.append(fetch(chunk, start, end))
                return
            except Exception:  # noqa: BLE001 - any transport error: back off and retry
                if i == retries:
                    break
                sleep(pause * (2**i))
        if len(chunk) == 1:
            failed.extend(chunk)
            return
        for s in chunk:  # one bad symbol must not fail the whole chunk
            sleep(pause)
            attempt([s])

    for n, i in enumerate(range(0, len(symbols), chunk_size)):
        if n:
            sleep(pause)
        attempt(list(symbols[i : i + chunk_size]))
    got = {t for f in frames for t in f["ticker_raw"].unique()}
    for s in [s for s in symbols if s not in got and s not in failed]:
        sleep(pause)
        attempt([s])
    frames = [f for f in frames if len(f)]
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out = out.drop_duplicates(["ticker_raw", "date"]).reset_index(drop=True)
    else:
        out = fetch_yfinance([], start, end)  # the empty frame with the price columns
    return out, sorted(set(failed))
