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

from nsa.data import prices as _prices
from nsa.data.prices import daily_returns, fetch_yfinance, sessions_covering

JUMP_COLUMNS = ["ticker", "date", "local_ret", "ref_ret", "diff", "likely_split_k"]
MISMATCH_COLUMNS = ["ticker", "n_compared", "n_flagged", "flag_rate"]
SPLIT_KS = range(2, 11)
SPLIT_TOL = 0.01
# A ticker whose flagged share of compared days exceeds this is a reference mismatch (Yahoo
# serves another company under the symbol): its flags are not applied.
MAX_FLAG_RATE = 0.05
# ... and it has at least this many flagged days (one genuine split in a short overlap is not a
# mismatch).
MIN_MISMATCH_FLAGS = 5


def yahoo_symbol(ticker: str, aliases: dict[str, str] | None = None) -> str:
    """Yahoo Finance symbol of a canonical ticker: its accepted alias (``yahoo_aliases`` in
    configs/ticker_map.yaml) if any, else the ticker with share classes as '-' (BRK.B -> BRK-B)."""
    if aliases and ticker in aliases:
        return aliases[ticker]
    return ticker.replace(".", "-")


def yahoo_symbols(tickers, aliases: dict[str, str] | None = None) -> dict[str, str]:
    """:func:`yahoo_symbol` of each in-scope canonical ticker, refusing ambiguous aliases.

    Raises ``ValueError`` when two in-scope tickers resolve to the same Yahoo symbol, or when an
    alias target equals another in-scope ticker's own symbol (its Yahoo bars would be read as
    the aliased company's). An alias target that only has a FNSPID file outside the scope
    (ABC -> COR, BK -> BNY, NLOK -> GEN) is allowed."""
    tickers = sorted(set(tickers))
    out = {t: yahoo_symbol(t, aliases) for t in tickers}
    problems = []
    by_symbol: dict[str, list[str]] = {}
    for t, sym in out.items():
        by_symbol.setdefault(sym, []).append(t)
    for sym, ts in sorted(by_symbol.items()):
        if len(ts) > 1:
            problems.append(f"{', '.join(ts)} -> {sym} (same Yahoo symbol)")
    own = {yahoo_symbol(t): t for t in tickers}
    for t in tickers:
        target = (aliases or {}).get(t)
        if target is not None and own.get(target, t) != t:
            problems.append(f"{t} -> {target} (the own symbol of in-scope {own[target]})")
    if problems:
        raise ValueError(
            "ambiguous yahoo_aliases in configs/ticker_map.yaml: " + "; ".join(problems)
        )
    return out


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
    m = _compared(local, reference)
    out = m[m["diff"].abs() > threshold].copy()
    out["likely_split_k"] = out["diff"].abs().map(_split_k).astype("float64")
    out = out.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    return out[JUMP_COLUMNS]


def _compared(local: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Days with a valid return in both sources: ticker, date, local_ret, ref_ret, diff."""
    m = _valid_returns(local).merge(
        _valid_returns(reference), on=["ticker_raw", "date"], suffixes=("_l", "_r")
    )
    m = m.rename(columns={"ticker_raw": "ticker", "ret_cc_l": "local_ret", "ret_cc_r": "ref_ret"})
    m["diff"] = m["local_ret"] - m["ref_ret"]
    return m


def compared_days(local: pd.DataFrame, reference: pd.DataFrame) -> pd.Series:
    """Number of days per ticker that :func:`jump_flags` compares (valid return in both)."""
    return _compared(local, reference).groupby("ticker").size().astype("int64")


def split_reference_mismatch(
    flags: pd.DataFrame,
    n_compared: pd.Series,
    max_rate: float = MAX_FLAG_RATE,
    min_flags: int = MIN_MISMATCH_FLAGS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate reference mismatches from genuine jump flags.

    A ticker whose flagged days exceed ``max_rate`` of its compared days (``n_compared``, from
    :func:`compared_days`), with at least ``min_flags`` flagged days, is compared against a
    different security (Yahoo reused or merged the symbol), so its flags say nothing about the
    local data. Returns ``(kept_flags, mismatch)``:
    the flags of the other tickers, and one row per mismatched ticker
    (:data:`MISMATCH_COLUMNS`, sorted by ticker).
    """
    n_flagged = flags.groupby("ticker").size()
    rate = (n_flagged / n_compared.reindex(n_flagged.index)).astype("float64")
    bad = sorted(rate[(rate > max_rate) & (n_flagged >= min_flags)].index)
    mismatch = pd.DataFrame(
        {
            "ticker": bad,
            "n_compared": [int(n_compared[t]) for t in bad],
            "n_flagged": [int(n_flagged[t]) for t in bad],
            "flag_rate": [float(rate[t]) for t in bad],
        },
        columns=MISMATCH_COLUMNS,
    )
    kept = flags[~flags["ticker"].isin(bad)].reset_index(drop=True)
    return kept, mismatch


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


def fetch_reference_slow(
    symbols: list[str],
    start: date,
    end: date,
    *,
    fetch: Callable[[list[str], date, date], pd.DataFrame] = fetch_yfinance,
    chunk_size: int = 25,
    pause: float = 2.0,
    slow_pause: float = 8.0,
    slow_retries: int = 1,
    sleep: Callable[[float], None] = time.sleep,
    explain: Callable[[str], str | None] | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """:func:`fetch_reference`, then a slow second pass for every symbol still without rows.

    The second pass asks one symbol at a time, waiting ``slow_pause * 2**i`` seconds before
    attempt ``i`` (``slow_retries + 1`` attempts), because yfinance answers throttled requests
    with an empty frame ("Data doesn't exist for startDate") that looks like a missing symbol.
    Returns the prices and, for each symbol that never returned rows, its reason:
    ``"error: <exception>"`` when the last attempt raised, else ``"empty: <text>"`` with
    yfinance's error text (``explain``, default :func:`nsa.data.prices.yfinance_error`).
    """
    explain = explain or _prices.yfinance_error
    got, _ = fetch_reference(
        symbols, start, end, fetch=fetch, chunk_size=chunk_size, pause=pause, sleep=sleep
    )
    frames = [got] if len(got) else []
    have = set(got["ticker_raw"])
    reasons: dict[str, str] = {}
    for sym in [s for s in symbols if s not in have]:
        reason = "empty: no rows"
        for i in range(slow_retries + 1):
            sleep(slow_pause * (2**i))
            try:
                out = fetch([sym], start, end)
            except Exception as exc:  # noqa: BLE001 - recorded as the reason, never raised
                reason = f"error: {type(exc).__name__}: {exc}"
                continue
            out = out[out["ticker_raw"] == sym]
            if len(out):
                frames.append(out)
                reason = None
                break
            reason = f"empty: {explain(sym) or 'no rows'}"
        if reason is not None:
            reasons[sym] = " ".join(reason.split())  # one line in CSV artifacts
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out = out.drop_duplicates(["ticker_raw", "date"]).reset_index(drop=True)
    else:
        out = got
    return out, reasons


# --------------------------------------------------------------------------------------------
# Yahoo symbol aliases (evidence-based)
# --------------------------------------------------------------------------------------------

ALIAS_COLUMNS = [
    "ticker",
    "yahoo_symbol",
    "n_overlap",
    "corr",
    "share_within_1pct",
    "n_outliers",
    "corr_robust",
    "first",
    "last",
    "accepted",
    "note",
]
ALIAS_MIN_DAYS = 60
ALIAS_MIN_CORR = 0.99
ALIAS_CLOSE_DIFF = 0.01  # |FNSPID ret - Yahoo ret| counted as "the same return"
ALIAS_MIN_CLOSE_SHARE = 0.95  # share of common days that must be that close
ALIAS_OUTLIER_DIFF = 0.10  # days beyond this are vendor bad prints, left out of corr_robust
# Candidate later symbols for companies Yahoo no longer serves under the FNSPID symbol (renames
# seen in the Task 5b run). Candidates only: an alias is accepted solely on return evidence
# (:func:`alias_evidence`), never from this list.
ALIAS_CANDIDATES: dict[str, list[str]] = {
    "ABC": ["COR"],
    "ADS": ["BFH"],
    "ANTM": ["ELV"],
    "BK": ["BNY"],
    "BLL": ["BALL"],
    "CDAY": ["DAY"],
    "COG": ["CTRA"],
    "CTL": ["LUMN"],
    "DISCA": ["WBD"],
    "DISCK": ["WBD"],
    "FBHS": ["FBIN"],
    "FLT": ["CPAY"],
    "GPS": ["GAP"],
    "HFC": ["DINO"],
    "LB": ["BBWI"],
    "MMC": ["MRSH"],
    "MYL": ["VTRS"],
    "NLOK": ["GEN"],
    "PEAK": ["DOC"],
    "RE": ["EG"],
    "WYND": ["TNL"],
}


def alias_evidence(
    local: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    exclude_dates: list[date] | None = None,
    min_days: int = ALIAS_MIN_DAYS,
    min_corr: float = ALIAS_MIN_CORR,
    close_diff: float = ALIAS_CLOSE_DIFF,
    min_close_share: float = ALIAS_MIN_CLOSE_SHARE,
    outlier_diff: float = ALIAS_OUTLIER_DIFF,
) -> dict:
    """Return evidence that ``reference`` (Yahoo bars of a candidate symbol) is the same
    security as ``local`` (FNSPID prices of one ticker); both frames carry the same
    ``ticker_raw`` label.

    Close-to-close returns valid in both sources are compared, minus ``exclude_dates`` (vendor
    splices). The rule is robust to a few vendor bad prints (PEAK -> DOC: two FNSPID outlier
    days pull the plain correlation under 0.99 although the fit is 0.99998 without them).
    ``accepted`` is True only when all three hold:

    - at least ``min_days`` common days (``n_overlap``);
    - a share of at least ``min_close_share`` of them with ``|diff| <= close_diff``
      (``share_within_1pct``);
    - a Pearson correlation above ``min_corr`` on the days with ``|diff| <= outlier_diff``
      (``corr_robust``; ``n_outliers`` counts the days left out).

    A reused symbol (another company) is rejected by ``corr_robust``: a correlated
    low-volatility peer can pass the share test (96% within 1% at sd 0.8%, rho 0.8) but never
    reaches 0.99. A sibling share class of the same issuer (GOOGL/GOOG: 0.996) would pass;
    that is the same economic entity, so it is accepted on purpose.
    The plain ``corr`` on all common days is kept for transparency. Returns a dict with
    :data:`ALIAS_COLUMNS` keys except ``ticker``/``yahoo_symbol``/``note``.
    """
    m = _compared(local, reference) if len(reference) else pd.DataFrame(columns=["date"])
    if exclude_dates:
        m = m[~m["date"].isin(pd.DatetimeIndex([pd.Timestamp(d) for d in exclude_dates]))]
    n = len(m)
    nan = float("nan")
    corr = float(m["local_ret"].corr(m["ref_ret"])) if n > 1 else nan
    abs_diff = m["diff"].abs() if n else pd.Series(dtype="float64")
    share = float((abs_diff <= close_diff).mean()) if n else nan
    kept = m[abs_diff <= outlier_diff] if n else m
    corr_robust = float(kept["local_ret"].corr(kept["ref_ret"])) if len(kept) > 1 else nan
    return {
        "n_overlap": n,
        "corr": corr,
        "share_within_1pct": share,
        "n_outliers": int(n - len(kept)),
        "corr_robust": corr_robust,
        "first": m["date"].min().date().isoformat() if n else None,
        "last": m["date"].max().date().isoformat() if n else None,
        "accepted": bool(n >= min_days and share >= min_close_share and corr_robust > min_corr),
    }


def alias_yaml(rows: pd.DataFrame, run_date: date) -> str:
    """``yahoo_aliases`` YAML entries for the accepted rows of :func:`alias_evidence` results,
    each preceded by its evidence as a comment."""
    lines = []
    for r in rows[rows["accepted"]].itertuples(index=False):
        lines.append(
            f"  # corr {r.corr:.4f} (robust {r.corr_robust:.4f}, {r.n_outliers} outliers), "
            f"{r.share_within_1pct:.1%} within 1% on {r.n_overlap} days {r.first}..{r.last} "
            f"(nsa data yahoo-aliases --propose, {run_date.isoformat()})"
        )
        lines.append(f"  {r.ticker}: {r.yahoo_symbol}")
    return "\n".join(lines)
