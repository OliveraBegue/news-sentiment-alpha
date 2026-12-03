"""Extension of truncated FNSPID price files with a pinned Yahoo snapshot.

Many FNSPID price files stop in mid-2020 although the company was still listed. For every
development-period S&P 500 member (plus FAANG) whose FNSPID file ends before the last
pre-holdout day while its membership (or the FAANG condition) continues past that end, Yahoo
daily bars (``auto_adjust=False``) are fetched from the FNSPID last day (kept only to compare
levels) through the day before the holdout, never later. Each symbol's raw bars are pinned as
``data/raw/yahoo/<snapshot date>/<SYMBOL>.parquet`` with their sha256 in ``MANIFEST.json``; a
later run reuses the latest pinned snapshot whose sha still matches, without the network.

The rows strictly after the FNSPID last day are written to ``data/processed/prices_ext/<stem>``
(``ticker_raw`` = the FNSPID file stem); :func:`nsa.data.loaders.load_prices` appends them with
``source = "yahoo"``. Yahoo's adjustment basis differs from FNSPID's, so price levels are not
comparable across the join and the join day's returns are invalid.
"""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nsa.artifacts import write_artifact
from nsa.config import Settings
from nsa.data import download as dl
from nsa.data.calendar import trading_sessions
from nsa.data.jumps import fetch_reference_slow, yahoo_symbol, yahoo_symbols
from nsa.data.loaders import (
    constituents_path,
    load_prices,
    price_files,
    prices_dir,
    prices_ext_dir,
    ticker_map,
)
from nsa.data.schemas import PriceSchema
from nsa.data.universe import FAANG, load_constituents
from nsa.validation.holdout import HoldoutGuard, guard_from_settings

TRUNCATED_COLUMNS = [
    "ticker",
    "ticker_raw",
    "fnspid_last_date",
    "membership_end",
    "needs_extension",
]
EXTENSION_COLUMNS = [
    "ticker",
    "ticker_raw",
    "yahoo_symbol",
    "fnspid_last_date",
    "membership_end",
    "status",
    "detail",
    "snapshot",
    "join_date",
    "last_added",
    "n_rows_added",
    "overlap_date",
    "close_ratio",
    "adj_close_ratio",
]
# Per-ticker outcomes in results/price_extension.csv.
EXTENDED = "extended"
MISSING_ON_YAHOO = "missing_on_yahoo"
FETCH_FAILED = "fetch_failed"
NO_NEW_ROWS = "no_new_rows"
NOT_NEEDED = "not_needed"  # truncated, but the membership ended before the file did
_PRICE_COLUMNS = list(PriceSchema.columns)


def extension_end(settings: Settings) -> date:
    """Last day an extension may reach: the day before the holdout starts."""
    return settings.dates.holdout_start - timedelta(days=1)


def find_truncated(settings: Settings, guard: HoldoutGuard | None = None) -> pd.DataFrame:
    """Price files of development members (plus FAANG) that stop before :func:`extension_end`.

    Candidates are canonical tickers that were S&P 500 members on some NYSE session in
    ``[dev_start, extension_end]`` (constituents file), plus FAANG, and have an FNSPID price
    file. ``fnspid_last_date`` is the last pre-holdout FNSPID row (extensions ignored);
    ``membership_end`` is the last member session in that window (``extension_end`` for FAANG).
    Only tickers whose ``fnspid_last_date`` is before ``extension_end`` are returned;
    ``needs_extension`` is True when ``membership_end`` is after ``fnspid_last_date``.
    Columns: :data:`TRUNCATED_COLUMNS`, sorted by ticker; dates as ``datetime64[ns]``.
    """
    from nsa.data.coverage import membership_panel  # coverage imports loaders

    guard = guard or guard_from_settings(settings)
    end = pd.Timestamp(extension_end(settings))
    tmap = ticker_map(settings)
    path = constituents_path(settings)
    if not path.is_file():
        raise FileNotFoundError(f"missing constituents file: {path}")
    sessions = trading_sessions(settings.dates.dev_start, end.date())
    members = membership_panel(load_constituents(path), sessions, tmap)
    membership_end = members.groupby("ticker")["session"].max()
    for t in FAANG:
        membership_end[tmap.canonical(t, date.min)] = end
    priced = {tmap.canonical(s, date.min) for s in price_files(prices_dir(settings))}
    candidates = sorted(set(membership_end.index) & priced)
    px = load_prices(candidates, settings, guard, truncate=True, include_extensions=False)
    last = px.loc[px.groupby("ticker")["date"].idxmax(), ["ticker", "ticker_raw", "date"]]
    out = last.rename(columns={"date": "fnspid_last_date"})
    out = out[out["fnspid_last_date"] < end].copy()
    out["membership_end"] = out["ticker"].map(membership_end).astype("datetime64[ns]")
    out["needs_extension"] = out["membership_end"] > out["fnspid_last_date"]
    return out[TRUNCATED_COLUMNS].sort_values("ticker").reset_index(drop=True)


@dataclass
class ExtendReport:
    n_candidates: int
    n_extended: int
    missing_on_yahoo: list[str]
    fetch_failed: list[str]
    n_rows_added: int
    per_ticker: pd.DataFrame = field(repr=False)
    # Symbols re-downloaded with a sha256 different from the committed results/raw_manifest.json.
    sha_changed: list[str] = field(default_factory=list)

    @property
    def n_missing_on_yahoo(self) -> int:
        return len(self.missing_on_yahoo)


def _committed_shas(path) -> dict[str, tuple[str, str]]:
    """Symbol -> (revision, sha256) of the latest Yahoo snapshot in a public manifest."""
    if not path.is_file():
        return {}
    out: dict[str, tuple[str, str]] = {}
    for e in json.loads(path.read_text(encoding="utf-8")):
        parts = e["file"].split("/")
        if e.get("source") != dl.YAHOO_SOURCE or len(parts) != 3 or parts[0] != dl.YAHOO_DIR:
            continue
        sym = parts[2].removesuffix(".parquet")
        if sym not in out or e["revision"] > out[sym][0]:
            out[sym] = (e["revision"], e["sha256"])
    return out


def _next_session(day: pd.Timestamp) -> pd.Timestamp:
    sess = trading_sessions(day.date(), (day + pd.Timedelta(days=14)).date())
    return sess[sess > day][0]


def _iso(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).date().isoformat()


def _with_mismatch_note(per: pd.DataFrame, results: Path) -> pd.Series:
    """``detail`` of ``per`` with ``reference_mismatch: flags rate X%`` for the tickers listed
    in ``results/jump_reference_mismatch.csv`` (Yahoo served another security on their
    jump-check days): they are still extended, but that Yahoo data deserves a second look."""
    path = results / "jump_reference_mismatch.csv"
    detail = per["detail"].astype("object")
    if not path.is_file():
        return detail
    rate = pd.read_csv(path, comment="#").set_index("ticker")["flag_rate"]
    for i, t in per["ticker"].items():
        if t in rate.index:
            note = f"reference_mismatch: flags rate {rate[t]:.1%}"
            old = detail[i]
            detail[i] = note if old is None or pd.isna(old) else f"{old}; {note}"
    return detail


def extend_prices(
    truncated: pd.DataFrame,
    settings: Settings,
    guard: HoldoutGuard | None = None,
    *,
    snapshot: date | None = None,
    fetch: Callable[[list[str], date, date], pd.DataFrame] | None = None,
    chunk_size: int = 25,
    pause: float = 2.0,
    slow_pause: float = 8.0,
    sleep: Callable[[float], None] = time.sleep,
) -> ExtendReport:
    """Extend every ``needs_extension`` row of ``truncated`` (:func:`find_truncated`) with Yahoo.

    The Yahoo symbol is the canonical ticker or its accepted ``yahoo_aliases`` entry. A pinned
    snapshot is reused when one matches its manifest sha256 and starts no later than the session
    after ``fnspid_last_date``; otherwise the symbol is fetched (``fetch``, default
    :func:`nsa.data.prices.fetch_yfinance`, through :func:`nsa.data.jumps.fetch_reference_slow`:
    a slow one-symbol second pass for empty answers) from ``fnspid_last_date`` to
    :func:`extension_end` and pinned under ``snapshot`` (default: today). A re-download whose
    sha256 differs from the symbol's latest entry in the committed ``results/raw_manifest.json``
    emits a warning naming the cause (the pinned snapshot started too late, or Yahoo revised its
    history) and is listed in ``sha_changed``. Rows after ``extension_end`` are dropped
    before anything is saved, and the extension passes ``guard.check``.

    Writes ``data/processed/prices_ext/<stem>.parquet`` per extended file (stale files there are
    removed), the snapshots and MANIFEST entries, ``results/raw_manifest.json`` and the
    artifact ``results/price_extension.csv`` (:data:`EXTENSION_COLUMNS`; ``close_ratio`` and
    ``adj_close_ratio`` are Yahoo / FNSPID on ``overlap_date``, the FNSPID last day, when Yahoo
    has it). Truncated files that did not need extending are listed with status
    ``not_needed``; ``detail`` holds the reason a symbol returned nothing, and
    ``reference_mismatch: flags rate X%`` for a ticker listed in
    ``results/jump_reference_mismatch.csv`` (still extended).
    """
    if fetch is None:
        from nsa.data import prices as prices_mod

        fetch = prices_mod.fetch_yfinance  # looked up at call time (tests patch it)
    guard = guard or guard_from_settings(settings)
    snapshot = snapshot or date.today()
    end = extension_end(settings)
    raw = settings.paths.raw
    todo = truncated[truncated["needs_extension"]].reset_index(drop=True)
    aliases = ticker_map(settings).yahoo_aliases
    symbol = yahoo_symbols(todo["ticker"], aliases)  # raises on an ambiguous alias
    committed = _committed_shas(settings.paths.results / "raw_manifest.json")

    # 1. Pinned snapshots: reuse, else fetch (grouped by start day) and pin.
    snaps: dict[str, tuple[pd.DataFrame, date]] = {}
    too_late: dict[str, str] = {}  # ticker -> why its valid pinned snapshot is not reused
    need: dict[pd.Timestamp, list[str]] = {}
    for row in todo.itertuples(index=False):
        found = dl.load_yahoo_snapshot(raw, symbol[row.ticker])
        last = pd.Timestamp(row.fnspid_last_date)
        if found is not None and found[0]["date"].min() <= _next_session(last):
            snaps[row.ticker] = found
        else:
            need.setdefault(last, []).append(row.ticker)
            if found is not None:
                too_late[row.ticker] = (
                    f"the pinned snapshot {found[1].isoformat()} starts too late (first bar "
                    f"{_iso(found[0]['date'].min())}, needed by {_iso(_next_session(last))})"
                )
    reasons: dict[str, str] = {}
    sha_changed: list[str] = []
    for start, tickers in sorted(need.items()):
        syms = [symbol[t] for t in tickers]
        got, why = fetch_reference_slow(
            syms,
            start.date(),
            end,
            fetch=fetch,
            chunk_size=chunk_size,
            pause=pause,
            slow_pause=slow_pause,
            sleep=sleep,
        )
        reasons.update({t: why[symbol[t]] for t in tickers if symbol[t] in why})
        got = got[got["date"] <= pd.Timestamp(end)]
        for t in tickers:
            bars = got[got["ticker_raw"] == symbol[t]]
            if len(bars):
                bars = guard.check(bars.reset_index(drop=True))
                path = dl.save_yahoo_snapshot(raw, symbol[t], bars, snapshot)
                old = committed.get(symbol[t])
                if old is not None and old[1] != dl.sha256_file(path):
                    sha_changed.append(t)
                    if t in too_late:  # a longer window: a different file is expected
                        why = f"re-downloaded because {too_late[t]}"
                    else:
                        why = "re-downloaded: Yahoo revised its history (or the alias changed)"
                    warnings.warn(
                        f"Yahoo snapshot of {symbol[t]} {why}; its sha256 differs from the "
                        f"committed results/raw_manifest.json (revision {old[0]})",
                        stacklevel=2,
                    )
                snaps[t] = (bars, snapshot)

    # 2. Processed extensions, FNSPID levels on the last day for the join diagnostic.
    fnspid = load_prices(
        list(todo["ticker"]), settings, guard, truncate=True, include_extensions=False
    )
    out_dir = prices_ext_dir(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, written = [], set()
    for row in todo.itertuples(index=False):
        rec = {
            "ticker": row.ticker,
            "ticker_raw": row.ticker_raw,
            "yahoo_symbol": symbol[row.ticker],
            "fnspid_last_date": _iso(row.fnspid_last_date),
            "membership_end": _iso(row.membership_end),
            "status": MISSING_ON_YAHOO,
            "detail": reasons.get(row.ticker),
            "snapshot": None,
            "join_date": None,
            "last_added": None,
            "n_rows_added": 0,
            "overlap_date": None,
            "close_ratio": np.nan,
            "adj_close_ratio": np.nan,
        }
        if (rec["detail"] or "").startswith("error"):
            rec["status"] = FETCH_FAILED
        if row.ticker in snaps:
            bars, snap_date = snaps[row.ticker]
            rec["snapshot"] = snap_date.isoformat()
            last = pd.Timestamp(row.fnspid_last_date)
            ours = fnspid[(fnspid["ticker_raw"] == row.ticker_raw) & (fnspid["date"] == last)]
            theirs = bars[bars["date"] == last]
            if len(ours) and len(theirs):
                rec["overlap_date"] = _iso(last)
                for col in ["close", "adj_close"]:
                    ratio = theirs[col].iloc[0] / ours[col].iloc[0]
                    rec[f"{col}_ratio"] = float(ratio)
            add = bars[(bars["date"] > last) & (bars["date"] <= pd.Timestamp(end))]
            add = guard.check(add[_PRICE_COLUMNS].assign(ticker_raw=row.ticker_raw))
            add = add.sort_values("date").reset_index(drop=True)
            if len(add):
                PriceSchema.validate(add)
                add.to_parquet(out_dir / f"{row.ticker_raw}.parquet", index=False)
                written.add(row.ticker_raw)
                rec.update(
                    status=EXTENDED,
                    join_date=_iso(add["date"].iloc[0]),
                    last_added=_iso(add["date"].iloc[-1]),
                    n_rows_added=len(add),
                )
            else:
                rec["status"] = NO_NEW_ROWS
        rows.append(rec)
    for stale in price_files(out_dir):
        if stale not in written:
            (out_dir / f"{stale}.parquet").unlink()

    for row in truncated[~truncated["needs_extension"]].itertuples(index=False):
        rows.append(
            {
                "ticker": row.ticker,
                "ticker_raw": row.ticker_raw,
                "yahoo_symbol": yahoo_symbol(row.ticker, aliases),
                "fnspid_last_date": _iso(row.fnspid_last_date),
                "membership_end": _iso(row.membership_end),
                "status": NOT_NEEDED,
                "n_rows_added": 0,
            }
        )
    per = pd.DataFrame(rows, columns=EXTENSION_COLUMNS).sort_values("ticker", kind="stable")
    per["detail"] = _with_mismatch_note(per, settings.paths.results)
    per = per.reset_index(drop=True)
    per["n_rows_added"] = per["n_rows_added"].astype("int64")
    dl.write_public_manifest(raw, settings.paths.results / "raw_manifest.json")
    write_artifact(per, settings.paths.results / "price_extension.csv", settings)
    return ExtendReport(
        n_candidates=len(todo),
        n_extended=int((per["status"] == EXTENDED).sum()),
        missing_on_yahoo=sorted(per.loc[per["status"] == MISSING_ON_YAHOO, "ticker"]),
        fetch_failed=sorted(per.loc[per["status"] == FETCH_FAILED, "ticker"]),
        n_rows_added=int(per["n_rows_added"].sum()),
        per_ticker=per,
        sha_changed=sorted(sha_changed),
    )
