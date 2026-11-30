"""Point-in-time S&P 500 constituents and canonical ticker mapping.

The constituents CSV has one row per change date; each row is the full membership snapshot that
holds until the next row. Tickers are joined across news, prices and constituents through a
canonical id: renamed companies resolve to their MOST RECENT symbol (FB -> META) on every date, so
one company has one id over time, and share-class separators are normalised to a dot (BRK-B ->
BRK.B).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

DEFAULT_TICKER_MAP = Path(__file__).resolve().parents[3] / "configs" / "ticker_map.yaml"
UNMATCHED_COLUMNS = [
    "ticker",
    "in_constituents",
    "in_prices",
    "in_news",
    "n_news",
    "first_member_date",
    "last_member_date",
]


def load_constituents(csv_path: Path) -> pd.DataFrame:
    """Load the constituents CSV into long format ``(date, ticker_raw)``.

    Raises ``ValueError`` on any malformed row (wrong column count, unparseable or duplicate
    date, empty snapshot, empty ticker). Tickers are de-duplicated within a snapshot.
    """
    records: list[tuple[pd.Timestamp, str]] = []
    seen_dates: set[pd.Timestamp] = set()
    with Path(csv_path).open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header != ["date", "tickers"]:
            raise ValueError(f"{csv_path}: expected header ['date', 'tickers'], got {header}")
        for row in reader:
            line = reader.line_num
            if len(row) != 2:
                raise ValueError(f"{csv_path}:{line}: expected 2 columns, got {len(row)}")
            try:
                snap_date = pd.Timestamp(date.fromisoformat(row[0].strip()))
            except ValueError as exc:
                raise ValueError(f"{csv_path}:{line}: bad date {row[0]!r}") from exc
            if snap_date in seen_dates:
                raise ValueError(f"{csv_path}:{line}: duplicate snapshot date {row[0]!r}")
            seen_dates.add(snap_date)
            tickers = [t.strip() for t in row[1].split(",")]
            if any(not t for t in tickers):
                raise ValueError(f"{csv_path}:{line}: empty snapshot or empty ticker")
            records.extend((snap_date, t) for t in dict.fromkeys(tickers))
    if not records:
        raise ValueError(f"{csv_path}: no snapshots")
    out = pd.DataFrame(records, columns=["date", "ticker_raw"])
    return out.sort_values(["date", "ticker_raw"], kind="stable").reset_index(drop=True)


def members_on(constituents: pd.DataFrame, d: date) -> set[str]:
    """Members on ``d``: the snapshot with the latest date <= ``d``."""
    ts = pd.Timestamp(d)
    snapshots = constituents["date"]
    if ts < snapshots.min():
        raise ValueError(f"{d} is before the first snapshot ({snapshots.min().date()})")
    snap = snapshots[snapshots <= ts].max()
    return set(constituents.loc[snapshots == snap, "ticker_raw"])


@dataclass(frozen=True)
class TickerMap:
    """Rename chains plus share-class separator normalisation.

    ``renames`` maps OLD -> NEW. The ``since`` dates are documentation and validation only: the
    canonical id of a renamed company is its latest symbol on every date.
    Class normalisation applies to a single trailing class letter only (BRK-B, BF/B, BRK_B),
    so symbols such as ``ABC-WT`` pass through unchanged.
    """

    renames: dict[str, str]
    since: dict[str, date]
    class_separator: str
    class_variants: tuple[str, ...]

    @classmethod
    def from_yaml(cls, path: Path) -> TickerMap:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(raw) - {"renames", "share_class_separator"}
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        rule = raw.get("share_class_separator") or {}
        sep = rule.get("canonical", ".")
        variants = tuple(rule.get("variants", ["-", "/", "_"]))
        renames: dict[str, str] = {}
        since: dict[str, date] = {}
        for entry in raw.get("renames") or []:
            if set(entry) != {"from", "to", "since"}:
                raise ValueError(f"{path}: rename needs exactly from/to/since, got {entry}")
            old, new = str(entry["from"]), str(entry["to"])
            if old == new:
                raise ValueError(f"{path}: rename {old} -> {new} is a no-op")
            if old in renames:
                raise ValueError(f"{path}: {old} appears more than once in renames")
            if not isinstance(entry["since"], date):
                raise ValueError(f"{path}: 'since' for {old} must be a YYYY-MM-DD date")
            renames[old] = new
            since[old] = entry["since"]
        tmap = cls(renames, since, sep, variants)
        for old in renames:  # detect cycles eagerly
            tmap._resolve(old)
        return tmap

    def _resolve(self, ticker: str) -> str:
        seen = {ticker}
        while ticker in self.renames:
            ticker = self.renames[ticker]
            if ticker in seen:
                raise ValueError(f"rename cycle involving {ticker}")
            seen.add(ticker)
        return ticker

    def _normalise_class(self, ticker: str) -> str:
        if not self.class_variants:
            return ticker
        seps = "|".join(re.escape(s) for s in self.class_variants)
        m = re.match(rf"^([A-Z0-9]+)(?:{seps})([A-Z])$", ticker)
        return f"{m.group(1)}{self.class_separator}{m.group(2)}" if m else ticker

    def canonical(self, ticker_raw: str, on: date) -> str:
        """Canonical id of ``ticker_raw``. ``on`` is reserved for future date-dependent rules."""
        return self._resolve(self._normalise_class(ticker_raw))

    def canonical_series(self, tickers: pd.Series) -> pd.Series:
        """Vectorised canonical(): maps each distinct ticker once (the rules are date-free)."""
        mapping = {t: self.canonical(t, date.min) for t in tickers.dropna().unique()}
        return tickers.map(mapping)


def apply_canonical(
    df: pd.DataFrame,
    date_col: str,
    ticker_col: str = "ticker_raw",
    *,
    ticker_map: TickerMap | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` with a canonical ``ticker`` column added.

    ``date_col`` must exist; it is not read per row because the rules are date-independent today.
    """
    if date_col not in df.columns:
        raise KeyError(date_col)
    tmap = ticker_map or TickerMap.from_yaml(DEFAULT_TICKER_MAP)
    out = df.copy()
    out["ticker"] = tmap.canonical_series(out[ticker_col])
    return out


def _membership_intervals(
    constituents: pd.DataFrame, start: date, end: date
) -> dict[str, tuple[date, date]]:
    """First and last day each ticker is a member within [start, end]."""
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    snaps = sorted(constituents["date"].unique())
    bounds = [t0] + [s for s in snaps if t0 < s <= t1]
    by_date = constituents.groupby("date")["ticker_raw"].agg(set)
    first: dict[str, date] = {}
    last: dict[str, date] = {}
    for i, lo in enumerate(bounds):
        hi = bounds[i + 1] - pd.Timedelta(days=1) if i + 1 < len(bounds) else t1
        prior = [s for s in snaps if s <= lo]
        if not prior:  # window starts before the first snapshot: nobody is a member yet
            continue
        snap = prior[-1]
        for t in by_date[snap]:
            first.setdefault(t, lo.date())
            last[t] = hi.date()
    return {t: (first[t], last[t]) for t in first}


def unmatched_tickers(
    constituents: pd.DataFrame,
    price_tickers: set[str],
    news_counts: dict[str, int],
    *,
    ticker_map: TickerMap,
    start: date,
    end: date,
) -> pd.DataFrame:
    """Constituents (members at any date in [start, end]) with no price file or no news.

    Matching is done on canonical ids, so renames already in the map count as matched. News
    counts are row counts per ``ticker_raw`` (coverage only, no returns).
    """

    def canon(t: str) -> str:
        return ticker_map.canonical(t, end)

    price_canon = {canon(t) for t in price_tickers}
    news_canon: dict[str, int] = {}
    for t, n in news_counts.items():
        news_canon[canon(t)] = news_canon.get(canon(t), 0) + int(n)
    rows = []
    for t, (first, last) in _membership_intervals(constituents, start, end).items():
        c = canon(t)
        in_prices, n_news = c in price_canon, news_canon.get(c, 0)
        if in_prices and n_news > 0:
            continue
        rows.append((t, True, in_prices, n_news > 0, n_news, first, last))
    out = pd.DataFrame(rows, columns=UNMATCHED_COLUMNS)
    spans = zip(out["first_member_date"], out["last_member_date"], strict=True)
    out["_len"] = [(b - a).days for a, b in spans]
    out = out.sort_values(["n_news", "_len", "ticker"], ascending=[False, False, True])
    return out.drop(columns="_len").reset_index(drop=True)
