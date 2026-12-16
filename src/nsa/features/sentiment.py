"""Daily headline sentiment panel per (session, ticker, method).

Inputs: the headline rows in scoring scope (``nsa.text.scoring.scope_rows``: guarded headline
loader, date-only session convention, canonical tickers, Task 7 repeated-headline rule) and the
Task 10 score cache (``nsa.text.scoring.load_scores``). No prices or returns are read.

Methods (long format, ``method`` column): ``lm`` (Loughran-McDonald, canonical), ``lm_headline``
(LM with the headline stoplist; robustness) and ``finbert`` (``p_pos - p_neg``).

A headline counts once per (ticker, session): rows repeated within a source or carried by both
sources are dropped and counted (``duplicates_dropped``). The by-source panel counts a headline
once per (source, ticker, session).

Columns: ``n_headlines``; ``mean_score`` and ``sum_score``; ``frac_pos`` / ``frac_neg`` (share of
headlines with ``score > 0`` / ``< 0``); ``polarity_tfg = (pos - neg) / (pos + neg)`` with pos/neg
the counts of headlines with ``score > 0`` / ``< 0`` (the TFG formula; NaN, never 0, when
``pos + neg == 0``); ``abn_score``, the z-score of ``mean_score`` against the previous
``window`` (60) news sessions of the same ticker and method, strictly before the session, with
at least ``min_obs`` (10) of them, sample std (ddof=1); NaN with too little history or a zero
std (those rows are counted).

Universe flags: ``is_member`` is True when the ticker was an S&P 500 member on that session
(constituents file, :func:`nsa.data.coverage.membership_panel`); ``is_faang`` marks the five
FAANG names. The panel keeps every ticker of the scoring universe (members at some session of
the study window, plus FAANG), so a reused symbol carries another company's news outside its
membership (WTW before 2022 is Weight Watchers): **Plans 3 and 4 must filter on is_member**
(``is_member | is_faang`` for the FAANG study).

Ticker reuse: headline rows that fall inside a foreign listing segment of the ticker's price
file (an unrelated earlier company on the same symbol, ``results/listing_segments.csv``; a run
of consecutive foreign segments counts as one span, gaps included) are dropped before the
panel is built, so they feed no ``abn_score`` baseline. Counts per ticker are reported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from nsa.config import Settings
    from nsa.data.universe import TickerMap
    from nsa.validation.holdout import HoldoutGuard

METHODS = ("lm", "lm_headline", "finbert")
ROW_KEYS = ["headline_hash", "ticker", "session"]
PANEL_COLUMNS = [
    "session",
    "ticker",
    "method",
    "is_member",
    "is_faang",
    "n_headlines",
    "mean_score",
    "sum_score",
    "frac_pos",
    "frac_neg",
    "polarity_tfg",
    "abn_score",
]
WINDOW = 60
MIN_OBS = 10
SD_ZERO = 1e-12
NASDAQ_FILE = "nasdaq_exteral_data.csv"
SHIFT_YEARS = (2009, 2019)


# --------------------------------------------------------------------------------------------
# Pieces
# --------------------------------------------------------------------------------------------


def tfg_polarity(pos: pd.Series, neg: pd.Series) -> pd.Series:
    """``(pos - neg) / (pos + neg)``; NaN (not 0) when ``pos + neg == 0``."""
    pos = pos.astype("float64")
    neg = neg.astype("float64")
    total = pos + neg
    return ((pos - neg) / total.where(total > 0)).rename("polarity_tfg")


def abnormal_score(
    panel: pd.DataFrame,
    *,
    group: tuple[str, ...] = ("ticker", "method"),
    window: int = WINDOW,
    min_obs: int = MIN_OBS,
) -> pd.DataFrame:
    """Add ``abn_mu, abn_sd, abn_n, abn_sd_zero, abn_score`` to ``panel`` (needs ``session``,
    ``mean_score`` and the ``group`` columns; one row per group and session).

    For each row, the baseline is the last ``window`` rows of its group with an earlier
    session (sessions without news do not count); ``abn_score = (mean_score - abn_mu) /
    abn_sd`` with ``abn_sd`` the sample std (ddof=1). NaN when fewer than ``min_obs`` earlier
    rows or when ``abn_sd`` is zero (``abn_sd_zero``). Output rows are sorted by group, session.
    """
    keys = list(group)
    out = panel.sort_values([*keys, "session"], kind="stable").reset_index(drop=True)
    if out.duplicated([*keys, "session"]).any():
        raise ValueError("panel has more than one row per group and session")
    # prev[i] = mean_score of the previous row of the group: a window of ``window`` prev values
    # ending at row i covers the ``window`` news sessions strictly before row i.
    prev = out.groupby(keys, sort=False, observed=True)["mean_score"].shift(1)
    grouped = prev.groupby([out[k] for k in keys], sort=False, observed=True)
    mu = grouped.transform(lambda s: s.rolling(window, min_periods=1).mean())
    sd = grouped.transform(lambda s: s.rolling(window, min_periods=2).std(ddof=1))
    n = grouped.transform(lambda s: s.rolling(window, min_periods=1).count())
    n = n.fillna(0).astype("int64")
    enough = n >= min_obs
    sd_zero = enough & (sd.abs() <= SD_ZERO)
    valid = enough & ~sd_zero
    out["abn_mu"] = mu.where(enough)
    out["abn_sd"] = sd.where(enough)
    out["abn_n"] = n
    out["abn_sd_zero"] = sd_zero
    out["abn_score"] = ((out["mean_score"] - mu) / sd).where(valid)
    return out


def add_membership(panel: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``panel`` with ``is_member`` ((session, ticker) in ``members``, one row per
    canonical member session) and ``is_faang`` (ticker in :data:`nsa.data.universe.FAANG`)."""
    from nsa.data.universe import FAANG

    out = panel.copy()
    keys = pd.MultiIndex.from_arrays(
        [members["session"].astype("datetime64[ns]"), members["ticker"].astype(str)]
    )
    here = pd.MultiIndex.from_arrays(
        [out["session"].astype("datetime64[ns]"), out["ticker"].astype(str)]
    )
    out["is_member"] = here.isin(keys).astype(bool)
    out["is_faang"] = out["ticker"].isin(FAANG).astype(bool)
    return out


def foreign_spans(segments: pd.DataFrame) -> pd.DataFrame:
    """``ticker, start, end`` per run of consecutive foreign segments of one file
    (``segments`` as ``results/listing_segments.csv``: ``ticker, ticker_raw, segment_id, start,
    end, foreign``). A run spans from its first segment's start to its last segment's end."""
    seg = segments.sort_values(["ticker_raw", "segment_id"], kind="stable").reset_index(drop=True)
    foreign = seg["foreign"].astype(bool)
    run = (foreign != foreign.groupby(seg["ticker_raw"]).shift(1)).cumsum()
    spans = (
        seg[foreign]
        .groupby([seg.loc[foreign, "ticker_raw"], run[foreign]], sort=True)
        .agg(ticker=("ticker", "first"), start=("start", "min"), end=("end", "max"))
        .reset_index(drop=True)
    )
    spans["start"] = pd.to_datetime(spans["start"]).astype("datetime64[ns]")
    spans["end"] = pd.to_datetime(spans["end"]).astype("datetime64[ns]")
    return spans[["ticker", "start", "end"]]


def drop_foreign_segments(rows: pd.DataFrame, segments: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop the rows (``ticker``, ``session``) inside a :func:`foreign_spans` span of their
    ticker. Returns the rows kept and ``rows_dropped``, ``by_ticker`` (rows dropped per
    ticker) and ``spans`` (the spans applied)."""
    spans = foreign_spans(segments)
    drop = pd.Series(False, index=rows.index)
    for span in spans.itertuples(index=False):
        drop |= (rows["ticker"] == span.ticker) & rows["session"].between(span.start, span.end)
    counts = rows.loc[drop, "ticker"].value_counts().sort_index()
    stats = {
        "rows_dropped": int(drop.sum()),
        "by_ticker": {str(t): int(n) for t, n in counts.items()},
        "spans": [
            {"ticker": str(r.ticker), "start": str(r.start.date()), "end": str(r.end.date())}
            for r in spans.itertuples(index=False)
        ],
    }
    return rows[~drop], stats


def dedupe_rows(rows: pd.DataFrame, keys: list[str]) -> tuple[pd.DataFrame, int]:
    """One row per ``keys``; returns the rows and the number dropped."""
    kept = rows.drop_duplicates(keys)
    return kept, int(len(rows) - len(kept))


def daily_panel(
    rows: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    members: pd.DataFrame,
    by_source: bool = False,
    window: int = WINDOW,
    min_obs: int = MIN_OBS,
) -> tuple[pd.DataFrame, dict]:
    """Aggregate ``rows`` (``headline_hash, ticker, session, source_file``) with long
    ``scores`` (``headline_hash, method, score``) into the panel.

    ``members`` (``session, ticker`` member rows) sets ``is_member`` (:func:`add_membership`).
    ``by_source`` keeps sources apart (a ``source_file`` first column; abn_score per source).
    Returns the panel and stats: ``rows_in, duplicates_dropped``, ``missing_scores`` per method
    (deduplicated rows whose hash has no score in that method, for every method of ``METHODS``:
    a hash scored by one method only shows up, and a method with no scores shows the full row
    count), ``n_rows`` and ``abn_sd_zero`` per method.
    """
    keys = (["source_file"] if by_source else []) + ROW_KEYS
    deduped, n_dup = dedupe_rows(rows, keys)
    scored = deduped[keys].merge(scores[["headline_hash", "method", "score"]], on="headline_hash")
    by_method = {str(m): set(g) for m, g in scores.groupby("method")["headline_hash"]}
    methods = [*METHODS, *sorted(set(by_method) - set(METHODS))]
    missing = {
        m: int((~deduped["headline_hash"].isin(by_method.get(m, set()))).sum()) for m in methods
    }
    group = (["source_file"] if by_source else []) + ["ticker", "session", "method"]
    s = scored["score"].astype("float64")
    scored = scored.assign(score=s, _pos=(s > 0).astype("int64"), _neg=(s < 0).astype("int64"))
    agg = (
        scored.groupby(group, sort=False, observed=True)
        .agg(
            n_headlines=("score", "size"),
            sum_score=("score", "sum"),
            _pos=("_pos", "sum"),
            _neg=("_neg", "sum"),
        )
        .reset_index()
    )
    n = agg["n_headlines"].astype("float64")
    agg["mean_score"] = agg["sum_score"] / n
    agg["frac_pos"] = agg["_pos"] / n
    agg["frac_neg"] = agg["_neg"] / n
    agg["polarity_tfg"] = tfg_polarity(agg["_pos"], agg["_neg"])
    abn_group = (("source_file",) if by_source else ()) + ("ticker", "method")
    agg = abnormal_score(agg, group=abn_group, window=window, min_obs=min_obs)
    stats = {
        "rows_in": int(len(rows)),
        "duplicates_dropped": n_dup,
        "missing_scores": missing,
        "n_rows": {m: int(v) for m, v in agg.groupby("method")["n_headlines"].size().items()},
        "abn_sd_zero": {m: int(v) for m, v in agg.groupby("method")["abn_sd_zero"].sum().items()},
    }
    agg = add_membership(agg, members)
    columns = (["source_file"] if by_source else []) + PANEL_COLUMNS
    panel = agg.sort_values(
        [*(["source_file"] if by_source else []), "method", "ticker", "session"], kind="stable"
    )
    panel = panel[columns].reset_index(drop=True)
    panel["n_headlines"] = panel["n_headlines"].astype("int64")
    return panel, stats


def shift_nasdaq_dateonly(
    rows: pd.DataFrame,
    settings: Settings,
    sessions: pd.DatetimeIndex,
    ticker_map: TickerMap,
    *,
    years: tuple[int, int] = SHIFT_YEARS,
) -> tuple[pd.DataFrame, int]:
    """Robustness: re-assign the session of Nasdaq date-only rows stamped in ``years``
    (inclusive) as if stamped one day later. ``ts_source`` itself is not changed.

    Needs ``ts_source, ticker_raw, source_file, session``. Returns the rows (shifted rows
    may get NaT past the last session) and the number of rows shifted.
    """
    from nsa.text.repeats import key_news

    ts = pd.to_datetime(rows["ts_source"])
    date_only = ts == ts.dt.normalize()
    mask = (
        (rows["source_file"] == NASDAQ_FILE) & date_only & ts.dt.year.between(years[0], years[1])
    ).to_numpy()
    out = rows.copy()
    if mask.any():
        moved = rows.loc[mask, ["ts_source", "ticker_raw"]].copy()
        moved["ts_source"] = ts[mask] + pd.Timedelta(days=1)
        keyed = key_news(moved, settings, sessions, ticker_map)
        out.loc[mask, "session"] = keyed["session"].to_numpy()
    return out, int(mask.sum())


def summary_table(panel: pd.DataFrame, guard: HoldoutGuard) -> pd.DataFrame:
    """Per method and session year, development sessions only (``guard.truncate`` on
    ``session``): ticker-sessions, mean headlines per ticker-session, share of NaN
    ``abn_score``, mean and sd of ``mean_score``. No return figures."""
    dev = guard.truncate(panel, "session")
    frame = dev.assign(year=dev["session"].dt.year)
    out = (
        frame.groupby(["method", "year"])
        .agg(
            n_ticker_sessions=("n_headlines", "size"),
            mean_headlines=("n_headlines", "mean"),
            share_abn_nan=("abn_score", lambda s: float(s.isna().mean())),
            mean_of_mean_score=("mean_score", "mean"),
            sd_of_mean_score=("mean_score", "std"),
        )
        .reset_index()
    )
    return out


def extra_hashes(rows: pd.DataFrame, cached: set[str], *, rate: float = 50.0) -> dict:
    """Distinct hashes of ``rows``, how many are not in ``cached`` and the FinBERT hours to
    score those at ``rate`` titles/s."""
    hashes = set(rows["headline_hash"])
    n_extra = len(hashes - cached)
    return {
        "n_hashes": len(hashes),
        "n_extra": n_extra,
        "finbert_hours_at_rate": n_extra / rate / 3600,
    }


# --------------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------------


def score_fingerprints(settings: Settings) -> dict:
    """Fingerprint of each score cache (``lm``, ``finbert``), checked against the pinned
    config (:func:`nsa.text.scoring.cache_fingerprint`); copied into the panel report."""
    from nsa.text.scoring import cache_fingerprint

    return {m: cache_fingerprint(settings, m) for m in ("lm", "finbert")}


def score_table(settings: Settings) -> pd.DataFrame:
    """Long ``headline_hash, method, score`` from the Task 10 cache (``lm``, ``lm_headline``,
    ``finbert``). Each cache is first checked against the config's pinned FinBERT revision and
    LM dictionary sha256 (``load_scores`` raises ``ScoreCacheMismatchError`` otherwise)."""
    from nsa.text.scoring import load_scores

    lm = load_scores(settings, "lm", columns=["headline_hash", "lm_score", "lm_score_headline"])
    fb = load_scores(settings, "finbert", columns=["headline_hash", "score"])
    parts = [
        lm[["headline_hash"]].assign(method="lm", score=lm["lm_score"].astype("float64")),
        lm[["headline_hash"]].assign(
            method="lm_headline", score=lm["lm_score_headline"].astype("float64")
        ),
        fb[["headline_hash"]].assign(method="finbert", score=fb["score"].astype("float64")),
    ]
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------


def build_sentiment(
    settings: Settings,
    *,
    shift_nasdaq: bool = False,
    variant_counts: bool = True,
    log=print,
) -> dict:
    """Build and write the panels; return a report dict.

    Writes ``sentiment_daily.parquet`` and ``sentiment_daily_by_source.parquet`` (or only
    ``sentiment_daily_shift.parquet`` with ``shift_nasdaq``) under ``data/processed`` with
    ``write_artifact``, and ``results/sentiment_panel_summary.csv`` for the canonical panel.
    ``variant_counts`` also counts the extra hashes the n<=3 and no-filter variants need.
    """
    import time

    from nsa.artifacts import write_artifact
    from nsa.data import loaders
    from nsa.data.coverage import panel_sessions
    from nsa.text import scoring
    from nsa.validation.holdout import guard_from_settings

    guard = guard_from_settings(settings)
    t0 = time.perf_counter()
    keyed, universe = scoring.load_scope_keyed(settings)
    log(f"keyed rows {len(keyed):,}, universe {len(universe):,} ({time.perf_counter() - t0:.0f} s)")
    rows = scoring.scope_rows(settings, keyed, universe)
    fingerprints = score_fingerprints(settings)
    scores = score_table(settings)
    members = scoring.load_members(settings)
    segments = loaders.load_listing_segments(settings)
    log(f"scope rows {len(rows):,}; scores {len(scores):,} ({time.perf_counter() - t0:.0f} s)")
    report: dict = {
        "window": WINDOW,
        "min_obs": MIN_OBS,
        "sd_zero_tolerance": SD_ZERO,
        "scope_rows": int(len(rows)),
        "scope_hashes": int(rows["headline_hash"].nunique()),
        "score_fingerprints": fingerprints,
    }
    if variant_counts:
        cached = set(
            scoring.load_scores(settings, "finbert", columns=["headline_hash"])["headline_hash"]
        )
        report["variants"] = {}
        for v in ("max3", "nofilter"):
            vrows = scoring.scope_rows(settings, keyed, universe, variant=v, columns=ROW_KEYS)
            report["variants"][v] = {"rows": int(len(vrows)), **extra_hashes(vrows, cached)}
            log(f"variant {v}: {report['variants'][v]}")
    del keyed
    processed = settings.paths.processed
    if shift_nasdaq:
        tmap = loaders.ticker_map(settings)
        sessions = panel_sessions(settings.dates.dev_start, settings.dates.data_end)
        shifted, n_shifted = shift_nasdaq_dateonly(rows, settings, sessions, tmap)
        n_lost = int(shifted["session"].isna().sum())
        shifted = shifted[shifted["session"].notna()]
        # Foreign spans are judged on the shifted sessions.
        shifted, report["foreign_segments"] = drop_foreign_segments(shifted, segments)
        panel, stats = daily_panel(shifted, scores, members=members)
        report["shift"] = {"rows_shifted": n_shifted, "rows_past_last_session": n_lost, **stats}
        write_artifact(panel, loaders.sentiment_path(settings, "shift"), settings)
        log(f"shift panel {len(panel):,} rows ({time.perf_counter() - t0:.0f} s)")
        return report
    rows, report["foreign_segments"] = drop_foreign_segments(rows, segments)
    log(f"foreign-segment rows dropped: {report['foreign_segments']['rows_dropped']:,}")
    panel, stats = daily_panel(rows, scores, members=members)
    report["canonical"] = stats
    # Shares describe development sessions only: no holdout-year statistics in results/.
    dev = guard.truncate(panel, "session")
    report["canonical"]["share_abn_nan_dev"] = {
        m: float(g.isna().mean()) for m, g in dev.groupby("method")["abn_score"]
    }
    report["canonical"]["share_polarity_nan_dev"] = {
        m: float(g.isna().mean()) for m, g in dev.groupby("method")["polarity_tfg"]
    }
    report["canonical"]["share_member_dev"] = {
        m: float(g.mean()) for m, g in dev.groupby("method")["is_member"]
    }
    del dev
    report["canonical"]["n_tickers"] = int(panel["ticker"].nunique())
    report["canonical"]["sessions"] = [
        str(panel["session"].min().date()),
        str(panel["session"].max().date()),
    ]
    processed.mkdir(parents=True, exist_ok=True)
    write_artifact(panel, loaders.sentiment_path(settings, "daily"), settings)
    log(f"canonical panel {len(panel):,} rows ({time.perf_counter() - t0:.0f} s)")
    summary = summary_table(panel, guard)
    write_artifact(summary, settings.paths.results / "sentiment_panel_summary.csv", settings)
    del panel
    by_src, src_stats = daily_panel(rows, scores, members=members, by_source=True)
    report["by_source"] = src_stats
    report["by_source"]["n_rows_by_source"] = {
        str(k): int(v) for k, v in by_src.groupby("source_file").size().items()
    }
    write_artifact(by_src, loaders.sentiment_path(settings, "by_source"), settings)
    log(f"by-source panel {len(by_src):,} rows ({time.perf_counter() - t0:.0f} s)")
    return report


__all__ = [
    "METHODS",
    "PANEL_COLUMNS",
    "abnormal_score",
    "add_membership",
    "build_sentiment",
    "daily_panel",
    "drop_foreign_segments",
    "extra_hashes",
    "foreign_spans",
    "score_fingerprints",
    "score_table",
    "shift_nasdaq_dateonly",
    "summary_table",
    "tfg_polarity",
]
