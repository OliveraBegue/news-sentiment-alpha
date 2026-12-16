"""Scoring audit report (``nsa report scoring``): ``reports/scoring_audit.md`` and its figures.

Two steps, as for the data audit:

- :func:`collect_scoring_inputs` reads the score cache, the scoring-scope headline rows and the
  development part of the daily sentiment panel, and writes small summaries to ``results/``
  (``scoring_agreement.csv``, ``scoring_sign_matrix.csv``, ``scoring_distribution.csv``,
  ``scoring_panel_coverage.csv``, ``finbert_parity.json``).
- :func:`render_scoring_report` reads only ``results/`` artifacts and fails if one is missing.

Every statistic covers development sessions only (before ``dates.holdout_start``). No prices,
returns or future-return figures are read by the collector or printed by the renderer; the
Task 6 date-stamp test is reported by its peak offset (a word), not by its hit rates.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from nsa.features.sentiment import WINDOW
from nsa.reporting.style import REFERENCE, SERIES, save_figure, style_context

if TYPE_CHECKING:
    from nsa.config import Settings
    from nsa.validation.holdout import HoldoutGuard

ALL = "all"
DEV = "dev"
ALL_EXT = "All_external.csv"
NASDAQ = "nasdaq_exteral_data.csv"
SOURCE_LABELS = {ALL: "pooled", ALL_EXT: "All_external", NASDAQ: "Nasdaq"}
METHODS = ("lm", "lm_headline", "finbert")
PAIRS = (("lm", "finbert"), ("lm", "lm_headline"), ("lm_headline", "finbert"))
FB_LABELS = ("positive", "negative", "neutral")
SIGNS = ("neg", "zero", "pos")

SECTION_TITLES = [
    "Scope and filters",
    "Lexicon",
    "FinBERT",
    "Agreement",
    "Distribution",
    "Date-stamp test",
    "Price fixes",
    "What this means for Plan 3/4",
]
REQUIRED_ARTIFACTS = [
    "scoring_report.json",
    "finbert_benchmark.csv",
    "finbert_parity.json",
    "scoring_agreement.csv",
    "scoring_sign_matrix.csv",
    "scoring_distribution.csv",
    "scoring_panel_coverage.csv",
    "scoring_abn_summary.csv",
    "sentiment_panel_report.json",
    "sentiment_panel_shift_report.json",
    "repeated_headlines.csv",
    "tz_audit/date_only_reaction.csv",
    "tz_audit/time_precision.csv",
    "ingest_prices_report.json",
    "price_extension.csv",
    "jump_flags.csv",
    "jump_reference_mismatch.csv",
    "jump_check_missing.csv",
]
FIG_NAMES = {
    "agreement": "agreement_by_year.png",
    "distribution": "distribution_by_year.png",
    "coverage": "panel_coverage_by_year.png",
}

# Task 9 slow-test numbers (5,000 development headlines, seed 2026, against PyTorch fp32) and the
# Task 10 run log. They are not produced by a results/ writer, so they are recorded here with
# their source and written to results/finbert_parity.json by the collector.
PARITY_RECORD: dict = {
    "source": (
        "Task 9 slow tests test_onnx_fp32_parity / test_onnx_int8_parity (5,000 development "
        "headlines, seed 2026, reference PyTorch fp32) and their diagnostics; Task 10 run log. "
        "Recorded from .superpowers/sdd/2026-12-01-plan2-cleaning-scoring/task-9-report.md and "
        "task-10-report.md, not re-run."
    ),
    "n_titles": 5000,
    "thresholds": {"p99_abs_diff": 0.02, "pearson": 0.99},
    "fp32": {
        "p99_abs_diff": 2.38e-6,
        "max_abs_diff": 7.54e-6,
        "mean_abs_diff": 2.87e-7,
        "pearson": 0.99999999999935,
        "argmax_agreement": 1.0,
    },
    "int8": {
        "p99_abs_diff": 0.892,
        "max_abs_diff": 1.252,
        "mean_abs_diff": 0.177,
        "pearson": 0.887,
        "argmax_agreement": 0.854,
    },
    "int8_variants_p99_range": [0.79, 0.92],
    "int8_single_group_p99": {
        "query projections only": 0.034,
        "key projections only": 0.041,
        "value projections only": 0.126,
        "FFN intermediate only": 0.257,
    },
    "int8_titles_per_s": {"unsorted": 35, "length_sorted": 83},
    "runs": [
        {"run": 1, "scored": 32000, "titles_per_s": "62.8 -> 60.0", "ended": "interrupted"},
        {"run": 2, "scored": 112000, "titles_per_s": "61.5 -> 45.0", "ended": "session died"},
        {"run": 3, "scored": 480000, "titles_per_s": "54.0 -> 55.7", "ended": "session died"},
        {"run": 4, "scored": 0, "titles_per_s": "-", "ended": "launch blocked (SAC)"},
        {"run": 5, "scored": 79208, "titles_per_s": "59.7 -> 61.0", "ended": "completed"},
    ],
}


# --------------------------------------------------------------------------------------------
# Pieces (pure; synthetic-testable)
# --------------------------------------------------------------------------------------------


def spearman(x: pd.Series, y: pd.Series) -> float:
    """Spearman rank correlation (average ranks for ties); NaN for n < 3 or a constant side."""
    x = pd.Series(np.asarray(x, dtype="float64"))
    y = pd.Series(np.asarray(y, dtype="float64"))
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return float("nan")
    return float(np.corrcoef(x.rank().to_numpy(), y.rank().to_numpy())[0, 1])


def spearman_ceiling(x: pd.Series) -> float:
    """Highest Spearman correlation that ``x`` (with its ties, average ranks) can reach against
    any score without ties: ``sd(mid-ranks of x) / sd(1..n)``. It is attained by a score that
    orders like ``x`` and breaks its ties arbitrarily. NaN for n < 2."""
    r = pd.Series(np.asarray(x, dtype="float64")).dropna().rank().to_numpy()
    if len(r) < 2:
        return float("nan")
    return float(np.std(r) / np.std(np.arange(1, len(r) + 1)))


def finbert_label(p_pos: pd.Series, p_neg: pd.Series, p_neu: pd.Series) -> pd.Series:
    """Argmax label of the three FinBERT probabilities."""
    probs = np.column_stack([np.asarray(p, dtype="float64") for p in (p_pos, p_neg, p_neu)])
    return pd.Series(np.asarray(FB_LABELS)[probs.argmax(axis=1)], index=pd.Series(p_pos).index)


def sign_label(x: pd.Series) -> pd.Series:
    s = np.sign(np.asarray(x, dtype="float64"))
    return pd.Series(np.where(s > 0, "pos", np.where(s < 0, "neg", "zero")), index=x.index)


def headline_frame(
    rows: pd.DataFrame, lm: pd.DataFrame, fb: pd.DataFrame, guard: HoldoutGuard
) -> pd.DataFrame:
    """One row per (headline_hash, source_file, session year), development sessions only.

    ``rows``: ``headline_hash, session, source_file`` (scope rows); ``lm``: ``headline_hash,
    lm_score, lm_score_headline``; ``fb``: ``headline_hash, p_pos, p_neg, p_neu``. A headline
    carried by both sources counts once in each. Columns: ``headline_hash, source_file, year,
    lm, lm_headline, finbert, finbert_label``.
    """
    dev = guard.truncate(rows[["headline_hash", "session", "source_file"]], "session")
    dev = dev.assign(year=dev["session"].dt.year.astype("int64")).drop(columns="session")
    dev = dev.drop_duplicates(["headline_hash", "source_file", "year"])
    lm = lm.rename(columns={"lm_score": "lm", "lm_score_headline": "lm_headline"})
    fb = fb.assign(
        finbert=fb["p_pos"].astype("float64") - fb["p_neg"].astype("float64"),
        finbert_label=finbert_label(fb["p_pos"], fb["p_neg"], fb["p_neu"]),
    )
    out = dev.merge(lm[["headline_hash", "lm", "lm_headline"]], on="headline_hash")
    out = out.merge(fb[["headline_hash", "finbert", "finbert_label"]], on="headline_hash")
    return out.reset_index(drop=True)


def _headline_units(frame: pd.DataFrame):
    """(source, period, frame) units: pooled counts a headline once per year (once over the
    development period); a source counts it once per year within the source."""
    for source in (ALL, ALL_EXT, NASDAQ):
        sub = frame if source == ALL else frame[frame["source_file"] == source]
        if sub.empty:
            continue
        per_year = sub.drop_duplicates(["headline_hash", "year"])
        for year, g in per_year.groupby("year"):
            yield source, str(int(year)), g
        yield source, DEV, sub.drop_duplicates("headline_hash")


def _panel_wide(panel: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    keys = [*extra, "ticker", "session"]
    wide = panel.set_index([*keys, "method"])["mean_score"].unstack("method").reset_index()
    wide["year"] = wide["session"].dt.year.astype("int64")
    return wide


def _panel_units(panel: pd.DataFrame | None, by_source: pd.DataFrame | None):
    if panel is not None:
        wide = _panel_wide(panel, [])
        for year, g in wide.groupby("year"):
            yield ALL, str(int(year)), g
        yield ALL, DEV, wide
    if by_source is not None:
        wide = _panel_wide(by_source, ["source_file"])
        for source, gs in wide.groupby("source_file"):
            for year, g in gs.groupby("year"):
                yield source, str(int(year)), g
            yield source, DEV, gs


def agreement_table(
    frame: pd.DataFrame, panel: pd.DataFrame | None, by_source: pd.DataFrame | None
) -> pd.DataFrame:
    """Spearman correlation per method pair, level (headline / panel), source and period.

    ``ceiling`` is the highest Spearman the two tie structures allow (the smaller of the two
    :func:`spearman_ceiling`). Headline level also has ``lm_vs_finbert_lm_nonzero``: the
    headlines whose LM score is not zero."""
    recs = []
    for level, units in (
        ("headline", _headline_units(frame)),
        ("panel", _panel_units(panel, by_source)),
    ):
        for source, period, g in units:
            subsets = [(PAIRS, "", g)]
            if level == "headline":
                subsets.append(((("lm", "finbert"),), "_lm_nonzero", g[g["lm"] != 0]))
            for pairs, suffix, sub in subsets:
                for a, b in pairs:
                    if a not in sub or b not in sub:
                        continue
                    both = sub[[a, b]].dropna()
                    recs.append(
                        {
                            "level": level,
                            "pair": f"{a}_vs_{b}{suffix}",
                            "source": source,
                            "period": period,
                            "n": len(both),
                            "spearman": spearman(both[a], both[b]),
                            "ceiling": min(spearman_ceiling(both[a]), spearman_ceiling(both[b])),
                        }
                    )
    return pd.DataFrame(
        recs, columns=["level", "pair", "source", "period", "n", "spearman", "ceiling"]
    )


def sign_matrix(frame: pd.DataFrame, panel: pd.DataFrame | None) -> pd.DataFrame:
    """3x3 counts, pooled over sources and the development period.

    Headline level: LM sign against the FinBERT argmax label (neutral counted as ``zero``).
    Panel level: signs of the ticker-session ``mean_score`` of both methods.
    """
    recs = []
    head = frame.drop_duplicates("headline_hash")
    fb_cat = head["finbert_label"].map({"negative": "neg", "neutral": "zero", "positive": "pos"})
    units = [("headline", sign_label(head["lm"]), fb_cat)]
    if panel is not None:
        wide = _panel_wide(panel, [])
        units.append(("panel", sign_label(wide["lm"]), sign_label(wide["finbert"])))
    for level, lm_s, fb_s in units:
        counts = pd.crosstab(lm_s, fb_s)
        for a in SIGNS:
            for b in SIGNS:
                n = int(counts.loc[a, b]) if a in counts.index and b in counts.columns else 0
                recs.append({"level": level, "lm": a, "finbert": b, "n": n})
    return pd.DataFrame(recs, columns=["level", "lm", "finbert", "n"])


def distribution_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per source (and pooled) and development year: headline-score moments and shares."""
    recs = []
    for source, period, g in _headline_units(frame):
        if period == DEV:
            continue
        rec = {"source": source, "year": int(period), "n": len(g)}
        for m in ("lm", "lm_headline"):
            rec[f"{m}_mean"] = float(g[m].mean())
            rec[f"{m}_sd"] = float(g[m].std())
            rec[f"{m}_share_zero"] = float((g[m] == 0).mean())
            rec[f"{m}_share_pos"] = float((g[m] > 0).mean())
            rec[f"{m}_share_neg"] = float((g[m] < 0).mean())
        rec["finbert_mean"] = float(g["finbert"].mean())
        rec["finbert_sd"] = float(g["finbert"].std())
        for lab in FB_LABELS:
            rec[f"finbert_share_{lab}"] = float((g["finbert_label"] == lab).mean())
        recs.append(rec)
    return pd.DataFrame(recs)


def coverage_table(panel: pd.DataFrame, by_source: pd.DataFrame) -> pd.DataFrame:
    """Ticker-sessions, tickers, mean headlines per ticker-session and the last session, per
    source and year (one method's rows: the counts are the same for every method)."""
    recs = []
    for source, df in ((ALL, panel), *by_source.groupby("source_file")):
        one = df[df["method"] == df["method"].iloc[0]]
        for year, g in one.groupby(one["session"].dt.year):
            recs.append(
                {
                    "source": source,
                    "year": int(year),
                    "n_ticker_sessions": len(g),
                    "n_tickers": int(g["ticker"].nunique()),
                    "mean_headlines": float(g["n_headlines"].mean()),
                    "last_session": str(g["session"].max().date()),
                }
            )
    return pd.DataFrame(recs)


def abn_summary(panel: pd.DataFrame, *, window: int = WINDOW) -> pd.DataFrame:
    """Per method: rows, share of NaN abn_score, the tails of the valid ones (max, p99 and
    share above 5 of ``|abn_score|``), and the window age of the valid ones: how many have a
    baseline whose oldest session (the ``window``-th earlier news session of the ticker, or its
    first one) is more than 730 days back, and how many follow a gap of more than 365 days
    since the ticker's previous news session. Needs ``session, ticker, method, abn_score``."""
    recs = []
    for method, g in panel.groupby("method"):
        g = g.sort_values(["ticker", "session"], kind="stable")
        by_t = g.groupby("ticker", sort=False)["session"]
        oldest = by_t.shift(window).fillna(by_t.transform("min"))
        prev = by_t.shift(1)
        a = g["abn_score"].astype("float64")
        valid = a.notna()
        v = a.dropna().abs()
        recs.append(
            {
                "method": method,
                "n": len(a),
                "share_nan": float(a.isna().mean()),
                "max_abs": float(v.max()) if len(v) else float("nan"),
                "p99_abs": float(v.quantile(0.99)) if len(v) else float("nan"),
                "share_abs_gt_5": float((v > 5).mean()) if len(v) else float("nan"),
                "n_valid": int(valid.sum()),
                "n_baseline_gt_2y": int((valid & ((g["session"] - oldest).dt.days > 730)).sum()),
                "n_after_gap_gt_1y": int((valid & ((g["session"] - prev).dt.days > 365)).sum()),
            }
        )
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------------------------
# Collect (reads the cache and the development panel; writes results/)
# --------------------------------------------------------------------------------------------


def collect_scoring_inputs(settings: Settings, *, log=print) -> list[Path]:
    """Write the scoring summaries to ``results/`` (development sessions only)."""
    from nsa.artifacts import write_artifact
    from nsa.data import loaders
    from nsa.text import scoring
    from nsa.validation.holdout import guard_from_settings

    guard = guard_from_settings(settings)
    res = settings.paths.results
    keyed, universe = scoring.load_scope_keyed(settings)
    rows = scoring.scope_rows(
        settings, keyed, universe, columns=["headline_hash", "session", "source_file"]
    )
    del keyed
    lm = scoring.load_scores(settings, "lm", ["headline_hash", "lm_score", "lm_score_headline"])
    fb = scoring.load_scores(settings, "finbert", ["headline_hash", "p_pos", "p_neg", "p_neu"])
    frame = headline_frame(rows, lm, fb, guard)
    log(f"headline frame {len(frame):,} rows (development)")
    del rows, lm, fb
    cols = ["session", "ticker", "method", "mean_score", "n_headlines", "abn_score"]
    panel = loaders.load_sentiment(settings, guard, truncate=True)[cols]
    by_src = loaders.load_sentiment(settings, guard, variant="by_source", truncate=True)
    by_src = by_src[["source_file", *cols]]
    log(f"panel {len(panel):,} rows, by source {len(by_src):,} rows (development)")
    out = [
        write_artifact(
            agreement_table(frame, panel, by_src), res / "scoring_agreement.csv", settings
        ),
        write_artifact(sign_matrix(frame, panel), res / "scoring_sign_matrix.csv", settings),
        write_artifact(distribution_table(frame), res / "scoring_distribution.csv", settings),
        write_artifact(coverage_table(panel, by_src), res / "scoring_panel_coverage.csv", settings),
        write_artifact(abn_summary(panel), res / "scoring_abn_summary.csv", settings),
        write_artifact(dict(PARITY_RECORD), res / "finbert_parity.json", settings),
    ]
    return out


# --------------------------------------------------------------------------------------------
# Render (results/ only)
# --------------------------------------------------------------------------------------------


def _n(x: float) -> str:
    return f"{int(round(x)):,}"


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _f(x: float, digits: int = 3) -> str:
    return "n/a" if pd.isna(x) else f"{x:.{digits}f}"


def _table(df: pd.DataFrame) -> list[str]:
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return [head, sep, *body, ""]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _label(source: str) -> str:
    return SOURCE_LABELS.get(source, source)


def flag_jumps(
    dist: pd.DataFrame, col: str, *, k: float = 3.0, min_abs: float = 0.02
) -> list[tuple[str, int, int, float, float]]:
    """Year-over-year changes of ``col`` per source larger than ``k`` times that source's
    median absolute change and than ``min_abs``. Returns (source, year0, year1, v0, v1)."""
    out = []
    for source, g in dist.sort_values("year").groupby("source", sort=False):
        g = g[["year", col]].dropna()
        if len(g) < 4:
            continue
        years = g["year"].to_numpy()
        vals = g[col].to_numpy()
        d = np.diff(vals)
        consecutive = np.diff(years) == 1
        med = float(np.median(np.abs(d[consecutive]))) if consecutive.any() else 0.0
        for i in np.flatnonzero(consecutive & (np.abs(d) > max(k * med, min_abs))):
            out.append(
                (source, int(years[i]), int(years[i + 1]), float(vals[i]), float(vals[i + 1]))
            )
    return out


def _mark_partial(ax, g: pd.DataFrame, col: str, partial: int | None, color: str) -> None:
    """Hollow marker and a note on the partial-year point of All_external."""
    if partial is None or partial not in set(g["year"]):
        return
    y = float(g.loc[g["year"] == partial, col].iloc[0])
    ax.plot([partial], [y], marker="o", ms=9, mfc="white", mec=color, ls="none", zorder=3)
    ax.annotate(
        "partial year",
        (partial, y),
        textcoords="offset points",
        xytext=(4, 6),
        fontsize=7,
        color=color,
    )


def _fig_agreement(agree: pd.DataFrame, path: Path, partial: int | None) -> None:
    import matplotlib.pyplot as plt

    sub = agree[(agree["pair"] == "lm_vs_finbert") & (agree["period"] != DEV)].copy()
    sub["year"] = sub["period"].astype(int)
    with style_context():
        fig, ax = plt.subplots()
        for i, source in enumerate((ALL, ALL_EXT, NASDAQ)):
            g = sub[(sub["level"] == "headline") & (sub["source"] == source)].sort_values("year")
            if not g.empty:
                ax.plot(
                    g["year"],
                    g["spearman"],
                    marker="o",
                    color=SERIES[i],
                    label=f"headline, {_label(source)}",
                )
                if source == ALL_EXT:
                    _mark_partial(ax, g, "spearman", partial, SERIES[i])
        g = sub[(sub["level"] == "panel") & (sub["source"] == ALL)].sort_values("year")
        if not g.empty:
            ax.plot(
                g["year"], g["spearman"], ls="--", color=REFERENCE, label="ticker-session, pooled"
            )
        ax.set_ylim(0, 1)
        ax.set_xlabel("session year")
        ax.set_ylabel("Spearman, LM vs FinBERT")
        ax.set_title("LM and FinBERT agreement by year (development sessions)")
        ax.legend(loc="lower left", fontsize=8)
        save_figure(fig, path)


def _fig_distribution(dist: pd.DataFrame, path: Path, partial: int | None) -> None:
    import matplotlib.pyplot as plt

    panels = [
        ("lm_mean", "LM mean score", "mean lm_score"),
        ("lm_share_zero", "LM share of zero scores", "share of headlines"),
        ("finbert_mean", "FinBERT mean score (p_pos - p_neg)", "mean p_pos - p_neg"),
        ("finbert_share_neutral", "FinBERT share labelled neutral", "share of headlines"),
    ]
    with style_context():
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
        for ax, (col, title, ylabel) in zip(axes.ravel(), panels, strict=True):
            for i, source in enumerate((ALL, ALL_EXT, NASDAQ)):
                g = dist[dist["source"] == source].sort_values("year")
                if not g.empty:
                    ax.plot(
                        g["year"], g[col], marker="o", ms=3, color=SERIES[i], label=_label(source)
                    )
                    if source == ALL_EXT:
                        _mark_partial(ax, g, col, partial, SERIES[i])
            ax.set_title(title, fontsize=10)
            ax.set_ylabel(ylabel)
        for ax in axes[1]:
            ax.set_xlabel("session year")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(
            "Headline score distribution by year and source (development)",
            x=0.01,
            ha="left",
            fontweight="bold",
        )
        fig.tight_layout()
        save_figure(fig, path)


def _fig_coverage(cov: pd.DataFrame, path: Path, partial: int | None) -> None:
    import matplotlib.pyplot as plt

    with style_context():
        fig, ax = plt.subplots()
        for i, source in enumerate((ALL, ALL_EXT, NASDAQ)):
            g = cov[cov["source"] == source].sort_values("year")
            if not g.empty:
                ax.plot(
                    g["year"],
                    g["n_ticker_sessions"],
                    marker="o",
                    color=SERIES[i],
                    label=_label(source),
                )
                if source == ALL_EXT:
                    _mark_partial(ax, g, "n_ticker_sessions", partial, SERIES[i])
        ax.set_xlabel("session year")
        ax.set_ylabel("ticker-sessions with news")
        ax.set_title("Sentiment panel coverage by year (development sessions)")
        ax.legend(fontsize=8)
        save_figure(fig, path)


def _universe_lines(panel_rep: dict) -> list[str]:
    """Bullets on ticker reuse (foreign listing segments) and the ``is_member`` flag."""
    out = []
    foreign = panel_rep.get("foreign_segments")
    if foreign is not None:
        per = ", ".join(f"{t} {_n(n)}" for t, n in sorted(foreign["by_ticker"].items()))
        out.append(
            f"- Ticker reuse: {_n(foreign['rows_dropped'])} scope rows (*all years*) fell inside a "
            "foreign listing segment of the ticker's price file (an unrelated earlier company on "
            f"the same symbol{': ' + per if per else ''}) and were dropped before the abn_score "
            "baselines."
        )
    member = panel_rep["canonical"].get("share_member_dev")
    if member is not None:
        out.append(
            f"- {_pct(member['lm'])} of development ticker-sessions are on a ticker that was an "
            "S&P 500 member that session (`is_member`); the rest are tickers before they joined "
            "or after they left the index, including reused symbols (WTW before 2022 is Weight "
            "Watchers), or FAANG names outside it (`is_faang`). The panel keeps them; Plans 3 and "
            "4 filter on `is_member`."
        )
    return out


def render_scoring_report(
    results_dir: Path,
    out_md: Path,
    fig_dir: Path,
    *,
    holdout_start: date = date(2022, 1, 1),
    vendor_splice_dates: tuple[date, ...] = (date(2015, 1, 2), date(2020, 7, 6)),
    git_commit: str | None = None,
    config_hash: str | None = None,
    report_date: date | None = None,
) -> None:
    """Render ``out_md`` and its figures from the artifacts in ``results_dir``."""
    res = Path(results_dir)
    missing = [a for a in REQUIRED_ARTIFACTS if not (res / a).is_file()]
    if missing:
        raise FileNotFoundError(f"scoring audit inputs missing: {', '.join(missing)}")
    hy = holdout_start.year
    report_date = report_date or date.today()

    def dev_years(df: pd.DataFrame, col: str = "year") -> pd.DataFrame:
        y = pd.to_numeric(df[col], errors="coerce")
        return df[y.notna() & (y < hy)]

    scoring = _read_json(res / "scoring_report.json")
    parity = _read_json(res / "finbert_parity.json")
    bench = pd.read_csv(res / "finbert_benchmark.csv")
    agree = pd.read_csv(res / "scoring_agreement.csv", dtype={"period": str})
    agree = agree[(agree["period"] == DEV) | (pd.to_numeric(agree["period"], errors="coerce") < hy)]
    signs = pd.read_csv(res / "scoring_sign_matrix.csv")
    dist = dev_years(pd.read_csv(res / "scoring_distribution.csv"))
    cov = dev_years(pd.read_csv(res / "scoring_panel_coverage.csv"))
    abn = pd.read_csv(res / "scoring_abn_summary.csv").set_index("method")
    panel_rep = _read_json(res / "sentiment_panel_report.json")
    shift_rep = _read_json(res / "sentiment_panel_shift_report.json")
    repeats = pd.read_csv(res / "repeated_headlines.csv")
    reaction = pd.read_csv(res / "tz_audit" / "date_only_reaction.csv")
    precision = dev_years(pd.read_csv(res / "tz_audit" / "time_precision.csv"))
    prices = _read_json(res / "ingest_prices_report.json")
    ext = pd.read_csv(res / "price_extension.csv")
    jumps = pd.read_csv(res / "jump_flags.csv")
    mismatch = pd.read_csv(res / "jump_reference_mismatch.csv")
    jump_missing = pd.read_csv(res / "jump_check_missing.csv")

    # All_external's end, from the by-source panel coverage (not hardcoded).
    ae_end = pd.Timestamp(cov.loc[cov["source"] == ALL_EXT, "last_session"].max())
    ae_last_year = int(ae_end.year)
    partial = ae_last_year if ae_end < pd.Timestamp(ae_last_year, 12, 15) else None
    ae_note = f"All_external ends mid-{ae_last_year} (last panel session {ae_end.date()})"

    fig_dir = Path(fig_dir)
    _fig_agreement(agree, fig_dir / FIG_NAMES["agreement"], partial)
    _fig_distribution(dist, fig_dir / FIG_NAMES["distribution"], partial)
    _fig_coverage(cov, fig_dir / FIG_NAMES["coverage"], partial)
    rel = {
        k: Path(os.path.relpath(fig_dir / v, Path(out_md).parent)).as_posix()
        for k, v in FIG_NAMES.items()
    }

    lm_m = scoring["methods"]["lm"]
    fb_m = scoring["methods"]["finbert"]
    lm_fp, fb_fp = lm_m["fingerprint"], fb_m["fingerprint"]
    scope = scoring["scope"]
    canon = panel_rep["canonical"]

    def ag(level: str, pair: str, source: str, period: str) -> pd.Series | None:
        r = agree[
            (agree["level"] == level)
            & (agree["pair"] == pair)
            & (agree["source"] == source)
            & (agree["period"] == period)
        ]
        return None if r.empty else r.iloc[0]

    L: list[str] = []
    L += [
        "# Scoring audit (Plan 2)",
        "",
        f"Generated {report_date.isoformat()} from `results/` (commit `{git_commit or 'unknown'}`, "
        f"config hash `{config_hash or 'unknown'}`) by `nsa report scoring`.",
        "",
        f"**Every figure and table covers development sessions only (sessions before "
        f"{holdout_start.isoformat()}).** Holdout headlines are scored and sit in the cache and "
        "the "
        "panel behind the holdout guard, but no holdout-year statistic is shown here. The only "
        "figures that include holdout years are bookkeeping counts of what was processed "
        "(headlines scored, scope rows, duplicates, price rows), each marked *all years*. The "
        "report reads no prices or returns and contains no future-return figure.",
        "",
    ]

    # ---- Scope and filters.
    rem = repeats[(repeats["section"] == "removed") & (repeats["counting"] == "joint")]
    rem = dev_years(rem)
    rem_tot = rem.groupby("source_file")[["rows_in", "rows_removed", "rows_rescued"]].sum()
    cov_row = repeats[repeats["section"] == "coverage"]
    cov_median = float(cov_row["value"].iloc[0]) if not cov_row.empty else float("nan")
    var = panel_rep["variants"]
    L += [f"## {SECTION_TITLES[0]}", ""]
    L += [
        f"- Scoring scope (Task 10): **{_n(scope['n_development'])}** distinct headlines "
        "(`headline_hash`) with a development session, on S&P 500 members plus FAANG, mapped "
        "to a trading session and kept by the Task 7 repeated-headline rule "
        f"({_n(scope['n_headlines'])} scored in total, *all years*).",
        f"- Scope rows (headline x ticker x session, *all years*): "
        f"{_n(panel_rep['scope_rows'])}; the panel drops {_n(canon['duplicates_dropped'])} "
        "duplicate rows (same headline, ticker and session; *all years*).",
        *_universe_lines(panel_rep),
        "- Repeated-headline rule (Víctor, 2026-12-03): keep a row when its headline sits on one "
        "canonical ticker in the session, or on 2-3 tickers and the title names the attached "
        "company. Development rows removed, joint counting over both sources:",
        "",
    ]
    t = pd.DataFrame(
        {
            "source": [_label(s) for s in rem_tot.index],
            "rows in": [_n(v) for v in rem_tot["rows_in"]],
            "removed": [_n(v) for v in rem_tot["rows_removed"]],
            "share removed": [
                _pct(r / i)
                for r, i in zip(rem_tot["rows_removed"], rem_tot["rows_in"], strict=True)
            ],
            "rescued (n=2-3, names company)": [_n(v) for v in rem_tot["rows_rescued"]],
        }
    )
    L += _table(t)
    L += [
        f"- Coverage cost: median {cov_median:.0f} sessions with a kept headline in the 252 "
        "sessions before a development member ticker-session (Task 7 artifact).",
        "- Filter variants not scored by FinBERT yet (*all years*): n<=3 without rescue needs "
        f"{_n(var['max3']['n_extra'])} more headlines "
        f"({var['max3']['finbert_hours_at_rate']:.1f} h at 50 titles/s); "
        f"no filter needs {_n(var['nofilter']['n_extra'])} "
        f"({var['nofilter']['finbert_hours_at_rate']:.1f} h).",
        "",
        f"![Panel coverage]({rel['coverage']})",
        "",
    ]
    ct = cov[cov["source"] == ALL].sort_values("year")
    if not ct.empty:
        L += [
            "Pooled panel (one row per ticker and session with at least one headline):",
            "",
        ]
        L += _table(
            pd.DataFrame(
                {
                    "year": ct["year"].astype(int),
                    "ticker-sessions": [_n(v) for v in ct["n_ticker_sessions"]],
                    "tickers": [_n(v) for v in ct["n_tickers"]],
                    "mean headlines": [_f(v, 2) for v in ct["mean_headlines"]],
                }
            )
        )

    # ---- Lexicon.
    d_all = dist[dist["source"] == ALL]
    lm_zero = (
        float((d_all["lm_share_zero"] * d_all["n"]).sum() / d_all["n"].sum())
        if len(d_all)
        else float("nan")
    )
    lmh_zero = (
        float((d_all["lm_headline_share_zero"] * d_all["n"]).sum() / d_all["n"].sum())
        if len(d_all)
        else float("nan")
    )
    L += [f"## {SECTION_TITLES[1]}", ""]
    L += [
        "- Loughran-McDonald master dictionary 1993-2025 (Loughran and McDonald 2011, academic "
        f"use), sha256 `{lm_fp['dictionary_sha256'][:12]}...`: {_n(lm_fp['n_positive'])} positive "
        f"and {_n(lm_fp['n_negative'])} negative words (current entries only).",
        "- `lm_score = (n_pos - n_neg) / max(n_pos + n_neg, 1)`; a positive word preceded within "
        f"{lm_fp['negation_window']} tokens by a negator ({', '.join(lm_fp['negators'])}) counts "
        "as negative.",
        f"- Scored {_n(lm_m['n_scored'])} headlines at {_n(lm_m['titles_per_s'])} titles/s "
        f"({_n(lm_m['n_failed'])} failed).",
        f"- Share of development headlines (pooled, headline-year units) with LM score 0: "
        f"**{_pct(lm_zero)}**; with the headline stoplist (`lm_headline`: drops "
        f"{', '.join(lm_fp['headline_stopwords'])}; masks {len(lm_fp['headline_masks'])} "
        f"phrases): {_pct(lmh_zero)}. Headlines are short, so most carry no LM word.",
        "",
    ]

    # ---- FinBERT.
    fp32, int8 = parity["fp32"], parity["int8"]
    L += [f"## {SECTION_TITLES[2]}", ""]
    L += [
        f"- Model `{fb_fp['repo']}` revision `{fb_fp['revision'][:12]}`, exported to ONNX "
        f"(sha256 `{fb_fp['onnx_sha256'][:12]}...`, quantization `{fb_fp['quantization']}`), "
        f"`max_length` {fb_fp['max_length']}, onnxruntime {fb_fp['onnxruntime']}. "
        "Score = `p_pos - p_neg`.",
        f"- Parity against PyTorch fp32 on {_n(parity['n_titles'])} development headlines "
        f"(thresholds: p99 |diff| < {parity['thresholds']['p99_abs_diff']}, Pearson > "
        f"{parity['thresholds']['pearson']}):",
        "",
    ]
    L += _table(
        pd.DataFrame(
            {
                "ONNX": ["fp32 (canonical)", "dynamic int8 (rejected)"],
                "p99 abs diff": [
                    f"{fp32['p99_abs_diff']:.2g}"
                    if fp32["p99_abs_diff"] < 1e-3
                    else _f(fp32["p99_abs_diff"]),
                    _f(int8["p99_abs_diff"]),
                ],
                "max abs diff": [f"{fp32['max_abs_diff']:.2g}", _f(int8["max_abs_diff"])],
                "Pearson": [f"{fp32['pearson']:.6f}", _f(int8["pearson"])],
                "argmax agreement": [
                    _pct(fp32["argmax_agreement"]),
                    _pct(int8["argmax_agreement"]),
                ],
            }
        )
    )
    rng = parity["int8_variants_p99_range"]
    groups = parity["int8_single_group_p99"]
    L += [
        f"- Every int8 variant tried fails (p99 {rng[0]:.2f}-{rng[1]:.2f}). Quantizing one "
        "projection group at a time: "
        + "; ".join(f"{k} {v:.3f}" for k, v in groups.items())
        + ". These variant numbers come from scratch diagnostics and are not reproducible from "
        "the repo (only the default int8 row above is, through the slow parity test). See "
        "`docs/learning/quantization.md`.",
        "- Benchmark (fp32, titles/s, `results/finbert_benchmark.csv`):",
        "",
    ]
    b = bench[bench["precision"] == "fp32"].copy()
    b["order"] = np.where(
        b["sort_by_length"].astype(str).str.lower() == "true", "length-sorted", "unsorted"
    )
    piv = b.pivot_table(
        index=["threads", "batch_size"], columns="order", values="titles_per_s"
    ).reset_index()
    for c in ("unsorted", "length-sorted"):
        if c in piv:
            piv[c] = [_f(v, 1) for v in piv[c]]
    L += _table(piv.rename(columns={"batch_size": "batch"}))
    L += [
        f"- Real scoring (Task 10, {fb_m['threads']} threads, batch "
        f"{fb_m['batch_size']}, length-sorted chunks): the final run scored "
        f"{_n(fb_m['n_scored'])} headlines at **{_f(fb_m['titles_per_s'], 1)} titles/s**; the "
        f"cache holds {_n(fb_m['n_cached_after'])} with "
        f"{_n(fb_m['n_failed'])} failures. The cache resumed across every interruption "
        "without scoring a headline twice:",
        "",
    ]
    runs = pd.DataFrame(parity["runs"])
    if not runs.empty:
        runs["scored"] = [_n(v) for v in runs["scored"]]
        L += _table(runs.rename(columns={"titles_per_s": "titles/s (cumulative)"}))

    # ---- Agreement.
    L += [f"## {SECTION_TITLES[3]}", ""]
    h_dev = ag("headline", "lm_vs_finbert", ALL, DEV)
    p_dev = ag("panel", "lm_vs_finbert", ALL, DEV)
    lmh_dev = ag("headline", "lm_vs_lm_headline", ALL, DEV)
    d_all = dist[dist["source"] == ALL]
    w = d_all["n"] / d_all["n"].sum()
    shares = {k: float((d_all[f"lm_share_{k}"] * w).sum()) for k in ("neg", "zero", "pos")}
    L += [
        "- Headline level, pooled development: Spearman LM vs FinBERT "
        f"**{_f(h_dev['spearman'])}** (n = {_n(h_dev['n'])} headlines).",
        f"- **Ceiling.** LM is heavily tied (about {_pct(shares['neg'], 0)} negative, "
        f"{_pct(shares['zero'], 0)} zero and {_pct(shares['pos'], 0)} positive), so its average "
        "ranks take a handful of values. The highest Spearman any untied score can reach "
        "against it is `sd(LM mid-ranks) / sd(1..n)` = "
        f"**{_f(h_dev['ceiling'])}** on these headlines (reached by a score that orders like LM). "
        f"The observed {_f(h_dev['spearman'])} is "
        f"{_pct(h_dev['spearman'] / h_dev['ceiling'], 0)} of that ceiling.",
    ]
    nz = [
        (src, ag("headline", "lm_vs_finbert_lm_nonzero", src, DEV))
        for src in (ALL, ALL_EXT, NASDAQ)
    ]
    nz = [(src, r) for src, r in nz if r is not None]
    if nz:
        L += [
            "- Headlines where LM is non-zero (LM takes a side): Spearman LM vs FinBERT "
            + "; ".join(
                f"{_label(src)} **{_f(r['spearman'])}** (n = {_n(r['n'])})" for src, r in nz
            )
            + ". Most of the gap to 1 comes from the headlines LM scores 0."
        ]
    psrc = [(src, ag("panel", "lm_vs_finbert", src, DEV)) for src in (ALL_EXT, NASDAQ)]
    psrc = [(src, r) for src, r in psrc if r is not None]
    L += [
        "- Ticker-session level (`mean_score`), pooled development: "
        f"**{_f(p_dev['spearman'])}** (n = {_n(p_dev['n'])}; ceiling {_f(p_dev['ceiling'])})"
        + (
            "; by source (by-source panel): "
            + "; ".join(f"{_label(src)} {_f(r['spearman'])} (n = {_n(r['n'])})" for src, r in psrc)
            if psrc
            else ""
        )
        + ".",
        f"- LM vs `lm_headline` (headline level): {_f(lmh_dev['spearman'])}; the stoplist "
        "changes few headlines.",
        "",
    ]
    by = agree[(agree["pair"] == "lm_vs_finbert") & (agree["period"] != DEV)]
    years = sorted({int(p) for p in by["period"]})
    trows = []
    for y in years:
        row = {"year": y}
        for level, source, name in (
            ("headline", ALL, "headline pooled"),
            ("headline", ALL_EXT, "headline All_external"),
            ("headline", NASDAQ, "headline Nasdaq"),
            ("panel", ALL, "ticker-session pooled"),
        ):
            r = ag(level, "lm_vs_finbert", source, str(y))
            row[name] = "" if r is None else _f(r["spearman"])
        r = ag("headline", "lm_vs_finbert", ALL, str(y))
        row["headline ceiling"] = "" if r is None else _f(r["ceiling"])
        trows.append(row)
    if trows:
        L += [
            f"Spearman LM vs FinBERT by session year ({_label(ALL_EXT)} {partial or ''} is a "
            "partial year):",
            "",
        ]
        L += _table(pd.DataFrame(trows))
    L += [f"![Agreement by year]({rel['agreement']})", ""]
    for level, title, fb_name in (
        (
            "headline",
            "Headlines (pooled, development; FinBERT argmax label, neutral = zero)",
            "FinBERT",
        ),
        ("panel", "Ticker-sessions (pooled, development; sign of `mean_score`)", "FinBERT"),
    ):
        s = signs[signs["level"] == level]
        if s.empty:
            continue
        m = (
            s.pivot_table(index="lm", columns="finbert", values="n", aggfunc="sum")
            .reindex(index=SIGNS, columns=SIGNS)
            .fillna(0)
        )
        total = float(m.to_numpy().sum())
        tbl = pd.DataFrame({"LM \\ " + fb_name: list(SIGNS)})
        for c in SIGNS:
            tbl[c] = [f"{_n(m.loc[r, c])} ({_pct(m.loc[r, c] / total)})" for r in SIGNS]
        both = m.loc["neg", "neg"] + m.loc["pos", "pos"]
        opp = m.loc["neg", "pos"] + m.loc["pos", "neg"]
        L += [f"{title}:", ""]
        L += _table(tbl)
        L += [
            f"Same non-zero sign: {_pct(both / total)}; opposite signs: {_pct(opp / total)}; "
            f"both zero: {_pct(m.loc['zero', 'zero'] / total)}. Among items where both are "
            f"non-zero, the signs agree on {_pct(both / (both + opp)) if both + opp else 'n/a'}."
            + (
                " FinBERT means are never exactly zero, so its zero column is empty."
                if float(m["zero"].sum()) == 0
                else ""
            ),
            "",
        ]

    # ---- Distribution.
    L += [f"## {SECTION_TITLES[4]}", ""]
    L += [
        "Headline scores per session year and source (a headline counts once per year within a "
        f"source; pooled counts it once per year). {ae_note}, so its {ae_last_year} row is a "
        f"partial year and the pooled series is Nasdaq only after that.",
        "",
    ]
    show = dist.sort_values(["source", "year"]).copy()
    show = show.assign(source=[_label(s) for s in show["source"]])
    L += _table(
        pd.DataFrame(
            {
                "source": show["source"],
                "year": show["year"].astype(int),
                "n": [_n(v) for v in show["n"]],
                "LM mean": [_f(v) for v in show["lm_mean"]],
                "LM sd": [_f(v) for v in show["lm_sd"]],
                "LM zero": [_pct(v) for v in show["lm_share_zero"]],
                "FinBERT mean": [_f(v) for v in show["finbert_mean"]],
                "FinBERT sd": [_f(v) for v in show["finbert_sd"]],
                "pos": [_pct(v) for v in show["finbert_share_positive"]],
                "neg": [_pct(v) for v in show["finbert_share_negative"]],
                "neutral": [_pct(v) for v in show["finbert_share_neutral"]],
            }
        )
    )
    L += [f"![Distribution by year and source]({rel['distribution']})", ""]
    rule = (
        "a year-over-year change larger than 3 times the median absolute change of that series "
        "and larger than 0.02"
    )
    cols4 = (
        ("lm_mean", "LM mean", False),
        ("lm_share_zero", "LM share of zeros", True),
        ("finbert_mean", "FinBERT mean", False),
        ("finbert_share_neutral", "FinBERT neutral share", True),
    )
    flagged, flag_keys = [], set()
    for col, name, _ in cols4:
        nas_col = dist[dist["source"] == NASDAQ].set_index("year")[col]
        for source, y0, y1, v0, v1 in flag_jumps(dist, col):
            flag_keys.add((col, source, y1))
            text = f"{name}, {_label(source)}: {y0} {_f(v0)} -> {y1} {_f(v1)}"
            if source == ALL and y0 in nas_col.index and y1 in nas_col.index:
                text += f" (Nasdaq alone {_f(nas_col[y0])} -> {_f(nas_col[y1])})"
            if source == ALL and y0 >= ae_last_year:
                text += f" [composition change: {ae_note}]"
            flagged.append(text)
    L += [f"- Jump rule: {rule}."]
    if flagged:
        L += ["- **Flagged jumps:** " + "; ".join(flagged) + "."]
    else:
        L += ["- No year-over-year change meets the jump rule."]
    biggest = []
    for col, name in (("lm_mean", "LM mean"), ("finbert_mean", "FinBERT mean")):
        for source in (ALL_EXT, NASDAQ, ALL):
            g = dist[dist["source"] == source].sort_values("year")
            g = g[g["year"].diff() == 1].assign(delta=g[col].diff())
            if g.empty or g["delta"].isna().all():
                continue
            r = g.loc[g["delta"].abs().idxmax()]
            tag = "flagged" if (col, source, int(r["year"])) in flag_keys else "not flagged"
            biggest.append(
                f"{name}, {_label(source)} {int(r['year']) - 1}->{int(r['year'])} "
                f"{r['delta']:+.3f} ({tag})"
            )
    if biggest:
        L += ["- Largest year-over-year change per source and score: " + "; ".join(biggest) + "."]
    both = dist[dist["source"].isin([ALL_EXT, NASDAQ])]
    wide = both.pivot_table(
        index="year",
        columns="source",
        values=["lm_mean", "finbert_mean", "lm_share_zero", "finbert_share_neutral"],
    )
    if ALL_EXT in wide["lm_mean"] and NASDAQ in wide["lm_mean"]:
        overlap = wide.dropna()
        overlap = overlap[overlap.index < ae_last_year]
        if len(overlap):
            gaps = {
                c: float((overlap[(c, ALL_EXT)] - overlap[(c, NASDAQ)]).mean())
                for c in ("lm_mean", "finbert_mean", "lm_share_zero", "finbert_share_neutral")
            }
            L += [
                f"- File boundary: over {int(overlap.index.min())}-"
                f"{int(overlap.index.max())}, when both files are complete, All_external minus "
                f"Nasdaq averages {gaps['lm_mean']:+.3f} for the LM mean, "
                f"{gaps['finbert_mean']:+.3f} for the FinBERT mean, "
                f"{100 * gaps['lm_share_zero']:+.1f} points for the LM share of zeros and "
                f"{100 * gaps['finbert_share_neutral']:+.1f} points for the FinBERT neutral share. "
                "The two files carry different headline mixes, so a pooled series changes level "
                "when All_external stops even if neither source moves.",
            ]
    nas = dist[dist["source"] == NASDAQ].set_index("year")
    pooled = dist[dist["source"] == ALL].set_index("year")
    y0, y1 = ae_last_year, ae_last_year + 1
    if all(y in nas.index and y in pooled.index for y in (y0, y1)):
        moves = []
        for col, name, is_share in cols4:
            d_p = pooled.loc[y1, col] - pooled.loc[y0, col]
            d_n = nas.loc[y1, col] - nas.loc[y0, col]
            fmt = (lambda d: f"{100 * d:+.1f} points") if is_share else (lambda d: f"{d:+.3f}")
            tag = "flagged" if (col, ALL, y1) in flag_keys else "not flagged"
            moves.append(f"{name} pooled {fmt(d_p)} ({tag}; Nasdaq alone {fmt(d_n)})")
        L += [
            f"- Around {y0}: from {y0} to {y1} the pooled series loses All_external "
            f"({ae_note}). Pooled moves, flagged or not: " + "; ".join(moves) + ". Where the "
            "pooled move is larger than Nasdaq's own, the difference is composition, not a "
            "change in tone."
        ]
    L += [
        "- Consequence: any time-series use of the pooled signal must standardise within "
        "source (or per period, as the per-ticker abn_score already does over its own history) "
        "and report results per source and per period.",
        "",
    ]

    # ---- Date-stamp test.
    offs = {"hit_dm1": "D-1", "hit_d": "D", "hit_dp1": "D+1"}
    rx = reaction.copy()
    rx["peak"] = rx[list(offs)].idxmax(axis=1).map(offs)
    n_do = float(precision["n_date_only"].sum())
    n_all = float(precision["n"].sum())
    shift = shift_rep["shift"]
    L += [f"## {SECTION_TITLES[5]}", ""]
    L += [
        f"- {_pct(n_do / n_all)} of development-period headlines are date-only (no time of day; "
        "`results/tz_audit/time_precision.csv`), so the time zone of the rest cannot be "
        "identified and every stamp is treated as a date: news stamped D feeds the first session "
        "strictly after D.",
        "- Task 6 compared the sign of date-only headlines that describe a price move with the "
        "move at offsets D-1, D and D+1, pre-holdout only. It is a timestamp diagnostic, not a "
        "signal test; its hit rates are in `docs/data_notes.md` and are not repeated here. "
        "Offset with the highest hit rate:",
        "",
    ]
    L += _table(
        pd.DataFrame(
            {
                "pattern": rx["pattern"],
                "source": [_label(s) for s in rx["source_file"]],
                "period": rx["period"],
                "rows": [_n(v) for v in rx["n_dedup"]],
                "peak offset": rx["peak"],
            }
        )
    )
    L += [
        "- Reading (ruling 2026-12-03): no source stamps news before publication (that would "
        "peak at D+1). Nasdaq 2009-2019 may run up to one day late, which only makes the signal "
        "stale. The convention stays for both sources.",
        f"- Robustness file `sentiment_daily_shift.parquet`: {_n(shift['rows_shifted'])} Nasdaq "
        "date-only rows of 2009-2019 are assigned the session they would get one day later "
        f"({_n(shift['duplicates_dropped'])} duplicates dropped against "
        f"{_n(canon['duplicates_dropped'])} in the canonical build, *all years*). A -1 day shift "
        "is not built: "
        "it could move news before its publication.",
        "",
    ]

    # ---- Price fixes.
    st = ext["status"].value_counts()
    n_added = int(ext.loc[ext["status"] == "extended", "n_rows_added"].sum())
    L += [f"## {SECTION_TITLES[6]}", ""]
    L += [
        f"- Ingestion (Task 4, *all years*): {_n(prices['rows_read'])} price rows read, "
        f"{_n(prices['rows_rejected_nonpositive'])} ticker-days dropped for a non-positive "
        f"close/high/low/adj_close, {_n(prices['rows_open_set_nan'])} non-positive opens set to "
        f"NaN (day kept), {_n(prices['rows_rejected_nan'])} rows dropped for missing "
        f"values; {_n(prices['rows_written'])} written. No interpolation.",
        f"- Truncated FNSPID files (Task 5): {_n(st.get('extended', 0))} extended from Yahoo to "
        f"2021-12-31 ({_n(n_added)} rows), {_n(st.get('missing_on_yahoo', 0))} not on Yahoo "
        f"(stay truncated), {_n(st.get('not_needed', 0))} had left the index before the file "
        "ended. Returns on each file's first Yahoo row are invalid (adjustment basis changes).",
        "- Vendor splices: returns on "
        + ", ".join(d.isoformat() for d in vendor_splice_dates)
        + " are invalid for every file (FNSPID switches adjustment basis on those dates).",
        f"- Jump check against Yahoo: {_n(len(jumps))} flagged ticker-days on "
        f"{_n(jumps['ticker'].nunique())} tickers; {_n(len(jump_missing))} tickers have no Yahoo "
        "reference. Reference mismatch (Yahoo disagrees with FNSPID on a large share of the "
        "compared days, so the Yahoo series may follow another instrument in some period): "
        + ", ".join(
            f"{t} ({_pct(r)} of days flagged)"
            for t, r in zip(mismatch["ticker"].astype(str), mismatch["flag_rate"], strict=True)
        )
        + ".",
        "- None of this touches the scores: the scoring step reads headlines only. It matters for "
        "Plan 3, which joins the panel to returns.",
        "",
    ]

    # ---- Plan 3/4.
    def abn_line(method: str) -> str:
        if method not in abn.index:
            return f"{method}: n/a"
        r = abn.loc[method]
        return (
            f"{method}: NaN {_pct(r['share_nan'])}, max |abn_score| {r['max_abs']:.1f}, "
            f"p99 {r['p99_abs']:.2f}, |abn_score| > 5 on {_pct(r['share_abs_gt_5'], 2)} of valid "
            "rows"
        )

    L += [f"## {SECTION_TITLES[7]}", ""]
    L += [
        "- **abn_score tails.** LM ticker-session means are nearly discrete, so a nearly flat "
        "history gives a tiny std and very large z-scores (a std of exactly 0 gives NaN). "
        "Development panel: "
        + "; ".join(abn_line(m) for m in METHODS)
        + ". Plan 3 should winsorize abn_score or floor the std.",
        f"- **Window age.** The {WINDOW}-news-session baseline has no age cap; for sparse "
        "tickers it reaches back years. Development, LM: "
        f"{_pct(abn.loc['lm', 'n_baseline_gt_2y'] / abn.loc['lm', 'n_valid'])} of valid rows "
        f"({_n(abn.loc['lm', 'n_baseline_gt_2y'])} of {_n(abn.loc['lm', 'n_valid'])}) have a "
        "baseline older than 2 years (oldest baseline session more than 730 days before t), "
        f"and {_n(abn.loc['lm', 'n_after_gap_gt_1y'])} follow a gap of more than a year without "
        "news. Cap the window by age or report the baseline span.",
        "- **Per-source and per-period reporting.** The sources differ in level and mix (see "
        "Distribution); report results per source (by-source panel) and per period (2009-2019, "
        "2020, 2021).",
        "- **+1 day shift robustness.** Rerun on `sentiment_daily_shift.parquet`. Never a -1 day "
        "shift in tradable results: it can leak information.",
        f"- **Filter variants.** n<=3 without rescue and no filter need about "
        f"{var['max3']['finbert_hours_at_rate']:.1f} h and "
        f"{var['nofilter']['finbert_hours_at_rate']:.1f} h of FinBERT; "
        "LM is seconds.",
        "- **lm_headline** as a robustness check next to pure LM (canonical).",
        "- **Reference mismatch per period** (TT and the other mismatch tickers): check which "
        "instrument the price file follows in each period before using its returns.",
        "- **Cluster bootstrap** by date for the reaction-test intervals (one headline sits on "
        "several tickers and same-day rows are correlated).",
        "- **LM vs FinBERT.** The two scores agree only moderately (see Agreement); Plan 3 should "
        "test them separately rather than averaging them.",
        "",
    ]

    out = Path(out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")  # not in results/: the report


__all__ = [
    "FIG_NAMES",
    "PARITY_RECORD",
    "REQUIRED_ARTIFACTS",
    "SECTION_TITLES",
    "agreement_table",
    "collect_scoring_inputs",
    "coverage_table",
    "distribution_table",
    "finbert_label",
    "flag_jumps",
    "headline_frame",
    "render_scoring_report",
    "sign_label",
    "sign_matrix",
    "spearman",
]
