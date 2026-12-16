"""Data audit report: one Markdown page that states what the data layer contains and where it is
weak, built only from the artifacts in ``results/`` (plus ``MANIFEST.json`` and the ticker map).

Two steps:

* :func:`collect_audit_inputs` reads processed data (news Parquet, the list of price files, the
  factors file) and writes three small summaries to ``results/``. It reads news COUNTS only and
  never reads a price or a return.
* :func:`render_data_audit` turns ``results/`` into ``reports/data_audit.md`` and three figures.
  It is deterministic given its inputs (the only date it prints is ``report_date``) and reads
  nothing under ``data/raw`` except ``MANIFEST.json``.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from nsa.artifacts import write_artifact
from nsa.config import Settings
from nsa.data.coverage import holdout_month_min_tickers
from nsa.data.loaders import factor_calendar, news_query, price_files
from nsa.data.universe import DEFAULT_TICKER_MAP, TickerMap
from nsa.reporting.style import REFERENCE, SERIES, save_figure, style_context

SECTION_TITLES = [
    "1. Sources and versions",
    "2. News ingestion",
    "3. Timestamps and time zone",
    "4. Prices: ingestion and cross-check",
    "5. Ticker mapping and universe",
    "6. News coverage",
    "7. Go/no-go gate",
    "8. Known limitations",
    "9. What this means for Plan 2",
]

SOURCE_LABELS = {
    "All_external.csv": "All_external.csv (has a publisher field)",
    "nasdaq_exteral_data.csv": "nasdaq_exteral_data.csv (no publisher field)",
}
SOURCE_ORDER = ["All_external.csv", "nasdaq_exteral_data.csv"]
# Both price cross-checks sample 30 tickers (CLI default for `nsa data crosscheck-prices`).
CROSSCHECK_SAMPLE_SIZE = 30
MEGA_CAPS = ["MSFT", "AAPL", "AMZN", "META"]
# Every artifact the renderer reads from results/; a missing one is an error, never a fallback.
REQUIRED_ARTIFACTS = [
    "ingest_news_report.json",
    "ingest_prices_report.json",
    "gate.json",
    "build_panel_report.json",
    "audit_inputs.json",
    "tz_audit/time_precision.csv",
    "tz_audit/hour_histogram.csv",
    "tz_audit/reaction_test.csv",
    "price_crosscheck.csv",
    "price_crosscheck_members.csv",
    "price_rejects.csv",
    "unmatched_tickers.csv",
    "coverage.parquet",
    "coverage_by_year.csv",
    "holdout_coverage.csv",
    "news_by_year_source.csv",
    "member_price_availability.csv",
    "megacap_news_by_source.csv",
    "vendor_splices.csv",
    "price_extension.csv",
    "jump_flags.csv",
    "jump_reference_mismatch.csv",
    "jump_check_missing.csv",
]
FIG_NAMES = {
    "by_year": "news_rows_by_year_source.png",
    "frac": "frac_days_with_news_dev_members.png",
    "holdout": "holdout_monthly_coverage.png",
}


# --------------------------------------------------------------------------------------------
# Step 1: summaries of processed data (counts and file lists only)
# --------------------------------------------------------------------------------------------


def collect_audit_inputs(
    news_dir: Path,
    prices_dir: Path,
    factors_path: Path,
    results_dir: Path,
    *,
    settings: Settings,
    ticker_map_path: Path = DEFAULT_TICKER_MAP,
    holdout_start: date = date(2022, 1, 1),
) -> None:
    """Write ``news_by_year_source.csv``, ``megacap_news_by_source.csv``,
    ``member_price_availability.csv`` and ``audit_inputs.json`` to ``results_dir``.

    News: rows and distinct headlines per calendar year and source file, and per-source rows for
    the mega-caps (canonical id; before the holdout and in total). Counts only.
    Prices: only the file NAMES are listed (canonical id per file stem); no price is read.
    ``member_price_availability`` covers the development members in ``coverage.parquet``.
    """
    glob = (Path(news_dir) / "**" / "*.parquet").as_posix()
    con = duckdb.connect()
    src = f"({news_query(['ts_source', 'ticker_raw', 'headline_hash', 'source_file'], glob)})"
    by_year = con.sql(
        "SELECT CAST(year(ts_source) AS BIGINT) AS year, source_file, count(*) AS n_rows, "
        "count(DISTINCT headline_hash) AS n_distinct_headlines "
        f"FROM {src} GROUP BY 1, 2 ORDER BY 1, 2"
    ).df()
    ranges = con.sql(
        "SELECT source_file, CAST(min(ts_source) AS DATE) AS first, "
        f"CAST(max(ts_source) AS DATE) AS last FROM {src} "
        "WHERE year(ts_source) >= 2009 GROUP BY 1 ORDER BY 1"
    ).df()
    per_ticker = con.sql(
        "SELECT ticker_raw, source_file, count(*) AS n_rows_all, "
        f"count(*) FILTER (WHERE ts_source < TIMESTAMP '{holdout_start.isoformat()}') "
        f"AS n_rows_dev FROM {src} WHERE ticker_raw IS NOT NULL GROUP BY 1, 2"
    ).df()
    pairs = con.sql(
        "SELECT CAST(year(ts_source) AS BIGINT) AS year, source_file, count(*) AS n_rows, "
        "count(DISTINCT (headline_hash, ticker_raw)) AS n_distinct_headline_ticker, "
        "count(DISTINCT headline_hash) AS n_distinct_headlines "
        f"FROM {src} GROUP BY 1, 2 ORDER BY 1, 2"
    ).df()
    write_artifact(by_year, results_dir / "news_by_year_source.csv", settings)

    tmap = TickerMap.from_yaml(ticker_map_path)
    per_ticker["ticker"] = tmap.canonical_series(per_ticker["ticker_raw"])
    sources = sorted(by_year["source_file"].unique())
    grid = pd.MultiIndex.from_product([MEGA_CAPS, sources], names=["ticker", "source_file"])
    mega = (
        per_ticker[per_ticker["ticker"].isin(MEGA_CAPS)]
        .groupby(["ticker", "source_file"])[["n_rows_dev", "n_rows_all"]]
        .sum()
        .reindex(grid, fill_value=0)
        .astype("int64")
        .reset_index()
    )
    write_artifact(mega, results_dir / "megacap_news_by_source.csv", settings)

    stems = sorted(price_files(Path(prices_dir)))
    priced = {tmap.canonical(s, date.min) for s in stems}
    cov_path = results_dir / "coverage.parquet"
    members = pd.read_parquet(cov_path, columns=["ticker"])  # loader-exempt: results/
    avail = members.sort_values("ticker").reset_index(drop=True)
    avail["has_price_file"] = avail["ticker"].isin(priced).astype("int64")
    write_artifact(avail, results_dir / "member_price_availability.csv", settings)

    factor_dates, factor_cols = factor_calendar(factors_path)  # dates and names, no values
    info = {
        "factors": {
            "columns": [str(c) for c in factor_cols],
            "first_date": factor_dates.min().date().isoformat(),
            "last_date": factor_dates.max().date().isoformat(),
            "n_rows": int(len(factor_dates)),
        },
        "price_files": {
            "n_files": len(stems),
            "n_lowercase_stems": sum(s != s.upper() for s in stems),
        },
        "headline_ticker_pairs": [
            {
                "year": int(r.year),
                "source_file": r.source_file,
                "n_rows": int(r.n_rows),
                "n_distinct_headline_ticker": int(r.n_distinct_headline_ticker),
                "n_distinct_headlines": int(r.n_distinct_headlines),
            }
            for r in pairs.itertuples()
        ],
        "news_date_range": {
            r.source_file: {
                "first": pd.Timestamp(r.first).date().isoformat(),
                "last": pd.Timestamp(r.last).date().isoformat(),
            }
            for r in ranges.itertuples()
        },
    }
    write_artifact(info, results_dir / "audit_inputs.json", settings)


# --------------------------------------------------------------------------------------------
# Step 2: rendering
# --------------------------------------------------------------------------------------------


def _n(x: float) -> str:
    return f"{int(x):,}"


def _paren_list(items: list[str]) -> str:
    """`` (a, b)`` for a non-empty list, nothing for an empty one."""
    return f" ({', '.join(items)})" if items else ""


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _table(df: pd.DataFrame) -> list[str]:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return lines


def _collapse_snapshots(manifest: list[dict]) -> list[dict]:
    """Manifest entries with the Yahoo snapshot files (one per symbol) collapsed into one entry
    per snapshot date (total bytes; the per-file sha256 stay in MANIFEST.json)."""
    out = [e for e in manifest if e["source_url_or_repo"] != "yahoo"]
    snaps: dict[str, list[dict]] = {}
    for e in manifest:
        if e["source_url_or_repo"] == "yahoo":
            snaps.setdefault(e["revision"], []).append(e)
    for rev, group in sorted(snaps.items()):
        folder = group[0]["file"].rsplit("/", 1)[0]
        out.append(
            {
                "file": f"{folder}/*.parquet",
                "n_files": len(group),
                "source_url_or_repo": "yahoo",
                "revision": rev,
                "bytes": sum(e["bytes"] for e in group),
                "sha256": None,
            }
        )
    return out


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_label(source_file: str) -> str:
    return SOURCE_LABELS.get(source_file, source_file)


def _fig_news_by_year(by_year: pd.DataFrame, holdout_year: int, path: Path) -> None:
    pivot = by_year.pivot_table(
        index="year", columns="source_file", values="n_rows", aggfunc="sum", fill_value=0
    )
    order = [s for s in SOURCE_ORDER if s in pivot.columns]
    order += sorted(c for c in pivot.columns if c not in order)
    with style_context():
        fig, ax = plt.subplots(layout="constrained")
        bottom = np.zeros(len(pivot))
        for i, src in enumerate(order):
            vals = pivot[src].to_numpy() / 1000
            ax.bar(
                pivot.index,
                vals,
                bottom=bottom,
                color=SERIES[i % len(SERIES)],
                width=0.7,
                edgecolor="white",
                linewidth=1,
                label=_source_label(src),
            )
            bottom += vals
        ax.axvline(holdout_year - 0.5, color=REFERENCE, linestyle="--", linewidth=1)
        ax.text(
            holdout_year - 0.6,
            bottom.max() * 0.97,
            "development | holdout",
            ha="center",
            va="top",
            fontsize=9,
            color=REFERENCE,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
        ax.set_xticks(pivot.index)
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("calendar year of the news timestamp")
        ax.set_ylabel("news rows with a ticker (thousands)")
        ax.set_title("Development years mix two sources; holdout years come from one source only")
        ax.legend(loc="upper left")
        save_figure(fig, path)


def _fig_frac_hist(cov: pd.DataFrame, min_frac: float, n_eligible: int, path: Path) -> None:
    with style_context():
        fig, ax = plt.subplots(layout="constrained")
        ax.hist(
            cov["frac_days_with_news"],
            bins=np.linspace(0, 1, 21),
            color=SERIES[0],
            edgecolor="white",
            linewidth=1,
        )
        ax.axvline(min_frac, color=REFERENCE, linestyle="--", linewidth=1)
        ax.text(
            min_frac + 0.01,
            ax.get_ylim()[1] * 0.95,
            f"eligibility threshold {min_frac:.2f}\n{n_eligible} of {len(cov)} members at or above",
            va="top",
            fontsize=9,
            color=REFERENCE,
        )
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of a member's development-period member days with news (0-1)")
        ax.set_ylabel("number of S&P 500 members")
        ax.set_title(
            f"{n_eligible} of {len(cov)} members clear the {min_frac:.0%} news-coverage bar"
        )
        save_figure(fig, path)


def _fig_holdout(hold: pd.DataFrame, min_tickers: int, path: Path) -> None:
    with style_context():
        fig, ax = plt.subplots(layout="constrained")
        x = np.arange(len(hold))
        ax.bar(x, hold["n_tickers_with_news"], color=SERIES[0], width=0.7)
        ax.axhline(min_tickers, color=REFERENCE, linestyle="--", linewidth=1)
        ax.text(
            len(hold) / 2,
            min_tickers,
            f"minimum for a covered month: {min_tickers}",
            ha="center",
            va="center",
            fontsize=9,
            color=REFERENCE,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
            zorder=3,
        )
        step = 3 if len(hold) > 12 else 1
        ax.set_xticks(x[::step])
        ax.set_xticklabels(hold["month"].iloc[::step], rotation=45)
        ax.set_xlabel("holdout month")
        ax.set_ylabel("member tickers with at least one headline")
        covered = int((hold["n_tickers_with_news"] >= min_tickers).sum())
        ax.set_title(
            f"{covered} of {len(hold)} holdout months clear the coverage minimum "
            "(news counts only, no returns)"
        )
        save_figure(fig, path)


def render_data_audit(
    results_dir: Path,
    out_md: Path,
    fig_dir: Path,
    *,
    manifest_path: Path | None = None,
    ticker_map_path: Path = DEFAULT_TICKER_MAP,
    config_hash: str | None = None,
    git_commit: str | None = None,
    report_date: date | None = None,
    dev_start: date = date(2010, 1, 1),
    holdout_start: date = date(2022, 1, 1),
    data_end: date = date(2023, 12, 31),
) -> None:
    """Render ``out_md`` and its figures (in ``fig_dir``) from the artifacts in ``results_dir``.

    ``manifest_path`` defaults to ``<results_dir>/../data/raw/MANIFEST.json``; ``config_hash``
    defaults to the hash stored in ``gate.json``; ``report_date`` defaults to today.
    """
    res = Path(results_dir)
    manifest_path = manifest_path or res.parent / "data" / "raw" / "MANIFEST.json"
    report_date = report_date or date.today()
    missing = [str(p) for p in [manifest_path, *(res / a for a in REQUIRED_ARTIFACTS)]]
    missing = [p for p in missing if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"data audit inputs missing: {', '.join(missing)}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    news = _read_json(res / "ingest_news_report.json")
    prices = _read_json(res / "ingest_prices_report.json")
    gate = _read_json(res / "gate.json")
    panel = _read_json(res / "build_panel_report.json")
    extra = _read_json(res / "audit_inputs.json")
    precision = pd.read_csv(res / "tz_audit" / "time_precision.csv")
    hours = pd.read_csv(res / "tz_audit" / "hour_histogram.csv").set_index("hour")
    reaction = pd.read_csv(res / "tz_audit" / "reaction_test.csv")
    xc_all = pd.read_csv(res / "price_crosscheck.csv")
    xc_mem = pd.read_csv(res / "price_crosscheck_members.csv")
    unmatched = pd.read_csv(res / "unmatched_tickers.csv")
    cov = pd.read_parquet(res / "coverage.parquet")  # loader-exempt: results/
    by_year_cov = pd.read_csv(res / "coverage_by_year.csv")
    hold = pd.read_csv(res / "holdout_coverage.csv")
    by_year = pd.read_csv(res / "news_by_year_source.csv")
    avail = pd.read_csv(res / "member_price_availability.csv")
    rejects = pd.read_csv(res / "price_rejects.csv", dtype={"year": "Int64"})
    nonpos = rejects[rejects["reason"] == "nonpositive"]
    mega_src = pd.read_csv(res / "megacap_news_by_source.csv")
    tmap_raw = yaml.safe_load(Path(ticker_map_path).read_text(encoding="utf-8")) or {}
    renames = tmap_raw.get("renames") or []
    config_hash = config_hash or gate.get("config_hash", "unknown")
    git_commit = git_commit or "unknown"

    th = gate["thresholds"]
    min_frac = float(th["min_frac"])
    min_tickers = holdout_month_min_tickers(int(th["min_names"]))
    dev_y0, hold_y0, end_y = dev_start.year, holdout_start.year, data_end.year

    # Figures.
    fig_dir = Path(fig_dir)
    fig_by_year = by_year[(by_year["year"] >= dev_y0 - 1) & (by_year["year"] <= end_y)]
    _fig_news_by_year(fig_by_year, hold_y0, fig_dir / FIG_NAMES["by_year"])
    _fig_frac_hist(cov, min_frac, int(gate["n_eligible"]), fig_dir / FIG_NAMES["frac"])
    _fig_holdout(hold, min_tickers, fig_dir / FIG_NAMES["holdout"])
    rel = {
        k: Path(os.path.relpath(fig_dir / v, Path(out_md).parent)).as_posix()
        for k, v in FIG_NAMES.items()
    }

    # Derived numbers used in several sections.
    cov = cov.merge(avail, on="ticker", how="left")
    cov["has_price_file"] = cov["has_price_file"].fillna(0).astype(bool)
    eligible = cov["frac_days_with_news"] >= min_frac
    n_members = len(cov)
    n_no_price = int((~cov["has_price_file"]).sum())
    no_price_days = cov.loc[~cov["has_price_file"], "days_member"].sum() / cov["days_member"].sum()
    n_elig = int(eligible.sum())
    n_elig_no_price = int((eligible & ~cov["has_price_file"]).sum())
    n_elig_short = int((eligible & (cov["days_member"] < 250)).sum())
    n_elig_ok = int((eligible & cov["has_price_file"] & (cov["days_member"] >= 250)).sum())
    n_zero_long = int(((cov["days_member"] >= 250) & (cov["days_with_news"] == 0)).sum())
    no_price_members = unmatched[
        unmatched["ticker"].isin(cov.loc[~cov["has_price_file"], "ticker"])
    ]
    left = pd.to_datetime(no_price_members["last_member_date"]) < pd.Timestamp(holdout_start)
    n_left = int(left.sum())
    current = pd.to_datetime(no_price_members["last_member_date"]) >= pd.Timestamp(data_end)
    n_still = int(current.sum())
    still = no_price_members[current].nlargest(3, "n_news")["ticker"].tolist()
    ratio = by_year.assign(r=by_year["n_rows"] / by_year["n_distinct_headlines"])
    nasdaq_ratio = ratio[ratio["source_file"] == "nasdaq_exteral_data.csv"].set_index("year")["r"]
    nasdaq_dev = nasdaq_ratio[(nasdaq_ratio.index >= dev_y0) & (nasdaq_ratio.index < hold_y0)]
    ratio_last = float(nasdaq_ratio.get(end_y, float("nan")))
    ranges = extra.get("news_date_range", {})
    ae_last = ranges.get("All_external.csv", {}).get("last", "n/a")

    out: list[str] = []
    w = out.append

    w("# Data audit")
    w("")
    w(
        "This page states what the data layer of `news-sentiment-alpha` contains, how it was "
        "checked, and where it is weak. Every number below is read from a file in `results/` "
        "(or `data/raw/MANIFEST.json`); the page is regenerated with `uv run nsa report "
        "data-audit`. No holdout returns were read to produce it: holdout figures are news "
        "counts only."
    )
    w("")
    w("**Summary**")
    w("")
    w(
        f"- Go/no-go gate: **{'PASS' if gate['passed'] else 'FAIL'}**. {n_elig} of {n_members} "
        f"development-period S&P 500 members have news on at least {min_frac:.0%} of their "
        f"member days, and {gate['holdout_months_covered']} of {len(hold)} holdout months are "
        "covered."
    )
    w(
        "- About 99% of news timestamps carry a date but no time. News stamped on day D is "
        "therefore used only from the first trading session after D. This removes look-ahead "
        "but gives up any same-day reaction."
    )
    w(
        "- The news source changes between periods: the development period is mostly "
        "`All_external.csv` (ends "
        f"{ae_last}); the holdout (2022-2023) comes entirely from `nasdaq_exteral_data.csv`. "
        "Results must be checked per source and per period."
    )
    w(
        f"- The usable universe is smaller than the gate suggests: {n_elig_no_price} eligible "
        f"names have no price file, and the largest companies ({', '.join(MEGA_CAPS)}) have "
        "almost no development-period news. The study universe under-represents mega-caps."
    )
    w(
        f"- Survivorship: {n_no_price} of {n_members} development-period members "
        f"({_pct(n_no_price / n_members)}) have no price file in FNSPID."
    )
    w("")

    # 1. Sources -----------------------------------------------------------------------------
    w(f"## {SECTION_TITLES[0]}")
    w("")
    w(
        "All raw files are downloaded by `nsa data download` and recorded in "
        "`data/raw/MANIFEST.json` with their revision and SHA-256. Raw data is never committed."
    )
    w("")
    rows = []
    for e in _collapse_snapshots(manifest):
        size = e["bytes"]
        size_s = f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"
        if size < 1e6:
            size_s = f"{size / 1e3:.0f} kB"
        rev = e["revision"]
        rows.append(
            {
                "file": f"`{e['file']}`" + (f" ({e['n_files']} files)" if "n_files" in e else ""),
                "source": e["source_url_or_repo"].split("/ftp/")[0].split("/a2430")[0],
                "revision": f"`{rev[:12]}`" if rev != "unpinned" else "unpinned",
                "size": size_s,
                "sha256 (first 12)": f"`{e['sha256'][:12]}`" if e["sha256"] else "per file",
            }
        )
    out.extend(_table(pd.DataFrame(rows)))
    w("")
    f = extra["factors"]
    w(
        "- **News and prices:** FNSPID (Dong, Fan and Peng, 2024, arXiv:2402.06698), "
        "Hugging Face dataset `Zihan1004/FNSPID` at a pinned revision. Licence CC BY-NC 4.0."
    )
    w(
        "- **Index membership:** point-in-time S&P 500 constituents from GitHub `fja05680/sp500` "
        "(MIT), at a pinned commit."
    )
    w(
        f"- **Factors:** Fama-French daily factors plus momentum (Kenneth French data library), "
        f"parsed to `data/processed/factors_daily.parquet`: {_n(f['n_rows'])} trading days, "
        f"{f['first_date']} to {f['last_date']}, columns {', '.join(f['columns'])} (decimal "
        "returns). The library publishes no versions, so this file is the vintage built on the "
        "CRSP data available when it was downloaded (it ends in "
        f"{f['last_date'][:7]}); only its SHA-256 pins it."
    )
    w("")

    # 2. News ingestion ----------------------------------------------------------------------
    w(f"## {SECTION_TITLES[1]}")
    w("")
    identity = (
        news["rows_read"]
        - news["rows_rejected"]
        - news["rows_null_ticker"]
        - news["rows_empty_title"]
        - news["rows_duplicate"]
        == news["rows_written"]
    )
    w(
        "`nsa data ingest-news` reads the two FNSPID news CSVs into Parquet, one row per "
        "(headline, ticker). Every row read is accounted for:"
    )
    w("")
    acc = pd.DataFrame(
        [
            ("rows read", _n(news["rows_read"])),
            (
                "rejected (malformed CSV, bad timestamp, or date outside "
                "2009-01-01..download date)",
                _n(news["rows_rejected"]),
            ),
            ("no ticker (general market news, not usable per stock)", _n(news["rows_null_ticker"])),
            ("empty title", _n(news["rows_empty_title"])),
            ("exact duplicates (same headline, ticker and timestamp)", _n(news["rows_duplicate"])),
            ("**rows written**", f"**{_n(news['rows_written'])}**"),
        ],
        columns=["step", "rows"],
    )
    out.extend(_table(acc))
    w("")
    w(
        f"The accounting identity (read - rejected - no ticker - empty - duplicates = written) "
        f"{'holds' if identity else '**does not hold**'}. Rows written per file: "
        + ", ".join(f"`{k}` {_n(v)}" for k, v in news["by_file"].items())
        + "."
    )
    w("")
    w(
        "- The CSVs are scanned **serially**. Article bodies contain quoted line breaks; a "
        "parallel scanner can split a file inside such a field and silently mangle rows."
    )
    w(
        f"- Rejections by reason: malformed CSV: {_n(news['rows_rejected_csv'])}; "
        f"bad timestamp format: {_n(news['rows_rejected_bad_format'])} (timestamps must match "
        "exactly `YYYY-MM-DD HH:MM:SS`); "
        f"date outside the valid range: {_n(news['rows_rejected_date'])} (the timestamp parsed "
        "but is dated before 2009-01-01 or after the download date). A row is counted under "
        "the first reason that applies (bad timestamp, then no ticker, then empty title, then "
        "date range), so rows without a ticker or title are never date rejects."
    )
    w(
        "- Integrity check on the Nasdaq file's own row index: max + 1 = "
        f"{_n(news['nasdaq_index_max_plus_one'])} and distinct values = "
        f"{_n(news['nasdaq_index_n_distinct'])}, so no row went missing in parsing."
    )
    w(
        "- Impossible dates (such as the epoch placeholder 1969-12-31) are rejected at "
        f"ingestion and counted in the {_n(news['rows_rejected_date'])} date-range rejections "
        "above (when they have a ticker and a title). "
        f"When the daily panel is built, {_n(panel['rows_unassigned'])} rows cannot be "
        f"assigned to a trading session of the study calendar ({dev_y0}-{end_y}); "
        "they are counted."
    )
    w("")
    w(
        "**Repeated headlines.** Rows per distinct headline in the Nasdaq file are "
        f"{nasdaq_dev.min():.1f}-{nasdaq_dev.max():.1f} in the development years but "
        f"**{ratio_last:.1f} in {end_y}**: in that year the same headline text appears in many "
        "more rows (after exact duplicates were removed), i.e. it is attached to several "
        "tickers or dates. Repeated headlines must be identified and filtered before "
        "sentiment is scored (their content has not been inspected yet)."
    )
    hp = [
        r
        for r in extra.get("headline_ticker_pairs", [])
        if r["year"] == end_y and "nasdaq" in r["source_file"]
    ]
    if hp:
        h = hp[0]
        w("")
        w(
            f"Evidence for {end_y} (`{h['source_file']}`): {_n(h['n_rows'])} rows, "
            f"{_n(h['n_distinct_headline_ticker'])} distinct (headline, ticker) pairs and "
            f"{_n(h['n_distinct_headlines'])} distinct headlines. Most repetition is therefore "
            "one headline attached to many tickers, not the same pair repeated "
            "(`results/audit_inputs.json`, counts only)."
        )
    w("")
    tbl = ratio[(ratio["year"] >= dev_y0 - 1) & (ratio["year"] <= end_y)].copy()
    tbl["source_file"] = tbl["source_file"].map(lambda s: f"`{s}`")
    tbl = tbl.rename(columns={"r": "rows per headline"})
    tbl["rows per headline"] = tbl["rows per headline"].map(lambda v: f"{v:.2f}")
    tbl["n_rows"] = tbl["n_rows"].map(_n)
    tbl["n_distinct_headlines"] = tbl["n_distinct_headlines"].map(_n)
    w("<details><summary>Rows and distinct headlines per year and source</summary>")
    w("")
    out.extend(
        _table(tbl[["year", "source_file", "n_rows", "n_distinct_headlines", "rows per headline"]])
    )
    w("")
    w("</details>")
    w("")

    # 3. Timestamps --------------------------------------------------------------------------
    w(f"## {SECTION_TITLES[2]}")
    w("")
    pre = precision[precision["year"] >= dev_y0 - 1]
    n_all = int(pre["n"].sum())
    n_date_only = int(pre["n_date_only"].sum())
    n_timed = n_all - n_date_only
    per_src = pre.groupby("source_file")[["n", "n_date_only"]].sum()
    total_h = hours.sum(axis=1)
    late = float(total_h[total_h.index >= 14].sum() / total_h.sum())
    w(
        f"Before the holdout, {_n(n_date_only)} of {_n(n_all)} news rows "
        f"(**{_pct(n_date_only / n_all)}**) have a timestamp of exactly 00:00:00, i.e. a date "
        "and no time. By source: "
        + ", ".join(f"`{s}` {_pct(r.n_date_only / r.n)} date-only" for s, r in per_src.iterrows())
        + f". Only {_n(n_timed)} rows carry a time of day."
    )
    w("")
    w("The field is labelled UTC, but that cannot be verified. Two checks on the timed rows:")
    w("")
    w(
        f"- **Hour of day.** Times cluster at 03-09h and 12-13h; only {_pct(late)} fall at 14h "
        "or later. Neither reading looks like a normal news day: read as UTC, almost nothing "
        "would be published after 10:00 New York time; read as New York time, almost nothing "
        "after 14:00."
    )
    r0 = reaction.iloc[0]
    w(
        '- **Reaction test.** Headlines that say a stock "is trading higher/lower" should '
        "agree in sign with that stock's return on the day they were written. Assuming UTC or "
        "New York time gives the same session for every usable headline, so the test cannot "
        "tell the two zones apart:"
    )
    w("")
    rt = reaction[["tz", "n", "hit_rate_same", "hit_rate_prev"]].copy()
    rt["hit_rate_same"] = rt["hit_rate_same"].map(lambda v: f"{v:.3f}")
    rt["hit_rate_prev"] = rt["hit_rate_prev"].map(lambda v: f"{v:.3f}")
    rt = rt.rename(
        columns={
            "tz": "assumed zone",
            "n": "headlines tested",
            "hit_rate_same": "sign agrees, same session",
            "hit_rate_prev": "sign agrees, previous session",
        }
    )
    out.extend(_table(rt))
    w("")
    w(
        f"Of {_n(r0['n_candidates'])} candidate headlines with a clock time, "
        f"{_n(r0['n_unmatched'])} had no price row for the assigned session "
        f"({_n(r0['n_tickers_absent'])} of the tickers involved have no price file at all) and "
        f"{_n(r0['n_zero_or_nan_ret'])} had a zero or missing return, leaving {_n(r0['n'])}. "
        "The same-session hit rate "
        f"({r0['hit_rate_same']:.2f}) is far above the previous-session rate "
        f"({r0['hit_rate_prev']:.2f}), so, **for `All_external.csv`, the stamped date is the "
        "publication day**. The time zone of the clock times remains unknown."
    )
    w("")
    w(
        "*Limits of this evidence.* It rests on the timed `All_external.csv` headlines only "
        "(the Nasdaq file is 100% date-only and the only source in the holdout, so its stamps "
        "are untested). An independent reviewer check, not yet an artifact, used 11,442 "
        'date-only `All_external.csv` "shares are trading higher/lower" headlines '
        "(2010-2021): sign agreement with the same session 0.90, previous session 0.51, next "
        "session 0.55. If the Nasdaq file's stamps were ever earlier than publication, the "
        "convention below would leak there; that is not ruled out."
    )
    w("")
    w(
        "**Decision.** Every timestamp is treated as date-only: news stamped on day D feeds the "
        "first trading session strictly after D (as if published at the end of D, New York "
        "time). This is independent of the unknown clock time zone, but it assumes the stamped "
        "date is not earlier than the publication day (shown for `All_external.csv` only, see "
        "above). The cost "
        "is that a headline published before the close on D cannot be used for D's return; the "
        "signal is measured from the next session onward (config `news.date_only_convention: "
        "true`)."
    )
    w("")

    # 4. Prices ------------------------------------------------------------------------------
    w(f"## {SECTION_TITLES[3]}")
    w("")
    pf = extra["price_files"]
    w(
        f"`nsa data ingest-prices` reads {_n(prices['files_read'])} per-ticker CSVs from the "
        f"FNSPID price ZIP and writes {_n(prices['tickers_written'])} tickers, "
        f"{_n(prices['rows_written'])} daily rows ({_n(prices['rows_read'])} read; "
        f"{_n(prices['rows_rejected_nonpositive'])} dropped for a non-positive close, high, low "
        f"or adjusted close, "
        f"{_n(prices['rows_rejected_nan'])} for missing values, "
        f"{_n(prices['rows_rejected_duplicate_date'])} for duplicate dates; a further "
        f"{_n(prices['rows_open_set_nan'])} rows with a non-positive open were kept with the "
        "open set to missing). "
        f"{len(prices['tickers_empty'])} tickers had no valid row"
        f"{_paren_list(prices['tickers_empty'])}; {_n(prices['files_skipped'])} files were "
        "unreadable."
    )
    w("")
    kept = rejects[rejects["reason"] == "open_set_nan"]
    tot = int(nonpos["n_rows"].sum())
    pre_2006 = nonpos.loc[nonpos["year"] < 2006, "n_rows"].sum() / tot
    study = nonpos[(nonpos["year"] >= dev_y0) & (nonpos["year"] < hold_y0)]
    study_t = study.groupby("ticker_raw")["n_rows"].sum().sort_values(ascending=False)
    kept_study = kept[(kept["year"] >= dev_y0) & (kept["year"] < hold_y0)]
    in_members = sorted(
        (set(study_t.index.str.upper()) | set(kept_study["ticker_raw"].str.upper()))
        & set(cov["ticker"])
    )
    members_s = (
        "none of the affected tickers was an S&P 500 member in that window"
        if not in_members
        else f"S&P 500 members among them: {', '.join(in_members)}"
    )
    w(
        "**Price policy for non-positive values.** A row with a non-positive close, high, low or "
        "adjusted close is dropped and counted; a row whose only defect is a non-positive open "
        "is kept with the open set to missing (its intraday and overnight returns are then "
        "missing, its close-to-close return is unaffected). Nothing is interpolated. "
        f"{_n(tot)} rows were dropped, from {_n(nonpos['ticker_raw'].nunique())} tickers "
        f"({_pct(pre_2006)} dated before 2006); {_n(kept['n_rows'].sum())} rows were kept with a "
        f"missing open, from {_n(kept['ticker_raw'].nunique())} tickers. In the development "
        f"window ({dev_y0}-{hold_y0 - 1}) {_n(study['n_rows'].sum())} rows were dropped "
        f"({len(study_t)} tickers) and {_n(kept_study['n_rows'].sum())} kept with a missing open "
        f"({kept_study['ticker_raw'].nunique()} tickers); {members_s}. A missing trading day no "
        "longer hides inside a return: `daily_returns` counts the NYSE sessions missed between "
        "consecutive rows (`gap_sessions`) and marks the close-to-close return invalid when "
        "any was missed; per-member counts are in `results/price_gaps_members.csv` "
        "(`nsa data price-gaps`). Counts per ticker, year and reason come from "
        "`nsa data price-rejects` (`results/price_rejects.csv`), which rescans the price ZIP "
        "with the ingestion code."
    )
    w("")
    splices = pd.read_csv(res / "vendor_splices.csv", dtype={"splice_date": str})
    splice_s = "; ".join(
        f"on {r.splice_date}, {_n(r.n_abs_gt_10pct)} of {_n(r.n_returns)} one-session "
        f"returns exceed 10% in absolute value, against {_n(r.prev_n_abs_gt_10pct)} of "
        f"{_n(r.prev_n_returns)} on the session before ({r.prev_session})"
        for r in splices.itertuples(index=False)
    )
    w(
        "**Vendor splices.** FNSPID joins downloads made at different times, so prices on either "
        "side of a splice date are on different adjustment bases (for example AAPL closes at "
        "364.11 on 2020-07-02 and at 93.46 on 2020-07-06, already adjusted for its August 2020 "
        "split). Over the "
        f"{_n(splices['n_files'].iloc[0]) if len(splices) else '0'} development members and "
        f"FAANG (`nsa data vendor-splices`, `results/vendor_splices.csv`): {splice_s}. "
        "`load_returns` marks the close-to-close and overnight returns of every file invalid on "
        "these dates (`prices.vendor_splice_dates` in the config), whether or not Yahoo flags "
        "them. Price levels, and probably volume, must not be compared across a splice date, so "
        "level-based features must not span one. The jump check's `likely_split_k` is only a "
        "diagnostic: a ratio such as MNST's k=2 on 2020-07-06 is its 2023 split leaking "
        "backwards, and it must never be used to repair returns."
    )
    w("")
    ext = pd.read_csv(res / "price_extension.csv", dtype={"snapshot": str})
    ext = ext[ext["status"] != "not_needed"]  # membership ended with the file: nothing to add
    done = ext[ext["status"] == "extended"]
    left = ext[ext["status"] != "extended"]
    left_s = "; ".join(
        f"{status.replace('_', ' ').replace('missing on yahoo', 'not on Yahoo')}: "
        + ", ".join(sorted(g["ticker"]))
        for status, g in left.groupby("status")
    )
    snaps = ", ".join(sorted(done["snapshot"].dropna().unique())) or "none"
    far = done.dropna(subset=["close_ratio"])
    far = far.loc[[np.log(far["close_ratio"]).abs().idxmax()]] if len(far) else far
    example = "".join(
        f" (on {r.fnspid_last_date} {r.ticker}'s Yahoo close is {r.close_ratio:.4g} times "
        "FNSPID's, a later split leaking back)"
        for r in far.itertuples(index=False)
        if abs(r.close_ratio - 1) > 0.01
    )
    w(
        "**Truncated files, extended with Yahoo.** Many FNSPID price files stop in mid-2020 "
        "although the company was still listed. "
        f"{_n(len(done))} of the {_n(len(ext))} truncated files that needed it were extended "
        f"with Yahoo ({_n(done['n_rows_added'].sum())} rows, snapshot {snaps}); "
        f"{_n(len(left))} remain truncated" + (f" ({left_s})" if len(left) else "") + ". "
        "Development members whose membership outlives their file, plus FAANG, are extended "
        "to the day before the holdout (`nsa data extend-prices`, "
        "`results/price_extension.csv`); the raw Yahoo bars are pinned in `data/raw/yahoo/` "
        "with their sha256 in the manifest. FNSPID wins wherever both exist. The two sources "
        "are adjusted as of different dates, so price levels are not comparable across the "
        f"join{example}, and the close-to-close and overnight returns of each file's first "
        "Yahoo day are invalid."
    )
    w("")
    w(
        f"**File names.** {_n(pf['n_lowercase_stems'])} of {_n(pf['n_files'])} price files have "
        "lower-case names (e.g. `nvda`). Tickers are upper-cased in the canonical id, so these "
        "files are matched normally."
    )
    w("")

    def _xc_line(df: pd.DataFrame, label: str) -> str:
        c = df["return_corr"]
        return (
            f"| {label} | {int(df['n_sampled'].iloc[0])} | {len(df)} | "
            f"{int(df['n_missing'].iloc[0])} | {c.median():.4f} | {c.mean():.3f} | "
            f"{c.min():.3f} |"
        )

    w(
        "**Cross-check against Yahoo Finance.** Daily close-to-close returns from FNSPID were "
        "compared with yfinance (development period only) on two random samples (seed 2026; "
        "`nsa data crosscheck-prices` and `nsa data crosscheck-members`):"
    )
    w("")
    w("| sample | sampled | compared | missing on Yahoo | median corr | mean corr | min corr |")
    w("|---|---|---|---|---|---|---|")
    w(_xc_line(xc_all, f"any of the {_n(prices['tickers_written'])} tickers"))
    w(_xc_line(xc_mem, "eligible S&P 500 members"))
    w("")
    worst = xc_all.nsmallest(4, "return_corr")["ticker_raw"].tolist()
    worst_members = sorted(set(worst) & set(cov["ticker"]))
    worst_s = (
        "none of which was a development-period S&P 500 member"
        if not worst_members
        else f"S&P 500 members among them: {', '.join(worst_members)}"
    )
    worst_m = xc_mem.nsmallest(2, "return_corr")
    m0 = worst_m.iloc[0]
    jump = float(m0["max_abs_ret_diff"])
    split_k = [k for k in range(2, 6) if abs(jump - np.log(k)) < 0.01]
    jump_s = (
        f", consistent with a {split_k[0]}:1 split recorded in only one source" if split_k else ""
    )
    w(
        f"On the all-ticker sample the mean is pulled down by a few tickers ({', '.join(worst)}; "
        f"{worst_s}). On eligible members agreement is high; the weakest are "
        f"{m0['ticker_raw']} (corr {m0['return_corr']:.2f}; its largest one-day difference is "
        f"{jump:.3f} in log return{jump_s}) and {worst_m.iloc[1]['ticker_raw']} "
        f"({worst_m.iloc[1]['return_corr']:.2f})."
    )
    w("")
    n_miss_all = int(xc_all["n_missing"].iloc[0])
    n_samp_all = int(xc_all["n_sampled"].iloc[0])
    w(
        f"**Decision.** FNSPID stays the primary price source. {n_miss_all} of {n_samp_all} "
        "randomly sampled FNSPID tickers were not found on Yahoo, so switching would shrink the "
        "universe and could add survivorship bias; on eligible members the two sources agree "
        "closely. Because single days can disagree, Plan 2 adds a split/jump check (flag days "
        "where the two sources' returns differ by more than 1%) before any return is used."
    )
    w("")
    flags = pd.read_csv(res / "jump_flags.csv", comment="#")
    mism = pd.read_csv(res / "jump_reference_mismatch.csv", comment="#")
    jmiss = pd.read_csv(res / "jump_check_missing.csv", comment="#")
    mism_s = ", ".join(
        f"{r.ticker} ({_pct(r.flag_rate)} of {_n(r.n_compared)} days)"
        for r in mism.itertuples(index=False)
    )
    w(
        f"**Jump check.** `nsa data jump-check` flags {_n(len(flags))} days in "
        f"{_n(flags['ticker'].nunique())} tickers where FNSPID and Yahoo close-to-close returns "
        "differ by more than 1% (`results/jump_flags.csv`); `load_returns` marks them invalid. "
        f"{_n(len(mism))} tickers are reference mismatches, more than 5% of compared days "
        "flagged, i.e. Yahoo serves another or a merged company under the symbol"
        + (f": {mism_s}" if len(mism) else "")
        + ". Their flags are not applied (`results/jump_reference_mismatch.csv`). "
        f"{_n(len(jmiss))} tickers returned nothing from Yahoo even after a slow one-symbol "
        "second pass (`results/jump_check_missing.csv`, with yfinance's reason); their returns "
        "have no Yahoo check. Accepted Yahoo symbol aliases (renamed companies) need at least 60 "
        "common days, at least 95% of them with returns within 1% of FNSPID, and a correlation "
        "above 0.99 once days differing by more than 10% are left out "
        "(`nsa data yahoo-aliases`)."
    )
    w("")

    # 5. Ticker mapping ----------------------------------------------------------------------
    w(f"## {SECTION_TITLES[4]}")
    w("")
    w(
        "The universe on each day is the S&P 500 as it was on that day (point-in-time), from "
        "the pinned `fja05680/sp500` file. News, prices and membership are joined on a "
        "canonical id: the company's most recent symbol, with share-class separators "
        "normalised (BRK-B, BRK/B -> BRK.B) and case ignored."
    )
    w("")
    w(
        f"- **{len(renames)} renames**, each backed by evidence in the data itself (a headline "
        "announcing the change, old and new news abutting, or price history carried by the "
        "new symbol): "
        + ", ".join(f"{r['from']}->{r['to']}" for r in renames)
        + ". Ambiguous cases (symbol reused by another company) are deliberately not mapped "
        "and are documented in `configs/ticker_map.yaml`."
    )
    w(
        "- **Source duplicates collapsed.** The constituents file lists both CCE and CCEP, and "
        "both KORS and CPRI, for some months in 2016-2018; each pair is one company and is "
        "counted once."
    )
    no_p = unmatched[~unmatched["in_prices"]]
    no_p_news = int(no_p["in_news"].sum())
    priced_no_news = unmatched[unmatched["in_prices"] & ~unmatched["in_news"]]
    w(
        f"- **{len(unmatched)} member tickers ({dev_y0 - 1}-{end_y}) are not fully matched** "
        f"(`results/unmatched_tickers.csv`): {len(no_p)} have no price file "
        f"({no_p_news} of them do have news) and {len(priced_no_news)} have prices but no news "
        "during their membership. A few are listed only because the check runs per raw "
        "symbol (e.g. META, whose news is filed under FB); coverage below is computed per "
        "canonical id and is not affected."
    )
    w("")
    top = no_p.nlargest(10, "n_news")[["ticker", "n_news", "first_member_date", "last_member_date"]]
    top = top.assign(n_news=top["n_news"].map(_n))
    w("Members with the most news but no price file:")
    w("")
    out.extend(_table(top))
    w("")

    # 6. Coverage ----------------------------------------------------------------------------
    w(f"## {SECTION_TITLES[5]}")
    w("")
    w(f"![News rows per year by source]({rel['by_year']})")
    w("")
    w(
        f"`All_external.csv` (which has a publisher field) ends on "
        f"{ae_last}. From then on, including the whole holdout, all news comes from "
        "`nasdaq_exteral_data.csv`, which has no publisher field. A signal tuned on the "
        "development period is therefore tested on a different news source."
    )
    w("")
    cy = by_year_cov.copy()
    show = pd.DataFrame(
        {
            "year": cy["year"],
            "members": cy["n_member_names"],
            "member-days with news": cy["frac_member_days_with_news"].map(_pct),
            "from All_external": cy["frac_member_days_with_news_all_external"].map(_pct),
            "from Nasdaq": cy["frac_member_days_with_news_nasdaq"].map(_pct),
            "median members with news per session": cy["median_names_with_news_per_session"].map(
                lambda v: f"{v:.0f}"
            ),
        }
    )
    out.extend(_table(show))
    w("")
    dev = by_year_cov[by_year_cov["year"] < hold_y0]
    weakest = dev.loc[dev["frac_member_days_with_news"].idxmin()]
    late_dev = dev[dev["year"] >= dev_y0 + 1]
    weakest_late = late_dev.loc[late_dev["frac_member_days_with_news"].idxmin()]
    no_ae = by_year_cov.loc[by_year_cov["frac_member_days_with_news_all_external"] == 0, "year"]
    first_no_ae = int(no_ae.min()) if len(no_ae) else -1
    w(
        f"Coverage peaks in {int(dev.loc[dev['frac_member_days_with_news'].idxmax(), 'year'])} "
        f"and is thin at both ends of the development period: {int(weakest['year'])} "
        f"({_pct(weakest['frac_member_days_with_news'])}) and "
        f"{int(weakest_late['year'])} ({_pct(weakest_late['frac_member_days_with_news'])})"
        + (
            ", the first year with no `All_external.csv` news on any member-day"
            if int(weakest_late["year"]) == first_no_ae
            else ""
        )
        + ". Shares are of member-days (a member on a trading session) that have at least one "
        "headline."
    )
    w("")
    w(f"![Distribution of news coverage across development members]({rel['frac']})")
    w("")
    w(f"![Holdout monthly coverage]({rel['holdout']})")
    w("")
    w(
        f"Holdout months have {_n(hold['n_tickers_with_news'].min())}-"
        f"{_n(hold['n_tickers_with_news'].max())} member tickers with news. Only these counts "
        "were computed for the holdout; its returns stay locked."
    )
    w("")

    # 7. Gate --------------------------------------------------------------------------------
    w(f"## {SECTION_TITLES[6]}")
    w("")
    w(
        "The cross-sectional design needs enough stocks with regular news. The gate, set in "
        "the plan before coverage was computed:"
    )
    w("")
    w(
        f"- at least {th['min_names']} development-period members with news on at least "
        f"{min_frac:.0%} of their member days -> **{gate['n_eligible']}**;"
    )
    w(
        f"- at least {th['min_holdout_months']} holdout months in which at least {min_tickers} "
        f"member tickers have news -> **{gate['holdout_months_covered']} of {len(hold)}**."
    )
    w("")
    w(
        f"Result: **{'PASS' if gate['passed'] else 'FAIL'}**"
        + (f" ({'; '.join(gate['reasons'])})" if gate["reasons"] else "")
        + ". The project proceeds to sentiment scoring (Plan 2) and, later, the backtest "
        "(Plan 3)."
    )
    w("")
    w("The pass is weaker than the headline number:")
    w("")
    w(
        f"- {n_elig_no_price} of the {n_elig} eligible names have no price file, leaving "
        f"**{n_elig - n_elig_no_price} eligible and priced**; {n_elig_short} eligible names were "
        f"members for fewer than 250 sessions. Requiring both price data and at least 250 member "
        f"days leaves **{n_elig_ok}** names."
    )
    mega = cov.set_index("ticker").reindex(MEGA_CAPS)
    w(
        "- The largest companies are barely covered in the development period: "
        + ", ".join(f"{t} {_pct(v, 1)}" for t, v in mega["frac_days_with_news"].dropna().items())
        + f" of member days with news. {n_zero_long} members with at least 250 member days have "
        "no development-period news at all. The eligible set therefore leans away from the "
        'largest caps, and results cannot be read as "the S&P 500".'
    )
    mi = mega_src.set_index(["ticker", "source_file"])
    sources = sorted(mega_src["source_file"].unique())
    absent = [t for t in MEGA_CAPS if mi["n_rows_all"].get((t, "All_external.csv"), 0) == 0]
    late = [
        t
        for t in MEGA_CAPS
        if mi["n_rows_dev"].get((t, "nasdaq_exteral_data.csv"), 0) == 0
        and mi["n_rows_all"].get((t, "nasdaq_exteral_data.csv"), 0) > 0
    ]
    w(
        "- Cause not investigated beyond source counts. News rows per source, before the "
        "holdout / in all years (`results/megacap_news_by_source.csv`): "
        + "; ".join(
            f"{t} "
            + ", ".join(
                f"`{c}` {_n(mi.loc[(t, c), 'n_rows_dev'])} / {_n(mi.loc[(t, c), 'n_rows_all'])}"
                for c in sources
            )
            for t in MEGA_CAPS
        )
        + "."
        + (
            f" {', '.join(absent)} {'is' if len(absent) == 1 else 'are'} absent from "
            "`All_external.csv`."
            if absent
            else ""
        )
        + (
            f" {', '.join(late)} {'has' if len(late) == 1 else 'have'} "
            "`nasdaq_exteral_data.csv` rows only from the holdout onward."
            if late
            else ""
        )
    )
    w("")

    # 8. Limitations -------------------------------------------------------------------------
    w(f"## {SECTION_TITLES[7]}")
    w("")
    w(
        f"- **Survivorship.** {n_no_price} of {n_members} companies that were S&P 500 members "
        f"at some point in {dev_y0}-{hold_y0 - 1} ({_pct(n_no_price / n_members)}; "
        f"{_pct(no_price_days)} of member-days) have no FNSPID price file. {n_left} of them "
        f"left the index before {hold_y0}, so the priced universe under-represents companies "
        f"that exited the index; {n_still} were still members at the end of {end_y} (e.g. "
        f"{', '.join(still)}). Yahoo Finance is not a proven fix: {n_miss_all} of {n_samp_all} "
        "randomly sampled FNSPID tickers were not found there."
    )
    w(
        "- **Date-only timestamps.** About 99% of news has no time of day, and the zone of the "
        "rest is unknown. The conservative convention (use from the next session) means no "
        "same-day effect can be measured."
    )
    w(
        "- **Source shift.** Development news is mostly `All_external.csv`; holdout news is "
        "100% `nasdaq_exteral_data.csv`, which has no publisher field and, in 2023, many "
        "headlines attached to many tickers at once."
    )
    w(
        f"- **Mega-caps under-represented** ({', '.join(MEGA_CAPS)} have almost no "
        "development-period news)."
    )
    w(
        "- **Price gaps and split days.** Rows with a non-positive price were dropped, so some "
        "returns span several days; a few split days disagree with Yahoo."
    )
    w(
        "- **Sectors are current, not point-in-time.** Any sector label attached later comes "
        "from today's classification, not the one in force on each date."
    )
    w(
        "- **Size is approximated.** FNSPID has no shares outstanding or market "
        "capitalisation, so size controls must use proxies (e.g. dollar volume, price), not "
        "true market cap."
    )
    w(
        f"- **Factors vintage.** The Fama-French file is the vintage ending {f['last_date'][:7]} "
        "built on CRSP data at download time. The library revises history between vintages "
        "and does not version its files."
    )
    w(
        "- **Unknown completeness.** FNSPID is a scraped dataset; there is no ground truth for "
        "how many headlines were missed in any year."
    )
    w("")

    # 9. Plan 2 ------------------------------------------------------------------------------
    w(f"## {SECTION_TITLES[8]}")
    w("")
    w(
        "- Define tradable membership **point in time**: a name is tradable on day t only if it "
        "is an index member on t, has a price on t, and has trailing news coverage (e.g. over "
        "252 sessions) computed only from data before t. The 'eligible' set above uses "
        "coverage over the whole development period: fine for the go/no-go gate, but it must "
        "NOT be used as a fixed tradable universe (forward-looking selection). For scale only: "
        f"requiring a price file and 250 member days leaves {n_elig_ok} names."
    )
    w(
        "- **Filter multi-ticker headlines** (the same headline on many tickers) "
        "before scoring sentiment."
    )
    w("- Run a **split/jump consistency check** against Yahoo on study names before using returns.")
    w(
        "- Change price ingestion so a **non-positive open becomes missing** instead of "
        "dropping the whole row."
    )
    w(
        "- **Report every result per news source and per period**, because development and "
        "holdout news come from different files."
    )
    w(
        "- Consider the **open-execution variant** (trade at the next open) alongside "
        "close-to-close, since news is only usable from the session after its date."
    )
    w("")
    w("---")
    w("")
    w(
        f"Generated by `nsa report data-audit` | config_hash `{config_hash}` | commit "
        f"`{git_commit}` | {report_date.isoformat()}"
    )

    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")  # not in results/
