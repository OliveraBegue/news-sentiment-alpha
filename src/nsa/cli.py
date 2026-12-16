"""Command-line interface for nsa."""

import json
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from nsa import __version__

app = typer.Typer(help="news-sentiment-alpha research pipeline.", no_args_is_help=True)
data_app = typer.Typer(help="Data acquisition and processing commands.", no_args_is_help=True)
report_app = typer.Typer(help="Reporting commands.", no_args_is_help=True)
text_app = typer.Typer(help="Headline cleaning and scoring commands.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(report_app, name="report")
app.add_typer(text_app, name="text")


# Commands that may load holdout-guarded data WITHOUT truncation, and so honour
# ``--unlock-holdout``. None yet: crosscheck-prices/-members, tz-audit and price-gaps read with
# ``truncate=True`` (pre-holdout only, whatever the flag says). Add a command here when it loads
# untruncated.
_HOLDOUT_READERS: frozenset[str] = frozenset()
_UNLOCK_NO_EFFECT = "this command does not read holdout data; --unlock-holdout has no effect"


def _reject_unlock_flag(ctx: typer.Context, command: str | None) -> None:
    """Fail fast when ``--unlock-holdout`` is given to a command that cannot honour it."""
    if (ctx.obj or {}).get("unlock_holdout") and command not in _HOLDOUT_READERS:
        raise typer.BadParameter(_UNLOCK_NO_EFFECT, param_hint="--unlock-holdout")


@app.callback()
def main(
    ctx: typer.Context,
    unlock_holdout: Annotated[
        str | None,
        typer.Option(
            "--unlock-holdout",
            metavar="REASON",
            help="Unlock the holdout for this run of a command that loads prices or returns "
            "without truncation (an error for any other command); the reason and config hash "
            "are appended to results/holdout_log.json when such a load runs.",
        ),
    ] = None,
) -> None:
    """news-sentiment-alpha research pipeline."""
    if unlock_holdout is not None and not unlock_holdout.strip():
        raise typer.BadParameter("a non-empty reason is required", param_hint="--unlock-holdout")
    ctx.obj = {"unlock_holdout": unlock_holdout}
    if ctx.invoked_subcommand not in {"data", "report", None}:
        _reject_unlock_flag(ctx, ctx.invoked_subcommand)


@data_app.callback()
def data_group(ctx: typer.Context) -> None:
    """Data acquisition and processing commands."""
    _reject_unlock_flag(ctx, ctx.invoked_subcommand)


@report_app.callback()
def report_group(ctx: typer.Context) -> None:
    """Reporting commands."""
    _reject_unlock_flag(ctx, ctx.invoked_subcommand)


@text_app.callback()
def text_group(ctx: typer.Context) -> None:
    """Headline cleaning and scoring commands."""
    _reject_unlock_flag(ctx, ctx.invoked_subcommand)


def _holdout_guard(ctx: typer.Context, settings, *, truncate: bool):
    """Holdout guard for a command that loads prices or returns.

    ``--unlock-holdout REASON`` unlocks it (and appends to the unlock log) only when the load
    that follows is untruncated (``truncate=False``): an unlock that cannot change what is read
    is never logged. With ``truncate=True`` the flag is an error.
    """
    from nsa.config import config_hash
    from nsa.validation.holdout import guard_from_settings

    guard = guard_from_settings(settings)
    reason = (ctx.obj or {}).get("unlock_holdout")
    if reason and truncate:
        raise typer.BadParameter(_UNLOCK_NO_EFFECT, param_hint="--unlock-holdout")
    if reason:
        guard.unlock(reason, config_hash(settings))
        typer.echo(f"HOLDOUT UNLOCKED: {reason!r} (logged to {guard.log_path})", err=True)
    return guard


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


class Source(StrEnum):
    fnspid_news = "fnspid-news"
    fnspid_prices = "fnspid-prices"
    sp500 = "sp500"
    ff = "ff"
    sp500_names = "sp500-names"
    lm = "lm"


@data_app.command("download")
def data_download(
    only: Annotated[
        list[Source] | None, typer.Option("--only", help="Limit to these sources (repeatable).")
    ] = None,
) -> None:
    """Download pinned raw data sources and update raw/MANIFEST.json."""
    from nsa.config import load_settings
    from nsa.data import download as dl

    settings = load_settings()
    raw = settings.paths.raw
    chosen = set(only) if only else set(Source)
    paths: list[Path] = []
    news = [f for f in dl.FNSPID_FILES if f.startswith("Stock_news/")]
    prices = [f for f in dl.FNSPID_FILES if f.startswith("Stock_price/")]
    rev = settings.sources.fnspid_revision
    if Source.fnspid_news in chosen:
        paths += dl.download_fnspid(raw, rev, news)
    if Source.fnspid_prices in chosen:
        paths += dl.download_fnspid(raw, rev, prices)
    if Source.sp500 in chosen:
        paths.append(dl.download_sp500(raw, settings.sources.sp500_commit))
    if Source.ff in chosen:
        paths += dl.download_ff(raw)
    if Source.sp500_names in chosen:
        paths += dl.download_sp500_names(raw, settings.sources.sp500_names_commits)
    if Source.lm in chosen:
        paths.append(dl.download_lm(raw, settings.text.lm_dictionary_sha256))
    for path in paths:
        entry = dl.manifest_entry(raw, path)
        typer.echo(f"{entry['file']}  {entry['bytes']} bytes  sha256={entry['sha256'][:12]}")


@data_app.command("manifest")
def data_manifest() -> None:
    """Write results/raw_manifest.json (file, source, revision, sha256, bytes) from data/raw."""
    from nsa.config import load_settings
    from nsa.data import download as dl

    settings = load_settings()
    out = settings.paths.results / "raw_manifest.json"
    entries = dl.write_public_manifest(settings.paths.raw, out)
    typer.echo(f"wrote {out} ({len(entries)} files)")


@data_app.command("ingest-news")
def data_ingest_news() -> None:
    """Ingest FNSPID news CSVs into year-partitioned Parquet and save the ingest report."""
    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data.news import ingest_news, manifest_download_date

    settings = load_settings()
    src = settings.paths.raw / "fnspid" / "Stock_news"
    csvs = [src / "All_external.csv", src / "nasdaq_exteral_data.csv"]
    missing = [p for p in csvs if not p.is_file()]
    if missing:
        raise typer.BadParameter(f"missing input files: {', '.join(map(str, missing))}")
    report = ingest_news(
        csvs,
        settings.paths.processed / "news",
        tmp_dir=settings.paths.interim / "duckdb_tmp",
        valid_to=manifest_download_date(settings.paths.raw),
    )
    write_artifact(asdict(report), settings.paths.results / "ingest_news_report.json", settings)
    typer.echo(json.dumps(asdict(report), indent=2))
    if report.rows_read and report.rows_rejected / report.rows_read > 0.005:
        typer.echo("WARNING: rejected rows exceed 0.5% of rows read; investigate.", err=True)
        raise typer.Exit(code=1)


@data_app.command("ingest-prices")
def data_ingest_prices() -> None:
    """Ingest the FNSPID price ZIP into per-ticker Parquet and save the ingest report."""
    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data.prices import ingest_fnspid_prices

    settings = load_settings()
    zip_path = settings.paths.raw / "fnspid" / "Stock_price" / "full_history.zip"
    if not zip_path.is_file():
        raise typer.BadParameter(f"missing input file: {zip_path}")
    report = ingest_fnspid_prices(zip_path, settings.paths.processed / "prices")
    write_artifact(asdict(report), settings.paths.results / "ingest_prices_report.json", settings)
    typer.echo(json.dumps(asdict(report), indent=2))


def _crosscheck(ctx: typer.Context, settings, stems: dict[str, str], out_name: str) -> None:
    """Compare FNSPID with yfinance for ``stems`` (ticker label -> price file stem) before the
    holdout. The label is the symbol sent to yfinance and reported.

    Writes ``results/<out_name>`` with one row per compared ticker plus the constant columns
    ``n_sampled`` and ``n_missing`` (tickers yfinance did not return), and exits non-zero when
    nothing could be compared.
    """
    from datetime import date, timedelta

    import pandas as pd

    from nsa.artifacts import write_artifact
    from nsa.data import prices
    from nsa.data.loaders import load_prices, ticker_map

    sample = sorted(stems)
    start = settings.dates.dev_start
    end = settings.dates.holdout_start - timedelta(days=1)
    guard = _holdout_guard(ctx, settings, truncate=True)
    tmap = ticker_map(settings)
    label_of = {stem: label for label, stem in stems.items()}
    wanted = sorted({tmap.canonical(s, date.min) for s in label_of})
    # Pre-holdout FNSPID only (no Yahoo extension), whether or not the holdout was unlocked.
    loaded = load_prices(wanted, settings, guard, truncate=True, include_extensions=False)
    fnspid = loaded[loaded["ticker_raw"].isin(label_of)].drop(columns="ticker")
    fnspid = fnspid.assign(ticker_raw=fnspid["ticker_raw"].map(label_of))
    fnspid = fnspid[fnspid["date"] >= pd.Timestamp(start)]
    yf_prices = guard.check(prices.fetch_yfinance(sample, start, end))
    result = prices.compare_sources(fnspid, yf_prices)
    missing = sorted(set(sample) - set(result["ticker_raw"]))
    result = result.assign(n_sampled=len(sample), n_missing=len(missing))
    write_artifact(result, settings.paths.results / out_name, settings)
    mean_corr = float(result["return_corr"].mean()) if len(result) else float("nan")
    n_nan_corr = int(result["return_corr"].isna().sum())
    typer.echo(f"sampled={len(sample)} compared={len(result)} missing_on_yfinance={missing}")
    typer.echo(f"tickers_with_nan_corr={n_nan_corr}")
    if len(result) == 0 or mean_corr != mean_corr:
        typer.echo("ERROR: no ticker could be compared (empty or NaN correlations).", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"mean_return_corr={mean_corr:.6f}")
    typer.echo(f"median_return_corr={float(result['return_corr'].median()):.6f}")


@data_app.command("crosscheck-prices")
def data_crosscheck_prices(
    ctx: typer.Context,
    n_tickers: Annotated[int, typer.Option(help="Number of random tickers.")] = 30,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 2026,
) -> None:
    """Compare ingested FNSPID prices with yfinance on a random ticker sample (pre-holdout only)."""
    import random

    from nsa.config import load_settings
    from nsa.data.loaders import price_files, prices_dir

    settings = load_settings()
    stems = sorted(price_files(prices_dir(settings)))
    if not stems:
        raise typer.BadParameter(
            f"no ingested prices in {prices_dir(settings)}; run ingest-prices first"
        )
    sample = sorted(random.Random(seed).sample(stems, min(n_tickers, len(stems))))
    _crosscheck(ctx, settings, {t: t for t in sample}, "price_crosscheck.csv")


@data_app.command("crosscheck-members")
def data_crosscheck_members(
    ctx: typer.Context,
    n_tickers: Annotated[int, typer.Option(help="Number of random eligible members.")] = 30,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 2026,
    min_frac: Annotated[float, typer.Option(help="Eligibility threshold.")] = 0.30,
) -> None:
    """Like crosscheck-prices, but samples eligible S&P 500 members (results/coverage.parquet)
    that have a price file; writes results/price_crosscheck_members.csv."""
    import random
    from datetime import date

    import pandas as pd

    from nsa.config import load_settings
    from nsa.data.jumps import yahoo_symbol
    from nsa.data.loaders import price_files, prices_dir, ticker_map

    settings = load_settings()
    stems = sorted(price_files(prices_dir(settings)))
    if not stems:
        raise typer.BadParameter(
            f"no ingested prices in {prices_dir(settings)}; run ingest-prices first"
        )
    # Match price files to members by canonical id (the FB file serves META). With several
    # files per id, prefer the one named like the id.
    tmap = ticker_map(settings)
    stem_of: dict[str, str] = {}
    for stem in stems:
        canon = tmap.canonical(stem, date.min)
        if canon not in stem_of or stem.upper() == canon:
            stem_of[canon] = stem
    cov = pd.read_parquet(settings.paths.results / "coverage.parquet")  # loader-exempt: results/
    eligible = cov.loc[cov["frac_days_with_news"] >= min_frac, "ticker"].tolist()
    eligible = sorted(t for t in eligible if t in stem_of)
    sample = random.Random(seed).sample(eligible, min(n_tickers, len(eligible)))
    labels = {yahoo_symbol(t): stem_of[t] for t in sample}
    _crosscheck(ctx, settings, labels, "price_crosscheck_members.csv")


@data_app.command("price-rejects")
def data_price_rejects() -> None:
    """Count rows rejected by price ingestion per ticker, year and reason (read-only rescan of
    the price ZIP); writes results/price_rejects.csv."""
    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data.prices import price_rejects

    settings = load_settings()
    zip_path = settings.paths.raw / "fnspid" / "Stock_price" / "full_history.zip"
    if not zip_path.is_file():
        raise typer.BadParameter(f"missing input file: {zip_path}")
    rej = price_rejects(zip_path)
    out = write_artifact(rej, settings.paths.results / "price_rejects.csv", settings)
    typer.echo(rej.groupby("reason")["n_rows"].sum().to_string())
    typer.echo(f"wrote {out}")


@data_app.command("price-gaps")
def data_price_gaps(ctx: typer.Context) -> None:
    """Missing opens and missed NYSE sessions per S&P 500 member over the study window
    (dev_start .. holdout_start - 1); writes results/price_gaps_members.csv."""
    from datetime import date, timedelta

    import pandas as pd

    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data.loaders import load_prices, price_files, prices_dir, ticker_map
    from nsa.data.prices import gap_summary, sessions_covering

    settings = load_settings()
    cov = pd.read_parquet(settings.paths.results / "coverage.parquet")  # loader-exempt: results/
    tmap = ticker_map(settings)
    priced = {tmap.canonical(stem, date.min) for stem in price_files(prices_dir(settings))}
    members = sorted(set(cov["ticker"]) & priced)  # members without a price file have no rows
    guard = _holdout_guard(ctx, settings, truncate=True)
    prices = load_prices(members, settings, guard, truncate=True)
    end = settings.dates.holdout_start - timedelta(days=1)
    out = gap_summary(prices, sessions_covering(prices), settings.dates.dev_start, end)
    path = write_artifact(out, settings.paths.results / "price_gaps_members.csv", settings)
    typer.echo(
        f"members with prices={len(members)} with study-window rows={len(out)} "
        f"rows={int(out['n_rows'].sum())} open_nan={int(out['n_open_nan'].sum())} "
        f"gaps={int(out['n_gaps'].sum())} max_gap={int(out['max_gap_sessions'].max())} "
        f"off_session_rows={int(out['n_off_session'].sum())}"
    )
    typer.echo(f"wrote {path}")


def _members_plus_faang(settings) -> list[str]:
    """Canonical ids of development-period S&P 500 members (results/coverage.parquet) that have
    a price file, plus the five FAANG names; sorted."""
    from datetime import date

    import pandas as pd

    from nsa.data.loaders import price_files, prices_dir, ticker_map
    from nsa.data.universe import FAANG

    cov = pd.read_parquet(settings.paths.results / "coverage.parquet")  # loader-exempt: results/
    tmap = ticker_map(settings)
    priced = {tmap.canonical(stem, date.min) for stem in price_files(prices_dir(settings))}
    wanted = {tmap.canonical(t, date.min) for t in [*cov["ticker"], *FAANG]}
    return sorted(wanted & priced)


@data_app.command("listing-segments")
def data_listing_segments(ctx: typer.Context) -> None:
    """Listing segments (split at gaps of more than 20 missed sessions) of the price files of the
    scoring universe (S&P 500 members at some session from dates.dev_start to dates.data_end,
    plus FAANG), pre-holdout rows only; foreign segments are an unrelated earlier company using
    the same symbol. Writes results/listing_segments.csv (read by build-sentiment)."""
    from datetime import date

    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data.loaders import load_returns, price_files, prices_dir, segment_table, ticker_map
    from nsa.text.scoring import load_members, scope_universe

    settings = load_settings()
    tmap = ticker_map(settings)
    priced = {tmap.canonical(stem, date.min) for stem in price_files(prices_dir(settings))}
    tickers = sorted(scope_universe(load_members(settings)) & priced)
    guard = _holdout_guard(ctx, settings, truncate=True)
    rets = load_returns(
        tickers,
        settings,
        guard,
        truncate=True,
        exclude_foreign_segments=False,
        exclude_jump_flags=False,
    )
    seg = segment_table(rets, settings, cut_at_holdout=True)  # rows stop at the holdout
    seg = seg.assign(start=seg["start"].dt.date, end=seg["end"].dt.date)
    path = write_artifact(seg, settings.paths.results / "listing_segments.csv", settings)
    foreign = seg[seg["foreign"]]
    typer.echo(
        f"tickers={len(tickers)} files={seg['ticker_raw'].nunique()} segments={len(seg)} "
        f"multi_segment_files={int((seg.groupby('ticker_raw').size() > 1).sum())} "
        f"foreign_segments={len(foreign)} foreign_rows={int(foreign['n_rows'].sum())}"
    )
    typer.echo(f"wrote {path}")


@data_app.command("vendor-splices")
def data_vendor_splices(ctx: typer.Context) -> None:
    """Count files whose close-to-close return exceeds 10% in absolute value on each configured
    vendor splice date (prices.vendor_splice_dates) and on the session before it, over the
    development members plus FAANG (pre-holdout); writes results/vendor_splices.csv."""
    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data.loaders import load_returns
    from nsa.data.prices import sessions_covering, splice_jump_counts

    settings = load_settings()
    tickers = _members_plus_faang(settings)
    guard = _holdout_guard(ctx, settings, truncate=True)
    rets = load_returns(
        tickers, settings, guard, truncate=True, exclude_jump_flags=False, include_extensions=False
    )
    out = splice_jump_counts(
        rets, settings.prices.vendor_splice_dates, sessions_covering(rets)
    ).assign(n_files=len(tickers))
    path = write_artifact(out, settings.paths.results / "vendor_splices.csv", settings)
    typer.echo(out.to_string(index=False))
    typer.echo(f"wrote {path}")


@data_app.command("jump-check")
def data_jump_check(
    ctx: typer.Context,
    limit: Annotated[
        int | None, typer.Option(help="Check a random sample of this many tickers.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Sampling seed for --limit.")] = 2026,
    out_dir: Annotated[
        Path | None,
        typer.Option(help="Output directory (default results/; required with --limit)."),
    ] = None,
    chunk_size: Annotated[int, typer.Option(help="Yahoo symbols per request chunk.")] = 25,
    pause: Annotated[float, typer.Option(help="Seconds between Yahoo request chunks.")] = 2.0,
    slow_pause: Annotated[
        float, typer.Option(help="Base wait (s) of the one-symbol second pass for empty symbols.")
    ] = 8.0,
) -> None:
    """Compare FNSPID close-to-close returns with Yahoo for every development member plus FAANG,
    from one year before dev_start to the day before the holdout (foreign listing segments
    excluded; accepted `yahoo_aliases` used). Writes jump_flags.csv (days differing by more than
    1%, with the likely split ratio), jump_reference_mismatch.csv (tickers whose flagged share
    of compared days exceeds 5%: Yahoo serves another company; their flags are NOT written) and
    jump_check_missing.csv (tickers Yahoo did not return after a slow second pass, with the
    reason)."""
    import random
    from datetime import timedelta

    import pandas as pd

    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data import prices as prices_mod
    from nsa.data.jumps import (
        compared_days,
        fetch_reference_slow,
        jump_flags,
        missing_on_reference,
        split_reference_mismatch,
        yahoo_symbol,
        yahoo_symbols,
    )
    from nsa.data.loaders import load_prices, load_returns, ticker_map

    settings = load_settings()
    if limit is not None and out_dir is None:
        raise typer.BadParameter(
            "a sampled run must not overwrite results/jump_flags.csv; give --out-dir",
            param_hint="--out-dir",
        )
    out = out_dir or settings.paths.results
    tickers = _members_plus_faang(settings)
    if limit is not None:
        tickers = sorted(random.Random(seed).sample(tickers, min(limit, len(tickers))))
    start = settings.dates.dev_start - timedelta(days=365)
    end = settings.dates.holdout_start - timedelta(days=1)
    guard = _holdout_guard(ctx, settings, truncate=True)
    # Pre-holdout FNSPID only (no Yahoo extension); rows of foreign listing segments left out.
    rets = load_returns(
        tickers, settings, guard, truncate=True, exclude_jump_flags=False, include_extensions=False
    )
    local = load_prices(tickers, settings, guard, truncate=True, include_extensions=False)
    keep = pd.MultiIndex.from_frame(local[["ticker_raw", "date"]]).isin(
        pd.MultiIndex.from_frame(rets[["ticker_raw", "date"]])
    )
    local = local[keep & (local["date"] >= pd.Timestamp(start))]
    local = local.assign(ticker_raw=local["ticker"]).drop(columns=["ticker", "source"])
    aliases = ticker_map(settings).yahoo_aliases
    canon_of = {sym: t for t, sym in yahoo_symbols(local["ticker_raw"].unique(), aliases).items()}
    ref, reasons = fetch_reference_slow(
        list(canon_of),
        start,
        end,
        fetch=prices_mod.fetch_yfinance,
        chunk_size=chunk_size,
        pause=pause,
        slow_pause=slow_pause,
    )
    ref = guard.check(ref.assign(ticker_raw=ref["ticker_raw"].map(canon_of)))
    all_flags = jump_flags(local, ref)
    flags, mismatch = split_reference_mismatch(all_flags, compared_days(local, ref))
    rows = []
    for t in missing_on_reference(local, ref):
        why = reasons.get(yahoo_symbol(t, aliases), "empty: no rows in the window")
        kind = "fetch_failed" if why.startswith("error") else "no_yahoo_data"
        rows.append(
            {"ticker": t, "yahoo_symbol": yahoo_symbol(t, aliases), "reason": kind, "detail": why}
        )
    missing = pd.DataFrame(rows, columns=["ticker", "yahoo_symbol", "reason", "detail"])
    n_failed = int((missing["reason"] == "fetch_failed").sum())
    path = write_artifact(flags, out / "jump_flags.csv", settings)
    mpath = write_artifact(missing, out / "jump_check_missing.csv", settings)
    xpath = write_artifact(mismatch, out / "jump_reference_mismatch.csv", settings)
    n_split = int(flags["likely_split_k"].notna().sum())
    typer.echo(
        f"tickers={len(canon_of)} compared={len(canon_of) - len(missing)} "
        f"missing_on_yahoo={len(missing) - n_failed} fetch_failed={n_failed} "
        f"reference_mismatch={len(mismatch)} "
        f"flagged_days={len(flags)} tickers_flagged={flags['ticker'].nunique()} "
        f"likely_splits={n_split}"
    )
    if len(mismatch):
        typer.echo(
            "reference mismatch (flags dropped): "
            + ", ".join(f"{r.ticker} {r.flag_rate:.1%}" for r in mismatch.itertuples())
        )
    if len(missing):
        typer.echo(f"missing: {', '.join(missing['ticker'])}")
    typer.echo(f"wrote {path}, {mpath} and {xpath}")


@data_app.command("extend-prices")
def data_extend_prices(
    ctx: typer.Context,
    chunk_size: Annotated[int, typer.Option(help="Yahoo symbols per request chunk.")] = 25,
    pause: Annotated[float, typer.Option(help="Seconds between Yahoo request chunks.")] = 2.0,
    slow_pause: Annotated[
        float, typer.Option(help="Base wait (s) of the one-symbol second pass for empty symbols.")
    ] = 8.0,
) -> None:
    """Extend truncated FNSPID price files with Yahoo (auto_adjust=False) up to the day before
    the holdout, for development members whose membership outlives their file, plus FAANG.
    Pins raw bars as data/raw/yahoo/<today>/<SYMBOL>.parquet (reused while their sha256 matches
    MANIFEST.json), writes data/processed/prices_ext/, results/raw_manifest.json and
    results/price_extension.csv."""
    from nsa.config import load_settings
    from nsa.data.extend import extend_prices, find_truncated

    settings = load_settings()
    guard = _holdout_guard(ctx, settings, truncate=True)
    truncated = find_truncated(settings, guard)
    rep = extend_prices(
        truncated, settings, guard, chunk_size=chunk_size, pause=pause, slow_pause=slow_pause
    )
    per = rep.per_ticker
    typer.echo(
        f"truncated={len(truncated)} candidates={rep.n_candidates} extended={rep.n_extended} "
        f"missing_on_yahoo={rep.n_missing_on_yahoo} fetch_failed={len(rep.fetch_failed)} "
        f"rows_added={rep.n_rows_added} snapshots={sorted(per['snapshot'].dropna().unique())}"
    )
    if rep.missing_on_yahoo:
        typer.echo(f"missing on yahoo: {', '.join(rep.missing_on_yahoo)}")
    if rep.fetch_failed:
        typer.echo(f"fetch failed: {', '.join(rep.fetch_failed)}")
    if rep.sha_changed:
        typer.echo(
            "WARNING: re-downloaded Yahoo snapshots differ from the committed "
            f"results/raw_manifest.json: {', '.join(rep.sha_changed)}",
            err=True,
        )
    typer.echo(f"wrote {settings.paths.results / 'price_extension.csv'}")


@data_app.command("yahoo-aliases")
def data_yahoo_aliases(
    ctx: typer.Context,
    propose: Annotated[
        bool, typer.Option("--propose", help="Fetch candidates and measure the evidence.")
    ] = False,
    candidate: Annotated[
        list[str] | None,
        typer.Option("--candidate", help="Extra candidate TICKER=SYMBOL (repeatable)."),
    ] = None,
    slow_pause: Annotated[
        float, typer.Option(help="Base wait (s) of the one-symbol second pass for empty symbols.")
    ] = 8.0,
) -> None:
    """Without --propose, list the accepted `yahoo_aliases` of configs/ticker_map.yaml.

    With --propose, measure each candidate alias (built-in list for renamed companies, old
    symbols from the ticker-map renames of tickers missing on Yahoo, and --candidate) on the
    FNSPID and Yahoo close-to-close returns of common valid pre-holdout days (vendor splice
    dates excluded). Accepted only with >= 60 days, >= 95% of them with |FNSPID - Yahoo| <= 1%,
    and corr > 0.99 on the days with |diff| <= 10% (a few vendor bad prints do not reject a
    true alias; the plain corr is reported too). Writes results/yahoo_alias_candidates.csv and
    prints YAML entries (with the evidence as a comment) for the accepted ones; copying them
    into ticker_map.yaml is a manual, reviewed step."""
    from datetime import date, timedelta

    import pandas as pd

    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data import prices as prices_mod
    from nsa.data.jumps import (
        ALIAS_CANDIDATES,
        ALIAS_COLUMNS,
        alias_evidence,
        alias_yaml,
        fetch_reference_slow,
    )
    from nsa.data.loaders import load_prices, price_files, prices_dir, ticker_map

    settings = load_settings()
    tmap = ticker_map(settings)
    if not propose:
        for t, sym in sorted(tmap.yahoo_aliases.items()):
            typer.echo(f"{t}: {sym}")
        return
    pairs: dict[tuple[str, str], str] = {}
    for t, syms in ALIAS_CANDIDATES.items():
        for sym in syms:
            pairs[(t, sym)] = "built-in candidate"
    missing: set[str] = set()
    for name, col in [("jump_check_missing.csv", "ticker"), ("price_extension.csv", "ticker")]:
        path = settings.paths.results / name
        if path.is_file():
            df = pd.read_csv(path, comment="#")
            if "status" in df.columns:
                df = df[df["status"].isin(["missing_on_yahoo", "fetch_failed"])]
            missing |= set(df[col])
    for old, new in tmap.renames.items():
        canon = tmap.canonical(new, date.min)
        if canon in missing:
            pairs.setdefault((canon, old.replace(".", "-")), "ticker-map rename")
    for item in candidate or []:
        t, _, sym = item.partition("=")
        if not t or not sym:
            raise typer.BadParameter(f"expected TICKER=SYMBOL, got {item!r}")
        pairs[(tmap.canonical(t, date.min), sym.strip().upper())] = "--candidate"
    priced = {tmap.canonical(s, date.min) for s in price_files(prices_dir(settings))}
    start = settings.dates.dev_start - timedelta(days=365)
    end = settings.dates.holdout_start - timedelta(days=1)
    guard = _holdout_guard(ctx, settings, truncate=True)
    tickers = sorted({t for t, _ in pairs} & priced)
    local = load_prices(tickers, settings, guard, truncate=True, include_extensions=False)
    local = local[local["date"] >= pd.Timestamp(start)]
    symbols = sorted({sym for _, sym in pairs})
    ref, reasons = fetch_reference_slow(
        symbols, start, end, fetch=prices_mod.fetch_yfinance, slow_pause=slow_pause
    )
    ref = guard.check(ref)
    rows = []
    for (t, sym), source in sorted(pairs.items()):
        row = {"ticker": t, "yahoo_symbol": sym, "note": source}
        if t not in priced:
            row.update(n_overlap=0, accepted=False, note=f"{source}; no FNSPID price file")
        else:
            mine = local[local["ticker"] == t].drop(columns=["ticker", "source"])
            theirs = ref[ref["ticker_raw"] == sym]
            row.update(
                alias_evidence(
                    mine.assign(ticker_raw=t),
                    theirs.assign(ticker_raw=t),
                    exclude_dates=settings.prices.vendor_splice_dates,
                )
            )
            if sym in reasons:
                row["note"] = f"{source}; yahoo {reasons[sym]}"
        rows.append(row)
    out = pd.DataFrame(rows, columns=ALIAS_COLUMNS)
    out["n_overlap"] = out["n_overlap"].fillna(0).astype("int64")
    path = write_artifact(out, settings.paths.results / "yahoo_alias_candidates.csv", settings)
    typer.echo(out.to_string(index=False))
    typer.echo(f"wrote {path}")
    typer.echo("accepted (paste under yahoo_aliases: in configs/ticker_map.yaml):")
    typer.echo(alias_yaml(out, date.today()) or "  (none)")


@data_app.command("tz-audit")
def data_tz_audit(
    ctx: typer.Context,
    candidates: Annotated[
        list[str] | None, typer.Option("--tz", help="Candidate source timezones (repeatable).")
    ] = None,
) -> None:
    """Audit the timezone and time precision of news timestamps; write results/tz_audit/*.csv."""
    from datetime import timedelta

    import duckdb
    import pandas as pd

    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data import loaders
    from nsa.data.calendar import trading_sessions
    from nsa.data.tz_audit import (
        MOVE_PATTERN,
        SHARES_TRADING_PATTERN,
        date_only_reaction,
        hour_histogram,
        reaction_test,
        time_precision_table,
    )

    settings = load_settings()
    prices_dir = loaders.prices_dir(settings)
    if not loaders.price_files(prices_dir):
        raise typer.BadParameter(f"no ingested prices in {prices_dir}; run ingest-prices first")
    tzs = candidates or ["UTC", "America/New_York"]
    guard = _holdout_guard(ctx, settings, truncate=True)
    holdout = settings.dates.holdout_start
    # Pre-holdout rows only, whether or not the holdout was unlocked.
    light = loaders.load_news(["ts_source", "source_file"], settings, until=holdout)
    precision = time_precision_table(light)
    del light
    cols = ["ts_source", "ticker_raw", "title", "headline_hash", "publisher", "source_file"]
    src = loaders.news_query(cols, loaders.news_glob(settings), until=holdout)
    con = duckdb.connect()
    timed = con.sql(f"SELECT * FROM ({src}) WHERE ts_source != date_trunc('day', ts_source)").df()
    con.close()
    # Returns with every validity rule (joins, jump flags, vendor splices), pre-holdout.
    returns = loaders.load_returns(None, settings, guard, truncate=True)
    out = settings.paths.results / "tz_audit"
    write_artifact(precision, out / "time_precision.csv", settings)
    hours = hour_histogram(timed, by="source_file").reset_index()
    write_artifact(hours, out / "hour_histogram.csv", settings)
    by_pub = hour_histogram(timed)
    by_pub = by_pub[by_pub.sum().nlargest(30).index].reset_index()
    write_artifact(by_pub, out / "hour_histogram_by_publisher.csv", settings)
    result = reaction_test(
        timed,
        returns,
        tzs,
        cutoff=settings.news.cutoff,
        market_tz=settings.news.market_tz,
    )
    write_artifact(result, out / "reaction_test.csv", settings)
    # Date-only headlines: does the date stamp D describe session D-1, D or D+1?
    patterns = {"shares_trading": SHARES_TRADING_PATTERN, "moves": MOVE_PATTERN}
    either = " OR ".join(
        f"regexp_matches(title, '(?i){p}')"
        for p in patterns.values()  # no quotes inside
    )
    con = duckdb.connect()
    dated = con.sql(
        f"SELECT * FROM ({src}) WHERE ts_source = date_trunc('day', ts_source) AND ({either})"
    ).df()
    con.close()
    sessions = trading_sessions(
        (returns["date"].min() - timedelta(days=14)).date(), holdout + timedelta(days=14)
    )
    parts = [
        date_only_reaction(dated, returns, sessions, pat).assign(pattern=name)
        for name, pat in patterns.items()
    ]
    reaction_d = pd.concat(parts, ignore_index=True)
    reaction_d = reaction_d[["pattern", *[c for c in reaction_d.columns if c != "pattern"]]]
    write_artifact(reaction_d, out / "date_only_reaction.csv", settings)
    typer.echo(precision.to_string(index=False))
    typer.echo(f"rows with a time component (pre-holdout): {len(timed)}")
    typer.echo(result.to_string(index=False))
    typer.echo(f"date-only pattern rows (pre-holdout): {len(dated)}")
    typer.echo(reaction_d.to_string(index=False))


@data_app.command("unmatched-tickers")
def data_unmatched_tickers() -> None:
    """List S&P 500 members (2009-2023) missing from prices or news; write results/*.csv."""
    import duckdb
    import pandas as pd

    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.data import loaders
    from nsa.data.download import SP500_FILENAME
    from nsa.data.universe import (
        DEFAULT_TICKER_MAP,
        TickerMap,
        load_constituents,
        unmatched_tickers,
    )

    settings = load_settings()
    sp500 = settings.paths.raw / "sp500" / SP500_FILENAME
    prices_dir = loaders.prices_dir(settings)
    if not sp500.is_file():
        raise typer.BadParameter(f"missing constituents file: {sp500}")
    stems = set(loaders.price_files(prices_dir))
    news = loaders.news_query(["ticker_raw", "ts_source"], loaders.news_glob(settings))
    if not stems:
        raise typer.BadParameter(f"no ingested prices in {prices_dir}; run ingest-prices first")
    # Coverage counts only (rows per ticker); no returns are read.
    counts = (
        duckdb.connect()
        .sql(
            "SELECT ticker_raw, CAST(ts_source AS DATE) AS date, count(*) AS n "
            f"FROM ({news}) GROUP BY 1, 2"
        )
        .df()
    )
    if counts.empty:
        raise typer.BadParameter("no ingested news; run ingest-news first")
    result = unmatched_tickers(
        load_constituents(sp500),
        stems,
        counts,
        ticker_map=TickerMap.from_yaml(DEFAULT_TICKER_MAP),
        start=pd.Timestamp("2009-01-01").date(),
        end=settings.dates.data_end,
    )
    out = write_artifact(result, settings.paths.results / "unmatched_tickers.csv", settings)
    typer.echo(f"unmatched={len(result)} wrote {out}")


@data_app.command("ingest-factors")
def data_ingest_factors() -> None:
    """Parse Fama-French daily factors + momentum into data/processed/factors_daily.parquet."""
    from nsa.config import load_settings
    from nsa.data.factors import load_ff_daily

    settings = load_settings()
    ff = settings.paths.raw / "ff"
    factors = ff / "F-F_Research_Data_Factors_daily_CSV.zip"
    mom = ff / "F-F_Momentum_Factor_daily_CSV.zip"
    missing = [p for p in (factors, mom) if not p.is_file()]
    if missing:
        raise typer.BadParameter(f"missing input files: {', '.join(map(str, missing))}")
    df = load_ff_daily(factors, mom)
    out = settings.paths.processed / "factors_daily.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)  # not in results/: processed data
    typer.echo(
        f"rows={len(df)} range={df.index.min().date()}..{df.index.max().date()} "
        f"dropped_factors_only={df.attrs['dropped_factors_only']} "
        f"dropped_mom_only={df.attrs['dropped_mom_only']} wrote {out}"
    )


@data_app.command("build-panel")
def data_build_panel() -> None:
    """Build the daily news panel, member coverage and the go/no-go gate (news counts only)."""
    import pandas as pd

    from nsa.artifacts import write_artifact
    from nsa.config import config_hash, load_settings
    from nsa.data.coverage import (
        build_news_daily,
        coverage_by_year,
        coverage_table,
        evaluate_gate,
        holdout_coverage,
        panel_sessions,
    )
    from nsa.data.download import SP500_FILENAME
    from nsa.data.loaders import news_glob
    from nsa.data.universe import TickerMap, load_constituents

    settings = load_settings()
    sp500 = settings.paths.raw / "sp500" / SP500_FILENAME
    news_dir = settings.paths.processed / "news"
    if not sp500.is_file():
        raise typer.BadParameter(f"missing constituents file: {sp500}")
    if not any(news_dir.glob("**/*.parquet")):
        raise typer.BadParameter(f"no ingested news in {news_dir}; run ingest-news first")
    tmap = TickerMap.from_yaml(settings.paths.root / "configs" / "ticker_map.yaml")
    constituents = load_constituents(sp500)
    dates = settings.dates
    sessions = panel_sessions(dates.dev_start, dates.data_end)
    # No prices or returns are read anywhere in this command: coverage is news counts only.
    news_daily = build_news_daily(
        news_glob(settings),
        sessions,
        settings,
        constituents=constituents,
        ticker_map=tmap,
    )
    report = {**news_daily.attrs["report"], "config_hash": config_hash(settings)}
    nd_path = settings.paths.processed / "news_daily.parquet"
    news_daily.attrs = {}
    news_daily.to_parquet(nd_path, index=False)  # not in results/: processed data

    study = sessions[sessions >= pd.Timestamp(dates.dev_start)]
    cov = coverage_table(news_daily, constituents, study, dates.holdout_start, ticker_map=tmap)
    hold = holdout_coverage(news_daily, constituents, study, dates.holdout_start, ticker_map=tmap)
    by_year = coverage_by_year(news_daily, constituents, study, ticker_map=tmap)
    thresholds = settings.gate.model_dump()
    gate = evaluate_gate(cov, hold, **thresholds)

    res = settings.paths.results
    write_artifact(cov.reset_index(drop=True), res / "coverage.parquet", settings)
    write_artifact(hold, res / "holdout_coverage.csv", settings)
    # Four decimals, as the table has always been published.
    write_artifact(by_year.round(4), res / "coverage_by_year.csv", settings)
    gate_out = {**asdict(gate), "thresholds": thresholds, "config_hash": report["config_hash"]}
    write_artifact(gate_out, res / "gate.json", settings)
    write_artifact(report, res / "build_panel_report.json", settings)

    typer.echo(json.dumps(report, indent=2))
    typer.echo(by_year.to_string(index=False))
    typer.echo(f"wrote {nd_path} rows={len(news_daily)}")
    typer.echo(
        f"GATE: {'PASS' if gate.passed else 'FAIL'} n_eligible={gate.n_eligible} "
        f"holdout_months_covered={gate.holdout_months_covered}/{len(hold)}"
    )
    for reason in gate.reasons:
        typer.echo(f"  - {reason}")


@report_app.command("data-audit")
def report_data_audit(
    skip_collect: Annotated[
        bool,
        typer.Option(help="Reuse the summaries already in results/ (no processed-data reads)."),
    ] = False,
) -> None:
    """Write reports/data_audit.md and its figures from results/ (news counts only)."""
    from nsa.artifacts import _git_commit
    from nsa.config import config_hash, load_settings
    from nsa.reporting.data_audit import collect_audit_inputs, render_data_audit

    settings = load_settings()
    paths = settings.paths
    if not skip_collect:
        collect_audit_inputs(
            paths.processed / "news",
            paths.processed / "prices",
            paths.processed / "factors_daily.parquet",
            paths.results,
            settings=settings,
            holdout_start=settings.dates.holdout_start,
        )
    commit = _git_commit(paths.root)  # "+dirty" when tracked code differs from HEAD
    out_md = paths.reports / "data_audit.md"
    render_data_audit(
        paths.results,
        out_md,
        paths.reports / "figures" / "data_audit",
        manifest_path=paths.raw / "MANIFEST.json",
        config_hash=config_hash(settings),
        git_commit=commit,
        dev_start=settings.dates.dev_start,
        holdout_start=settings.dates.holdout_start,
        data_end=settings.dates.data_end,
    )
    typer.echo(f"wrote {out_md}")


@report_app.command("scoring")
def report_scoring(
    skip_collect: Annotated[
        bool,
        typer.Option(help="Reuse the scoring summaries already in results/ (no cache reads)."),
    ] = False,
) -> None:
    """Write reports/scoring_audit.md and its figures (development sessions only, no returns).

    Without --skip-collect, first summarises the score cache and the development part of the
    sentiment panel into results/scoring_*.csv and results/finbert_parity.json.
    """
    import sys

    from nsa.artifacts import _git_commit
    from nsa.config import config_hash, load_settings
    from nsa.reporting.scoring_report import collect_scoring_inputs, render_scoring_report

    settings = load_settings()
    paths = settings.paths

    def log(msg: str) -> None:
        typer.echo(msg)
        sys.stdout.flush()

    if not skip_collect:
        for p in collect_scoring_inputs(settings, log=log):
            log(f"wrote {p}")
    out_md = paths.reports / "scoring_audit.md"
    render_scoring_report(
        paths.results,
        out_md,
        paths.reports / "figures" / "scoring",
        holdout_start=settings.dates.holdout_start,
        vendor_splice_dates=tuple(settings.prices.vendor_splice_dates),
        git_commit=_git_commit(paths.root),
        config_hash=config_hash(settings),
    )
    typer.echo(f"wrote {out_md}")


@text_app.command("repeated-headlines")
def text_repeated_headlines(
    max_tickers: Annotated[
        int | None,
        typer.Option(
            help="Keep headlines on <= N tickers (default: text.repeated_headline_max_tickers)."
        ),
    ] = None,
    rescue_max: Annotated[
        int | None,
        typer.Option(
            help="Also keep rows on <= N tickers whose title names the company "
            "(default: text.repeated_headline_rescue_max when text.repeated_headline_rescue)."
        ),
    ] = None,
    no_rescue: Annotated[bool, typer.Option("--no-rescue", help="Disable the rescue.")] = False,
    no_filter: Annotated[
        bool, typer.Option("--no-filter", help="Variant without any filter (reference).")
    ] = False,
) -> None:
    """Measure headlines repeated across tickers; write results/repeated_headlines*.csv.

    Reads headlines only (no prices or returns). The configured rule writes
    repeated_headlines.csv; any other rule (robustness variants) writes a suffixed file such as
    repeated_headlines_max3.csv or repeated_headlines_nofilter.csv, never the canonical one.
    """
    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.text import repeats

    settings = load_settings()
    cfg = settings.text
    if max_tickers is not None and max_tickers < 1:
        raise typer.BadParameter(f"--max-tickers must be >= 1, got {max_tickers}")
    if no_filter:
        if max_tickers is not None or rescue_max is not None or no_rescue:
            raise typer.BadParameter("--no-filter takes no other rule option")
        threshold, rescue = None, None
    else:
        threshold = cfg.repeated_headline_max_tickers if max_tickers is None else max_tickers
        if no_rescue:
            if rescue_max is not None:
                raise typer.BadParameter("--no-rescue and --rescue-max are exclusive")
            rescue = None
        elif rescue_max is not None:
            rescue = rescue_max
        else:
            rescue = cfg.repeated_headline_rescue_max if cfg.repeated_headline_rescue else None
        if rescue is not None and rescue <= threshold:
            raise typer.BadParameter(
                f"rescue max {rescue} must exceed max tickers {threshold} (add --no-rescue?)"
            )
    default_rescue = cfg.repeated_headline_rescue_max if cfg.repeated_headline_rescue else None
    name = repeats.artifact_name(
        max_tickers=threshold,
        rescue_max=rescue,
        default=(cfg.repeated_headline_max_tickers, default_rescue),
    )
    table, summary = repeats.run_repeated_headlines(
        settings, max_tickers=threshold, rescue_max=rescue
    )
    out = write_artifact(table, settings.paths.results / name, settings)
    typer.echo(json.dumps(summary, indent=2, default=str))
    typer.echo(f"wrote {out}")


@text_app.command("export-finbert")
def text_export_finbert(
    force: Annotated[bool, typer.Option("--force", help="Re-export even if present.")] = False,
) -> None:
    """Export FinBERT (text.finbert_repo at text.finbert_revision) to ONNX fp32 and int8.

    fp32 is the canonical scoring model; int8 fails parity and is kept only as an option.
    Writes data/interim/models/finbert-<revision[:12]>-{fp32,int8}.onnx (ignored by git).
    """
    from nsa.config import load_settings
    from nsa.text import finbert

    settings = load_settings()
    cfg = settings.text
    if not cfg.finbert_revision:
        raise typer.BadParameter("set text.finbert_revision in the config first")
    fp32, int8 = finbert.onnx_paths(finbert.models_dir(settings), cfg.finbert_revision)
    if force or not (fp32.exists() and int8.exists()):
        finbert.export_onnx(
            cfg.finbert_repo,
            cfg.finbert_revision,
            finbert.models_dir(settings),
            max_length=cfg.max_length,
        )
    for path in (fp32, int8):
        typer.echo(f"{path} ({path.stat().st_size / 2**20:.0f} MiB)")
    typer.echo(f"labels: {finbert.model_metadata(int8)['labels']}")


def _int_list(value: str, name: str) -> list[int]:
    try:
        out = [int(v) for v in value.split(",") if v.strip()]
    except ValueError:
        msg = f"{name} must be comma-separated integers, got {value!r}"
        raise typer.BadParameter(msg) from None
    if not out or min(out) < 1:
        raise typer.BadParameter(f"{name} needs positive integers, got {value!r}")
    return out


@text_app.command("benchmark")
def text_benchmark(
    n: Annotated[int, typer.Option(help="Development headlines to score.")] = 10_000,
    threads: Annotated[str, typer.Option(help="Comma-separated onnxruntime threads.")] = "4,8",
    batch_sizes: Annotated[str, typer.Option(help="Comma-separated batch sizes.")] = "32,64,128",
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 2026,
    precision: Annotated[
        str | None,
        typer.Option(
            help="Comma-separated ONNX models to time: fp32, int8 (default text.finbert_precision)."
        ),
    ] = None,
) -> None:
    """Time the ONNX FinBERT scorer on n development headlines (no prices or returns).

    Every precision x threads x batch_size combination runs with and without length-sorted
    batches. Writes results/finbert_benchmark.csv (titles/s per configuration).
    """
    import pandas as pd

    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.text import finbert

    settings = load_settings()
    cfg = settings.text
    thread_list = _int_list(threads, "--threads")
    batch_list = _int_list(batch_sizes, "--batch-sizes")
    if precision is None:
        precision = cfg.finbert_precision
    precisions = [p.strip() for p in precision.split(",") if p.strip()]
    if not precisions or set(precisions) - {"int8", "fp32"}:
        raise typer.BadParameter(f"--precision takes int8 and/or fp32, got {precision!r}")
    titles = finbert.sample_dev_titles(settings, n, seed=seed)
    models = {prec: finbert.ensure_onnx(settings, precision=prec) for prec in precisions}
    tok = finbert.load_tokenizer(cfg.finbert_repo, cfg.finbert_revision)
    rows = []
    for prec in precisions:
        for n_threads in thread_list:
            for batch in batch_list:
                for sort in (False, True):
                    scorer = finbert.FinBertScorer(
                        models[prec], tok, cfg.max_length, batch, n_threads, sort_by_length=sort
                    )
                    scorer.score(titles[:batch])  # warm-up
                    row = {
                        "run_idx": len(rows),
                        "precision": prec,
                        **finbert.benchmark(scorer, titles),
                    }
                    rows.append(row)
                    typer.echo(
                        f"{prec} threads={n_threads} batch={batch} sort={sort}: "
                        f"{row['titles_per_s']:.1f} titles/s"
                    )
    table = pd.DataFrame(rows).sort_values("titles_per_s", ascending=False)
    out = write_artifact(table, settings.paths.results / "finbert_benchmark.csv", settings)
    typer.echo(f"wrote {out}")


@text_app.command("score")
def text_score(
    method: Annotated[str, typer.Option(help="lm, finbert or both.")] = "both",
    limit: Annotated[
        int | None, typer.Option(help="Score at most N new headlines per method in this run.")
    ] = None,
    chunk_size: Annotated[
        int | None, typer.Option(help="Headlines per cache part (default: lm 100k, finbert 16k).")
    ] = None,
    threads: Annotated[int, typer.Option(help="onnxruntime threads (FinBERT).")] = 8,
    batch_size: Annotated[
        int | None, typer.Option(help="FinBERT batch size (default: text.batch_size).")
    ] = None,
) -> None:
    """Score in-scope headlines into the resumable cache data/interim/scores/<method>/.

    Scope: distinct headlines with a session on S&P 500 members (dev_start..data_end) plus
    FAANG, after the repeated-headline rule. Reads headlines only (no prices or returns).
    Already cached headlines are skipped; a cache scored under another model fingerprint is
    refused. Writes results/scoring_report.json (entries of other methods are kept; each entry
    has its own commit and written_at).
    """
    import sys
    import time
    from datetime import UTC, datetime

    import pandas as pd

    from nsa import artifacts
    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.text import scoring

    if method not in ("lm", "finbert", "both"):
        raise typer.BadParameter(f"--method takes lm, finbert or both, got {method!r}")
    if limit is not None and limit < 0:
        raise typer.BadParameter(f"--limit must be >= 0, got {limit}")
    settings = load_settings()
    methods = ["lm", "finbert"] if method == "both" else [method]
    t0 = time.perf_counter()
    candidates = scoring.load_scope(settings)
    n_dev = int((candidates["first_session"] < pd.Timestamp(settings.dates.holdout_start)).sum())
    typer.echo(
        f"scope: {len(candidates):,} headlines ({n_dev:,} with a development session); "
        f"loaded in {time.perf_counter() - t0:.0f} s",
    )

    def progress(info: dict) -> None:
        rate = info["scored"] / info["seconds"] if info["seconds"] > 0 else float("nan")
        eta = info["remaining"] / rate / 3600 if rate > 0 else float("nan")
        typer.echo(
            f"[{info['method']}] chunk {info['chunks_done']}: {info['scored']:,} scored, "
            f"{info['remaining']:,} left, {rate:.1f} titles/s, ETA {eta:.2f} h"
        )
        sys.stdout.flush()

    path = settings.paths.results / "scoring_report.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    report = {k: v for k, v in previous.get("methods", {}).items() if k not in methods}
    batch_size = batch_size or settings.text.batch_size
    for m in methods:
        scorer = scoring.build_scorer(settings, m, threads=threads, batch_size=batch_size)
        rep = scoring.score_headlines(
            settings,
            m,
            limit=limit,
            scorer=scorer,
            candidates=candidates,
            chunk_size=chunk_size,
            progress=progress,
        )
        entry = rep.to_dict()
        if m == "finbert":
            entry.update(threads=threads, batch_size=batch_size)
        # Each method entry carries its own provenance: entries kept from earlier runs keep theirs.
        entry.update(
            commit=artifacts._git_commit(),
            written_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        report[m] = entry
        typer.echo(json.dumps({k: v for k, v in entry.items() if k != "fingerprint"}, default=str))
    out = write_artifact(
        {
            "scope": {"n_headlines": int(len(candidates)), "n_development": n_dev},
            "methods": dict(sorted(report.items())),
        },
        path,
        settings,
    )
    typer.echo(f"wrote {out}")


@text_app.command("build-sentiment")
def text_build_sentiment(
    shift_nasdaq_dateonly: Annotated[
        bool,
        typer.Option(
            "--shift-nasdaq-dateonly",
            help="Robustness: move Nasdaq 2009-2019 date-only stamps one day later before "
            "session assignment; writes sentiment_daily_shift.parquet only.",
        ),
    ] = False,
    variant_counts: Annotated[
        bool,
        typer.Option(help="Count the extra hashes the n<=3 and no-filter variants would need."),
    ] = True,
) -> None:
    """Build the daily sentiment panel from the score cache (data/processed/sentiment_daily*).

    Headlines in scoring scope only (no prices or returns); methods lm, lm_headline, finbert.
    Writes results/sentiment_panel_report.json (or sentiment_panel_shift_report.json) and, for
    the canonical panel, results/sentiment_panel_summary.csv.
    """
    import sys

    from nsa.artifacts import write_artifact
    from nsa.config import load_settings
    from nsa.features import sentiment

    settings = load_settings()

    def log(msg: str) -> None:
        typer.echo(msg)
        sys.stdout.flush()

    report = sentiment.build_sentiment(
        settings,
        shift_nasdaq=shift_nasdaq_dateonly,
        variant_counts=variant_counts and not shift_nasdaq_dateonly,
        log=log,
    )
    name = (
        "sentiment_panel_shift_report.json"
        if shift_nasdaq_dateonly
        else ("sentiment_panel_report.json")
    )
    out = write_artifact(report, settings.paths.results / name, settings)
    typer.echo(f"wrote {out}")
