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
app.add_typer(data_app, name="data")
app.add_typer(report_app, name="report")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


class Source(StrEnum):
    fnspid_news = "fnspid-news"
    fnspid_prices = "fnspid-prices"
    sp500 = "sp500"
    ff = "ff"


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
    for path in paths:
        entry = dl.manifest_entry(raw, path)
        typer.echo(f"{entry['file']}  {entry['bytes']} bytes  sha256={entry['sha256'][:12]}")


@data_app.command("ingest-news")
def data_ingest_news() -> None:
    """Ingest FNSPID news CSVs into year-partitioned Parquet and save the ingest report."""
    from nsa.config import load_settings
    from nsa.data.news import ingest_news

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
    )
    out = settings.paths.results / "ingest_news_report.json"
    report.save(out)
    typer.echo(json.dumps(asdict(report), indent=2))
    if report.rows_read and report.rows_rejected / report.rows_read > 0.005:
        typer.echo("WARNING: rejected rows exceed 0.5% of rows read; investigate.", err=True)
        raise typer.Exit(code=1)


@data_app.command("ingest-prices")
def data_ingest_prices() -> None:
    """Ingest the FNSPID price ZIP into per-ticker Parquet and save the ingest report."""
    from nsa.config import load_settings
    from nsa.data.prices import ingest_fnspid_prices

    settings = load_settings()
    zip_path = settings.paths.raw / "fnspid" / "Stock_price" / "full_history.zip"
    if not zip_path.is_file():
        raise typer.BadParameter(f"missing input file: {zip_path}")
    report = ingest_fnspid_prices(zip_path, settings.paths.processed / "prices")
    report.save(settings.paths.results / "ingest_prices_report.json")
    typer.echo(json.dumps(asdict(report), indent=2))


@data_app.command("crosscheck-prices")
def data_crosscheck_prices(
    n_tickers: Annotated[int, typer.Option(help="Number of random tickers.")] = 30,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 2026,
) -> None:
    """Compare ingested FNSPID prices with yfinance on a random ticker sample (pre-holdout only)."""
    import random
    from datetime import timedelta

    import pandas as pd

    from nsa.config import load_settings
    from nsa.data.prices import compare_sources, fetch_yfinance
    from nsa.validation.holdout import guard_from_settings

    settings = load_settings()
    prices_dir = settings.paths.processed / "prices"
    stems = sorted(p.stem for p in prices_dir.glob("*.parquet"))
    if not stems:
        raise typer.BadParameter(f"no ingested prices in {prices_dir}; run ingest-prices first")
    sample = sorted(random.Random(seed).sample(stems, min(n_tickers, len(stems))))
    start = settings.dates.dev_start
    end = settings.dates.holdout_start - timedelta(days=1)
    fnspid = pd.concat([pd.read_parquet(prices_dir / f"{t}.parquet") for t in sample])
    guard = guard_from_settings(settings)
    fnspid = guard.truncate(fnspid)
    fnspid = fnspid[fnspid["date"] >= pd.Timestamp(start)]
    yf_prices = guard.check(fetch_yfinance(sample, start, end))
    result = compare_sources(fnspid, yf_prices)
    out = settings.paths.results / "price_crosscheck.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    mean_corr = float(result["return_corr"].mean()) if len(result) else float("nan")
    missing = sorted(set(sample) - set(result["ticker_raw"]))
    n_nan_corr = int(result["return_corr"].isna().sum())
    typer.echo(f"sampled={len(sample)} compared={len(result)} missing_on_yfinance={missing}")
    typer.echo(f"tickers_with_nan_corr={n_nan_corr}")
    if len(result) == 0 or mean_corr != mean_corr:
        typer.echo("ERROR: no ticker could be compared (empty or NaN correlations).", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"mean_return_corr={mean_corr:.6f}")
    primary = "FNSPID" if mean_corr > 0.999 else "yfinance"
    typer.echo(f"primary price source by rule (mean corr > 0.999): {primary}")


@data_app.command("tz-audit")
def data_tz_audit(
    candidates: Annotated[
        list[str] | None, typer.Option("--tz", help="Candidate source timezones (repeatable).")
    ] = None,
) -> None:
    """Audit the timezone and time precision of news timestamps; write results/tz_audit/*.csv."""
    import duckdb
    import pandas as pd

    from nsa.config import load_settings
    from nsa.data.tz_audit import hour_histogram, reaction_test, time_precision_table
    from nsa.validation.holdout import guard_from_settings

    settings = load_settings()
    glob = (settings.paths.processed / "news" / "**" / "*.parquet").as_posix()
    prices_dir = settings.paths.processed / "prices"
    files = sorted(prices_dir.glob("*.parquet"))
    if not files:
        raise typer.BadParameter(f"no ingested prices in {prices_dir}; run ingest-prices first")
    tzs = candidates or ["UTC", "America/New_York"]
    guard = guard_from_settings(settings)
    holdout = settings.dates.holdout_start.isoformat()
    src = f"read_parquet('{glob}', hive_partitioning=true)"
    con = duckdb.connect()
    # Pre-holdout rows only: the audit must not look at holdout-period data.
    light = con.sql(
        f"SELECT ts_source, source_file FROM {src} WHERE ts_source < TIMESTAMP '{holdout}'"
    ).df()
    precision = time_precision_table(light)
    del light
    timed = con.sql(
        f"SELECT ts_source, ticker_raw, title, publisher, source_file FROM {src} "
        f"WHERE ts_source < TIMESTAMP '{holdout}' AND ts_source != date_trunc('day', ts_source)"
    ).df()
    prices = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    prices = guard.truncate(prices)
    out = settings.paths.results / "tz_audit"
    out.mkdir(parents=True, exist_ok=True)
    precision.to_csv(out / "time_precision.csv", index=False)
    hour_histogram(timed, by="source_file").to_csv(out / "hour_histogram.csv")
    top = timed["publisher"].value_counts().head(30).index
    hour_histogram(timed[timed["publisher"].isin(top)]).to_csv(
        out / "hour_histogram_by_publisher.csv"
    )
    result = reaction_test(
        timed,
        prices,
        tzs,
        cutoff=settings.news.cutoff,
        market_tz=settings.news.market_tz,
    )
    result.to_csv(out / "reaction_test.csv", index=False)
    typer.echo(precision.to_string(index=False))
    typer.echo(f"rows with a time component (pre-holdout): {len(timed)}")
    typer.echo(result.to_string(index=False))
