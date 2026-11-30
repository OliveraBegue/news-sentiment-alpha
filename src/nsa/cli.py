"""Command-line interface for nsa."""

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
