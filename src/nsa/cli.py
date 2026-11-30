"""Command-line interface for nsa."""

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
