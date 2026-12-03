from datetime import date

import pandas as pd
import pytest

from nsa.config import load_settings
from nsa.data.calendar import trading_sessions
from nsa.data.universe import TickerMap
from nsa.text.repeats import (
    distribution_table,
    filter_repeated,
    headline_ticker_counts,
    key_news,
)

ALL_EXT = "All_external.csv"
NASDAQ = "nasdaq_exteral_data.csv"
SESSIONS = trading_sessions(date(2021, 12, 1), date(2022, 1, 31))


@pytest.fixture
def tmap(tmp_path) -> TickerMap:
    path = tmp_path / "map.yaml"
    path.write_text("renames:\n  - {from: FB, to: META, since: 2022-06-09}\n", encoding="utf-8")
    return TickerMap.from_yaml(path)


def _keyed(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """Rows (session, ticker, headline_hash, source_file), already keyed."""
    df = pd.DataFrame(rows, columns=["session", "ticker", "headline_hash", "source_file"])
    df["session"] = pd.to_datetime(df["session"])
    return df


def test_filter_drops_headline_on_many_tickers():
    rows = [("2021-12-10", t, "market", NASDAQ) for t in ["A", "B", "C", "D"]]
    rows += [("2021-12-10", "A", "own", NASDAQ)]
    kept, counts = filter_repeated(_keyed(rows), max_tickers=3)
    assert list(kept["headline_hash"]) == ["own"]
    assert counts["rows_in"] == 5
    assert counts["rows_removed"] == 4


def test_filter_keeps_two_company_headline():
    rows = [("2021-12-10", t, "merger", ALL_EXT) for t in ["A", "B"]]
    kept, counts = filter_repeated(_keyed(rows), max_tickers=3)
    assert len(kept) == 2
    assert counts["rows_removed"] == 0


def test_filter_counts_tickers_per_session_and_once_per_ticker():
    # Same hash on 4 tickers but split over two sessions: 2 + 2, kept.
    rows = [("2021-12-10", t, "h", NASDAQ) for t in ["A", "B"]]
    rows += [("2021-12-13", t, "h", NASDAQ) for t in ["C", "D"]]
    # A repeated row of the same ticker (two raw symbols, two sources) counts once.
    rows += [("2021-12-10", "A", "h", ALL_EXT)]
    kept, counts = filter_repeated(_keyed(rows), max_tickers=2)
    assert len(kept) == 5
    assert counts["rows_removed"] == 0
    _, counts = filter_repeated(_keyed(rows), max_tickers=1)
    assert counts["rows_removed"] == 5


def test_counts_by_source_year():
    rows = [("2021-12-10", t, "h1", NASDAQ) for t in ["A", "B", "C", "D"]]
    rows += [("2021-12-10", "A", "own", NASDAQ), ("2021-12-10", "B", "own2", ALL_EXT)]
    rows += [("2022-01-10", t, "h2", NASDAQ) for t in ["A", "B", "C", "D", "E"]]
    _, counts = filter_repeated(_keyed(rows), max_tickers=3)
    table = pd.DataFrame(counts["by_source_year"]).set_index(["source_file", "year"])
    assert table.loc[(NASDAQ, 2021), "rows_in"] == 5
    assert table.loc[(NASDAQ, 2021), "rows_removed"] == 4
    assert table.loc[(NASDAQ, 2021), "share_removed"] == pytest.approx(0.8)
    assert table.loc[(NASDAQ, 2022), "rows_removed"] == 5
    assert table.loc[(ALL_EXT, 2021), "rows_removed"] == 0
    assert counts["max_tickers"] == 3


def test_key_news_date_only_session_and_canonical_ticker(tmap):
    settings = load_settings()
    assert settings.news.date_only_convention
    news = pd.DataFrame(
        {
            "ts_source": pd.to_datetime(
                ["2021-12-10 09:00", "2021-12-10 00:00", "2021-12-11 00:00"]
            ),
            "ticker_raw": ["FB", "META", "AAPL"],
            "headline_hash": ["h", "h", "h"],
            "source_file": [NASDAQ, ALL_EXT, NASDAQ],
        }
    )
    keyed = key_news(news, settings, SESSIONS, tmap)
    # Friday 2021-12-10 -> Monday 2021-12-13; Saturday 2021-12-11 -> Monday too.
    assert list(keyed["session"]) == [pd.Timestamp("2021-12-13")] * 3
    assert list(keyed["ticker"]) == ["META", "META", "AAPL"]


def test_headline_ticker_counts_uses_canonical_ids(tmap):
    settings = load_settings()
    news = pd.DataFrame(
        {
            "ts_source": pd.to_datetime(["2021-12-10", "2021-12-10", "2021-12-10", "2021-12-14"]),
            "ticker_raw": ["FB", "META", "AAPL", "AAPL"],
            "headline_hash": ["h", "h", "h", "h"],
            "source_file": [NASDAQ] * 4,
        }
    )
    counts = headline_ticker_counts(settings, news=news, sessions=SESSIONS, ticker_map=tmap)
    assert list(counts.columns) == ["headline_hash", "session", "n_tickers"]
    got = dict(zip(counts["session"], counts["n_tickers"], strict=True))
    assert got == {pd.Timestamp("2021-12-13"): 2, pd.Timestamp("2021-12-15"): 1}


def test_distribution_table_buckets_dev_only():
    rows = [("2021-12-10", t, "h11", NASDAQ) for t in "ABCDEFGHIJK"]  # 11 tickers
    rows += [("2021-12-10", t, "h4", NASDAQ) for t in "ABCD"]
    rows += [("2021-12-10", "A", "h1", NASDAQ)]
    rows += [("2022-01-10", t, "late", NASDAQ) for t in "AB"]  # holdout: excluded
    dist = distribution_table(_keyed(rows), until=date(2022, 1, 1))
    d = dist.set_index("bucket")
    assert list(dist["bucket"]) == ["1", "2", "3", "4-5", "6-10", ">10"]
    assert d.loc["1", "rows"] == 1
    assert d.loc["4-5", "rows"] == 4
    assert d.loc[">10", "rows"] == 11
    assert d.loc[">10", "headlines"] == 1
    assert d.loc["2", "rows"] == 0
    assert d["share_rows"].sum() == pytest.approx(1.0)
    assert d.loc["1", "share_headlines"] == pytest.approx(1 / 3)
    assert set(dist["source_file"]) == {NASDAQ}


def test_cli_lists_repeated_headlines_command():
    from typer.testing import CliRunner

    from nsa.cli import app

    result = CliRunner().invoke(app, ["text", "--help"])
    assert result.exit_code == 0
    assert "repeated-headlines" in result.output
