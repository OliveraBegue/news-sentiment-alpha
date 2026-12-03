from datetime import date

import pandas as pd
import pytest

from nsa.config import load_settings
from nsa.data.calendar import trading_sessions
from nsa.data.universe import TickerMap
from nsa.text.repeats import (
    artifact_name,
    build_report,
    count_tickers,
    distribution_table,
    filter_repeated,
    headline_ticker_counts,
    key_news,
    trailing_news_days,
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


def _titled(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
    """Rows (session, ticker, headline_hash, source_file, title); ticker_raw = ticker."""
    df = pd.DataFrame(rows, columns=["session", "ticker", "headline_hash", "source_file", "title"])
    df["session"] = pd.to_datetime(df["session"])
    return df.assign(ticker_raw=df["ticker"])


NAMES = {"KO": {("coca", "cola")}, "PEP": {("pepsico",)}, "MSFT": {("microsoft",)}}


def test_rescue_keeps_two_three_ticker_rows_naming_the_company():
    title = "Coca-Cola beats; rivals lag"
    rows = [("2021-12-10", t, "h2", NASDAQ, title) for t in ["KO", "PEP"]]
    rows += [
        ("2021-12-10", t, "h4", ALL_EXT, "Coca-Cola leads drinks") for t in "KO PEP A B".split()
    ]
    rows += [("2021-12-10", "MSFT", "own", ALL_EXT, "Cloud demand")]
    news = _titled(rows)
    kept, rep = filter_repeated(news, 1, rescue_max=3, name_table=NAMES)
    # KO is named in the 2-ticker headline: rescued. PEP is not. The 4-ticker headline is
    # dropped even for KO (above rescue_max). The 1-ticker headline is kept unconditionally.
    assert sorted(zip(kept["headline_hash"], kept["ticker"], strict=True)) == [
        ("h2", "KO"),
        ("own", "MSFT"),
    ]
    assert rep["rows_rescued"] == 1
    assert rep["rows_removed"] == 5
    assert rep["rescue_max"] == 3
    table = pd.DataFrame(rep["by_source_year"]).set_index(["source_file", "year"])
    assert table.loc[(NASDAQ, 2021), "rows_rescued"] == 1
    assert table.loc[(NASDAQ, 2021), "rows_removed"] == 1
    assert table.loc[(ALL_EXT, 2021), "rows_rescued"] == 0


def test_rescue_requires_titles_and_names():
    news = _titled([("2021-12-10", "KO", "h", NASDAQ, "x")])
    with pytest.raises(ValueError, match="name_table"):
        filter_repeated(news, 1, rescue_max=3)
    with pytest.raises(ValueError, match="rescue_max"):
        filter_repeated(news, 3, rescue_max=3, name_table=NAMES)


def test_rows_without_session_or_ticker_are_kept():
    rows = [("2021-12-10", t, "h", NASDAQ) for t in ["A", "B"]]
    news = _keyed(rows)
    extra = pd.DataFrame(
        {
            "session": pd.to_datetime([None, "2021-12-10"]),
            "ticker": ["A", None],
            "headline_hash": ["x", "y"],
            "source_file": [NASDAQ, NASDAQ],
        }
    )
    news = pd.concat([news, extra], ignore_index=True)
    kept, rep = filter_repeated(news, 1)
    assert sorted(kept["headline_hash"]) == ["x", "y"]
    assert rep["rows_removed"] == 2


def test_no_filter_keeps_everything():
    rows = [("2021-12-10", t, "h", NASDAQ) for t in "ABCDEF"]
    kept, rep = filter_repeated(_keyed(rows), None)
    assert len(kept) == 6
    assert rep["rows_removed"] == 0
    assert rep["max_tickers"] is None


@pytest.mark.parametrize("bad", [0, -1])
def test_max_tickers_below_one_rejected(bad):
    with pytest.raises(ValueError, match="max_tickers"):
        filter_repeated(_keyed([("2021-12-10", "A", "h", NASDAQ)]), bad)


def test_precomputed_counts_on_subset_match_full_input():
    rows = [("2021-12-10", t, "h3", NASDAQ) for t in ["A", "B"]]
    rows += [("2021-12-10", "C", "h3", ALL_EXT)]
    rows += [("2021-12-10", "A", "own", NASDAQ)]
    full = _keyed(rows)
    counts = count_tickers(full)
    kept_full, _ = filter_repeated(full, 2)
    subset = full[full["source_file"] == NASDAQ]
    kept_sub, rep = filter_repeated(subset, 2, counts=counts)
    assert sorted(kept_sub["headline_hash"]) == ["own"]
    assert kept_sub.equals(kept_full[kept_full["source_file"] == NASDAQ])
    # Without the counts the subset sees only 2 tickers on h3 and keeps it.
    kept_naive, _ = filter_repeated(subset, 2)
    assert len(kept_naive) == 3


def test_per_source_counting():
    rows = [("2021-12-10", t, "h", NASDAQ) for t in ["A", "B"]]
    rows += [("2021-12-10", t, "h", ALL_EXT) for t in ["C", "D"]]
    _, joint = filter_repeated(_keyed(rows), 2)
    _, per = filter_repeated(_keyed(rows), 2, per_source=True)
    assert joint["rows_removed"] == 4 and joint["counting"] == "joint"
    assert per["rows_removed"] == 0 and per["counting"] == "per_source"
    counts = count_tickers(_keyed(rows), per_source=True)
    assert list(counts.columns) == ["headline_hash", "session", "source_file", "n_tickers"]
    assert counts["n_tickers"].tolist() == [2, 2]


def test_trailing_news_days_strict_past_window():
    sessions = pd.DatetimeIndex(pd.to_datetime([f"2021-12-{d:02d}" for d in range(1, 9)]))
    kept = pd.DataFrame(
        {
            "session": pd.to_datetime(["2021-12-01", "2021-12-01", "2021-12-02", "2021-12-05"]),
            "ticker": ["A", "A", "A", "A"],
        }
    )
    members = pd.DataFrame(
        {
            "session": pd.to_datetime(["2021-12-04", "2021-12-06", "2021-12-08", "2021-12-08"]),
            "ticker": ["A", "A", "A", "B"],
        }
    )
    got = trailing_news_days(kept, members, sessions, window=3)
    # 12-04: window 12-01..12-03 -> 2 news days; 12-06: 12-03..12-05 -> 1; 12-08: 12-05..12-07
    # -> 1; B has none. Only rows with a full window (position >= 3) are returned.
    assert got.tolist() == [2, 1, 1, 0]
    first = pd.DataFrame({"session": pd.to_datetime(["2021-12-02"]), "ticker": ["A"]})
    assert trailing_news_days(kept, first, sessions, window=3).empty


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"max_tickers": 1, "rescue_max": 3}, "repeated_headlines.csv"),
        ({"max_tickers": 3, "rescue_max": None}, "repeated_headlines_max3.csv"),
        ({"max_tickers": None, "rescue_max": None}, "repeated_headlines_nofilter.csv"),
        ({"max_tickers": 1, "rescue_max": None}, "repeated_headlines_max1.csv"),
        ({"max_tickers": 2, "rescue_max": 5}, "repeated_headlines_max2_rescue5.csv"),
    ],
)
def test_artifact_name_suffixes_non_default_runs(kwargs, name):
    assert artifact_name(**kwargs, default=(1, 3)) == name


def test_build_report_sections():
    rows = [("2021-12-10", t, "h2", NASDAQ, "Coca-Cola beats") for t in ["KO", "PEP"]]
    rows += [("2021-12-10", "MSFT", "own", ALL_EXT, "Cloud demand")]
    rows += [("2022-01-10", t, "late", NASDAQ, "Market wrap") for t in ["KO", "PEP"]]
    keyed = _titled(rows)
    members = pd.DataFrame(
        {"session": pd.to_datetime(["2021-12-13"] * 3), "ticker": ["KO", "PEP", "XYZ"]}
    )
    table, summary = build_report(
        keyed,
        max_tickers=1,
        rescue_max=3,
        name_table=NAMES,
        members=members,
        sessions=SESSIONS,
        holdout_start=date(2022, 1, 1),
        window=5,
    )
    sections = set(table["section"])
    assert sections == {"dev_distribution", "removed", "coverage", "name_table"}
    removed = table[table["section"] == "removed"]
    assert set(removed["counting"]) == {"joint", "per_source"}
    joint = removed[removed["counting"] == "joint"].set_index(["source_file", "year"])
    assert joint.loc[(NASDAQ, 2021), "rows_rescued"] == 1
    assert joint.loc[(NASDAQ, 2022), "rows_removed"] == 2
    per = removed[removed["counting"] == "per_source"].set_index(["source_file", "year"])
    assert per.loc[(NASDAQ, 2021), "rows_removed"] == 1
    names = table[table["section"] == "name_table"].set_index("metric")
    # Dev members KO, PEP, XYZ: 2 of 3 have a name.
    assert names.loc["dev_members_with_name", "value"] == pytest.approx(2 / 3)
    cov = table[table["section"] == "coverage"].set_index("metric")
    assert "median_trailing_news_days" in cov.index
    assert summary["joint"]["rows_rescued"] == 2 - 1  # PEP is not named
    assert summary["name_coverage"] == pytest.approx(2 / 3)


def test_build_report_no_filter_has_no_name_section():
    keyed = _titled([("2021-12-10", "KO", "h", NASDAQ, "x")])
    members = pd.DataFrame({"session": pd.to_datetime(["2021-12-13"]), "ticker": ["KO"]})
    table, _ = build_report(
        keyed,
        max_tickers=None,
        rescue_max=None,
        name_table=None,
        members=members,
        sessions=SESSIONS,
        holdout_start=date(2022, 1, 1),
        window=5,
    )
    assert "name_table" not in set(table["section"])
    assert (table.loc[table["section"] == "removed", "rows_removed"] == 0).all()


@pytest.fixture
def cli_calls(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import nsa.artifacts
    import nsa.text.repeats as rep

    calls: dict = {}
    settings = SimpleNamespace(
        paths=SimpleNamespace(results=tmp_path),
        text=SimpleNamespace(
            repeated_headline_max_tickers=1,
            repeated_headline_rescue_max=3,
            repeated_headline_rescue=True,
        ),
    )
    monkeypatch.setattr("nsa.config.load_settings", lambda: settings)

    def fake_run(s, *, max_tickers, rescue_max):
        calls["args"] = (max_tickers, rescue_max)
        return pd.DataFrame({"section": ["x"]}), {"joint": {"rows_in": 0}}

    def fake_write(obj, path, s):
        calls["path"] = path
        return path

    monkeypatch.setattr(rep, "run_repeated_headlines", fake_run)
    monkeypatch.setattr(nsa.artifacts, "write_artifact", fake_write)
    return calls


@pytest.mark.parametrize(
    ("args", "expected", "name"),
    [
        ([], (1, 3), "repeated_headlines.csv"),
        (["--max-tickers", "3", "--no-rescue"], (3, None), "repeated_headlines_max3.csv"),
        (["--no-filter"], (None, None), "repeated_headlines_nofilter.csv"),
        (
            ["--max-tickers", "2", "--rescue-max", "4"],
            (2, 4),
            "repeated_headlines_max2_rescue4.csv",
        ),
    ],
)
def test_cli_resolves_rule_and_suffixes_variants(cli_calls, args, expected, name):
    from typer.testing import CliRunner

    from nsa.cli import app

    result = CliRunner().invoke(app, ["text", "repeated-headlines", *args])
    assert result.exit_code == 0, result.output
    assert cli_calls["args"] == expected
    assert cli_calls["path"].name == name


@pytest.mark.parametrize(
    "args",
    [
        ["--max-tickers", "0"],
        ["--max-tickers", "3"],  # rescue_max 3 from config does not exceed it
        ["--no-filter", "--max-tickers", "2"],
    ],
)
def test_cli_rejects_bad_rule(cli_calls, args):
    from typer.testing import CliRunner

    from nsa.cli import app

    result = CliRunner().invoke(app, ["text", "repeated-headlines", *args])
    assert result.exit_code != 0
    assert "args" not in cli_calls
