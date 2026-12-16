import inspect
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from nsa.cli import app
from nsa.config import Settings, load_settings
from nsa.data.calendar import trading_sessions
from nsa.data.coverage import (
    GateResult,
    build_news_daily,
    coverage_by_year,
    coverage_table,
    evaluate_gate,
    holdout_coverage,
    panel_sessions,
)
from nsa.data.universe import TickerMap, load_constituents

ALL_EXT = "All_external.csv"
NASDAQ = "nasdaq_exteral_data.csv"


@pytest.fixture
def tmap(tmp_path: Path) -> TickerMap:
    path = tmp_path / "map.yaml"
    path.write_text(
        "renames:\n"
        "  - {from: FB, to: META, since: 2022-06-09}\n"
        "  - {from: KORS, to: CPRI, since: 2019-01-02}\n",
        encoding="utf-8",
    )
    return TickerMap.from_yaml(path)


def _constituents(tmp_path: Path, body: str) -> pd.DataFrame:
    path = tmp_path / "sp500.csv"
    path.write_text("date,tickers\n" + body, encoding="utf-8")
    return load_constituents(path)


def _settings(date_only: bool, source_tz: str = "America/New_York") -> Settings:
    s = load_settings()
    news = s.news.model_copy(update={"date_only_convention": date_only, "source_tz": source_tz})
    return s.model_copy(update={"news": news})


def _news(rows: list[tuple]) -> pd.DataFrame:
    """rows: (ts_source, ticker_raw, headline_hash, publisher, source_file)."""
    df = pd.DataFrame(
        rows, columns=["ts_source", "ticker_raw", "headline_hash", "publisher", "source_file"]
    )
    df["ts_source"] = pd.to_datetime(df["ts_source"]).astype("datetime64[ns]")
    return df


def _sessions(start: str, end: str) -> pd.DatetimeIndex:
    return trading_sessions(date.fromisoformat(start), date.fromisoformat(end))


def _by_hash(news: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Map each (unique) headline hash to its assigned session via one-row-per-hash news."""
    out = {}
    for h in news["headline_hash"]:
        sub = news[news["headline_hash"] == h]
        res = build_news_daily(sub, SESSIONS_2021, SETTINGS_CUTOFF)
        out[h] = res["session"].iloc[0] if len(res) else pd.NaT
    return out


SESSIONS_2021 = _sessions("2021-01-04", "2021-12-31")
SETTINGS_CUTOFF = _settings(date_only=False)


# --------------------------------------------------------------------------- build_news_daily


def test_build_news_daily_respects_cutoff():
    # Explicit timestamps (date_only_convention=False), source tz = market tz.
    news = _news(
        [
            ("2021-03-10 15:29:00", "AAPL", "h1", "p", ALL_EXT),
            ("2021-03-10 15:31:00", "AAPL", "h2", "p", ALL_EXT),
            ("2021-03-10 15:30:00", "AAPL", "h3", "p", ALL_EXT),
        ]
    )
    got = _by_hash(news)
    assert got["h1"] == pd.Timestamp("2021-03-10")
    assert got["h2"] == pd.Timestamp("2021-03-11")  # 15:31 ET -> next session
    assert got["h3"] == pd.Timestamp("2021-03-11")  # cutoff is strict


@pytest.mark.parametrize(
    "stamp, expected",
    [
        ("2021-03-10 00:00:00", "2021-03-11"),  # date-only stamp on a session day
        ("2021-03-10 09:00:00", "2021-03-11"),  # morning time is ignored: next session
        ("2021-03-10 20:00:00", "2021-03-11"),
        ("2021-03-12 00:00:00", "2021-03-15"),  # Friday -> Monday
        ("2021-03-13 00:00:00", "2021-03-15"),  # Saturday -> Monday
        ("2021-01-15 10:00:00", "2021-01-19"),  # Friday -> Tuesday (MLK day holiday)
    ],
)
def test_date_only_convention_goes_to_next_session(stamp, expected):
    news = _news([(stamp, "AAPL", "h", "p", ALL_EXT)])
    for tz in ("UTC", "America/New_York", "Asia/Tokyo"):  # source_tz must not matter
        nd = build_news_daily(news, SESSIONS_2021, _settings(date_only=True, source_tz=tz))
        assert list(nd["session"]) == [pd.Timestamp(expected)]


def test_cutoff_mode_uses_source_tz():
    # 19:00 UTC on 2021-03-10 is 14:00 ET (before cutoff); read as ET it is after the cutoff.
    news = _news([("2021-03-10 19:00:00", "AAPL", "h", "p", ALL_EXT)])
    utc = build_news_daily(news, SESSIONS_2021, _settings(False, "UTC"))
    et = build_news_daily(news, SESSIONS_2021, _settings(False, "America/New_York"))
    assert utc["session"].iloc[0] == pd.Timestamp("2021-03-10")
    assert et["session"].iloc[0] == pd.Timestamp("2021-03-11")


def test_build_news_daily_canonical_ids_counts_and_sources(tmp_path, tmap):
    cons = _constituents(tmp_path, '2021-01-04,"FB,AAPL,KORS,CPRI"\n')
    news = _news(
        [
            ("2021-03-10", "FB", "a", "p1", ALL_EXT),
            ("2021-03-10", "meta", "a", "p2", NASDAQ),  # same headline under the new symbol
            ("2021-03-10", "META", "b", None, NASDAQ),
            ("2021-03-10", "KORS", "c", "p1", ALL_EXT),
            ("2021-03-10", "CPRI", "c", "p1", ALL_EXT),
            ("2021-03-10", "XYZ", "d", "p1", ALL_EXT),  # never a member
        ]
    )
    nd = build_news_daily(news, SESSIONS_2021, _settings(True), constituents=cons, ticker_map=tmap)
    nd = nd.set_index("ticker")
    assert set(nd.index) == {"META", "CPRI", "XYZ"}
    assert (nd["session"] == pd.Timestamp("2021-03-11")).all()
    meta = nd.loc["META"]
    assert meta["n_headlines"] == 3
    assert meta["n_unique_headlines"] == 2
    assert meta["publishers"] == 2  # distinct non-null publishers
    assert meta["n_headlines_all_external"] == 1
    assert meta["n_headlines_nasdaq"] == 2
    assert nd.loc["CPRI", "n_headlines"] == 2
    assert nd.loc["CPRI", "n_unique_headlines"] == 1
    assert bool(meta["is_member"]) and bool(nd.loc["CPRI", "is_member"])
    assert not bool(nd.loc["XYZ", "is_member"])
    report = nd.attrs["report"]
    assert report["rows_not_member_on_session"] == 1
    assert report["n_tickers"] == 3
    assert report["n_sessions"] == 1


def test_build_news_daily_report_accounting(tmp_path, tmap):
    cons = _constituents(tmp_path, '2021-01-04,"AAPL"\n')
    sessions = _sessions("2021-03-01", "2021-03-31")
    news = _news(
        [
            ("1969-12-31", "AAPL", "epoch", "p", ALL_EXT),  # before sessions[0]
            ("2008-06-01", "AAPL", "old", "p", ALL_EXT),  # before sessions[0]
            ("2021-02-25", "AAPL", "before", "p", ALL_EXT),  # before sessions[0]
            ("2021-03-31", "AAPL", "after", "p", ALL_EXT),  # rolls past the last session
            ("2021-03-10", "AAPL", "ok1", "p", ALL_EXT),
            ("2021-03-10", "MSFT", "ok2", "p", NASDAQ),  # not a member
        ]
    )
    nd = build_news_daily(news, sessions, _settings(True), constituents=cons, ticker_map=tmap)
    r = nd.attrs["report"]
    assert r["rows_in"] == 6
    assert "rows_dropped_pre2009" not in r
    assert r["rows_unassigned"] == 4  # epoch and 2008 rows are no longer pre-filtered
    assert r["rows_assigned"] == 2
    assert r["rows_in"] == r["rows_assigned"] + r["rows_unassigned"]
    assert r["rows_not_member_on_session"] == 1
    assert int(nd["n_headlines"].sum()) == r["rows_assigned"]


def test_build_news_daily_without_constituents_has_no_member_flag():
    news = _news([("2021-03-10", "AAPL", "h", "p", ALL_EXT)])
    nd = build_news_daily(news, SESSIONS_2021, _settings(True))
    assert "is_member" not in nd.columns
    assert nd.attrs["report"]["rows_not_member_on_session"] is None


def test_build_news_daily_reads_parquet_glob(tmp_path):
    news = _news(
        [("2021-03-10", "AAPL", "h", "p", ALL_EXT), ("2021-03-11", "AAPL", "g", "p", NASDAQ)]
    )
    news["title"] = "unused"
    (tmp_path / "news" / "year=2021").mkdir(parents=True)
    news.to_parquet(tmp_path / "news" / "year=2021" / "part.parquet")
    glob = (tmp_path / "news" / "**" / "*.parquet").as_posix()
    nd = build_news_daily(glob, SESSIONS_2021, _settings(True))
    assert list(nd["session"]) == [pd.Timestamp("2021-03-11"), pd.Timestamp("2021-03-12")]
    assert list(nd["n_headlines"]) == [1, 1]


def test_panel_sessions_start_one_session_before_dev_start():
    sess = panel_sessions(date(2010, 1, 1), date(2010, 1, 31))
    assert sess[0] == pd.Timestamp("2009-12-31")
    assert sess[1] == pd.Timestamp("2010-01-04")
    assert sess[-1] == pd.Timestamp("2010-01-29")


def test_first_dev_session_receives_prior_day_news():
    sess = panel_sessions(date(2010, 1, 1), date(2010, 1, 31))
    news = _news([("2009-12-31", "AAPL", "h", "p", ALL_EXT)])
    nd = build_news_daily(news, sess, _settings(True))
    assert list(nd["session"]) == [pd.Timestamp("2010-01-04")]


# --------------------------------------------------------------------------- coverage_table


def _nd(rows: list[tuple]) -> pd.DataFrame:
    """rows: (session, ticker, n_all_external, n_nasdaq)."""
    df = pd.DataFrame(
        rows, columns=["session", "ticker", "n_headlines_all_external", "n_headlines_nasdaq"]
    )
    df["session"] = pd.to_datetime(df["session"]).astype("datetime64[ns]")
    df["n_headlines"] = df["n_headlines_all_external"] + df["n_headlines_nasdaq"]
    df["n_unique_headlines"] = df["n_headlines"]
    df["publishers"] = 1
    return df


def test_coverage_counts_only_member_days(tmp_path, tmap):
    # NEWCO joins on 2021-03-08; AAPL is a member throughout.
    cons = _constituents(tmp_path, '2021-03-01,"AAPL"\n2021-03-08,"AAPL,NEWCO"\n')
    sessions = _sessions("2021-03-01", "2021-03-12")  # 10 sessions
    nd = _nd(
        [
            ("2021-03-02", "NEWCO", 1, 0),  # before membership: ignored
            ("2021-03-03", "NEWCO", 1, 0),  # before membership: ignored
            ("2021-03-09", "NEWCO", 1, 0),
            ("2021-03-10", "NEWCO", 0, 2),
            ("2021-03-02", "AAPL", 1, 1),
            ("2021-03-02", "XYZ", 5, 0),  # never a member
        ]
    )
    cov = coverage_table(nd, cons, sessions, date(2022, 1, 1), ticker_map=tmap).set_index("ticker")
    assert set(cov.index) == {"AAPL", "NEWCO"}
    assert cov.loc["NEWCO", "days_member"] == 5
    assert cov.loc["NEWCO", "days_with_news"] == 2
    assert cov.loc["NEWCO", "frac_days_with_news"] == pytest.approx(0.4)
    assert cov.loc["NEWCO", "first_news"] == pd.Timestamp("2021-03-09")
    assert cov.loc["NEWCO", "last_news"] == pd.Timestamp("2021-03-10")
    assert cov.loc["NEWCO", "frac_days_with_news_all_external"] == pytest.approx(0.2)
    assert cov.loc["NEWCO", "frac_days_with_news_nasdaq"] == pytest.approx(0.2)
    assert cov.loc["AAPL", "days_member"] == 10
    assert cov.loc["AAPL", "days_with_news"] == 1


def test_coverage_excludes_holdout_sessions(tmp_path, tmap):
    cons = _constituents(tmp_path, '2021-12-01,"AAPL"\n')
    sessions = _sessions("2021-12-27", "2022-01-07")  # 5 dev + 5 holdout sessions
    nd = _nd([("2021-12-28", "AAPL", 1, 0)] + [(d, "AAPL", 0, 3) for d in sessions[5:]])
    cov = coverage_table(nd, cons, sessions, date(2022, 1, 1), ticker_map=tmap)
    row = cov.set_index("ticker").loc["AAPL"]
    assert row["days_member"] == 5  # 2021-12-27..31 only
    assert row["days_with_news"] == 1
    assert row["last_news"] < pd.Timestamp("2022-01-01")


def test_coverage_one_window_per_canonical_id(tmp_path, tmap):
    # FB is swapped for META mid-window; KORS and CPRI are a source duplicate pair.
    cons = _constituents(tmp_path, '2022-06-01,"FB,KORS,CPRI"\n2022-06-09,"META,KORS,CPRI"\n')
    sessions = _sessions("2022-06-01", "2022-06-14")  # 10 sessions
    nd = _nd([("2022-06-02", "META", 1, 0), ("2022-06-13", "META", 0, 1)])
    cov = coverage_table(nd, cons, sessions, date(2023, 1, 1), ticker_map=tmap)
    assert sorted(cov["ticker"]) == ["CPRI", "META"]
    meta = cov.set_index("ticker").loc["META"]
    assert meta["days_member"] == 10
    assert meta["days_with_news"] == 2
    assert cov.set_index("ticker").loc["CPRI", "days_member"] == 10


# --------------------------------------------------------------------------- holdout_coverage


def test_holdout_coverage_never_reads_prices(tmp_path, tmap):
    params = inspect.signature(holdout_coverage).parameters
    assert not [p for p in params if "price" in p.lower() or "ret" in p.lower()]

    cons = _constituents(tmp_path, '2021-12-01,"AAPL,MSFT"\n')
    sessions = _sessions("2021-12-01", "2022-03-31")
    nd = _nd(
        [
            ("2021-12-15", "AAPL", 9, 9),  # dev period: excluded
            ("2022-01-05", "AAPL", 0, 2),
            ("2022-01-06", "AAPL", 0, 1),
            ("2022-01-06", "MSFT", 1, 1),
            ("2022-03-01", "XYZ", 0, 4),  # not a member: excluded
        ]
    )
    hold = holdout_coverage(nd, cons, sessions, date(2022, 1, 1), ticker_map=tmap)
    assert list(hold["month"]) == ["2022-01", "2022-02", "2022-03"]  # empty months kept
    jan = hold.iloc[0]
    assert jan["n_headlines"] == 5
    assert jan["n_tickers_with_news"] == 2
    assert jan["n_headlines_nasdaq"] == 4
    assert jan["n_headlines_all_external"] == 1
    assert jan["n_tickers_with_news_nasdaq"] == 2
    assert jan["n_tickers_with_news_all_external"] == 1
    assert hold.iloc[1]["n_tickers_with_news"] == 0
    assert hold.iloc[2]["n_headlines"] == 0
    assert not [c for c in hold.columns if "ret" in c or "price" in c]


# --------------------------------------------------------------------------- gate


def _cov(n_eligible: int, n_other: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": [f"T{i}" for i in range(n_eligible + n_other)],
            "frac_days_with_news": [0.30] * n_eligible + [0.29] * n_other,
        }
    )


def _hold(n_covered: int, n_other: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": [f"m{i}" for i in range(n_covered + n_other)],
            "n_tickers_with_news": [50] * n_covered + [49] * n_other,
        }
    )


@pytest.mark.parametrize(
    "names, months, passed, n_reasons",
    [(100, 18, True, 0), (99, 18, False, 1), (100, 17, False, 1), (99, 17, False, 2)],
)
def test_gate_passes_and_fails_with_reasons(names, months, passed, n_reasons):
    res = evaluate_gate(_cov(names), _hold(months))
    assert isinstance(res, GateResult)
    assert res.passed is passed
    assert res.n_eligible == names
    assert res.holdout_months_covered == months
    assert len(res.reasons) == n_reasons
    if names < 100:
        assert any("99" in r and "100" in r for r in res.reasons)
    if months < 18:
        assert any("17" in r and "18" in r for r in res.reasons)


def test_gate_custom_thresholds():
    res = evaluate_gate(_cov(3), _hold(2), min_names=3, min_frac=0.3, min_holdout_months=2)
    assert res.passed


# --------------------------------------------------------------------------- by year


def test_coverage_by_year(tmp_path, tmap):
    cons = _constituents(tmp_path, '2021-12-01,"AAPL,MSFT"\n')
    sessions = _sessions("2021-12-27", "2022-01-07")  # 5 sessions per year
    nd = _nd(
        [("2021-12-28", "AAPL", 1, 0), ("2022-01-04", "AAPL", 0, 1), ("2022-01-04", "MSFT", 0, 1)]
    )
    by = coverage_by_year(nd, cons, sessions, ticker_map=tmap).set_index("year")
    assert by.loc[2021, "member_days"] == 10
    assert by.loc[2021, "frac_member_days_with_news"] == pytest.approx(0.1)
    assert by.loc[2021, "frac_member_days_with_news_all_external"] == pytest.approx(0.1)
    assert by.loc[2021, "frac_member_days_with_news_nasdaq"] == 0
    assert by.loc[2022, "frac_member_days_with_news"] == pytest.approx(0.2)
    assert by.loc[2022, "median_names_with_news_per_session"] == 0


# --------------------------------------------------------------------------- CLI


def test_build_panel_cli_writes_outputs(tmp_path, monkeypatch):
    root = tmp_path
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    cfg = (Path(__file__).resolve().parents[2] / "configs" / "default.yaml").read_text()
    cfg = cfg.replace("dev_start: 2010-01-01", "dev_start: 2021-11-01").replace(
        "data_end: 2023-12-31", "data_end: 2022-02-28"
    )
    (root / "configs").mkdir()
    (root / "configs" / "default.yaml").write_text(cfg)
    (root / "configs" / "ticker_map.yaml").write_text("renames: []\n")
    sp = root / "data" / "raw" / "sp500"
    sp.mkdir(parents=True)
    (sp / "S&P 500 Historical Components & Changes (Updated).csv").write_text(
        'date,tickers\n2021-01-04,"AAPL"\n'
    )
    news = _news(
        [("1969-12-31", "AAPL", "x", "p", ALL_EXT), ("2021-11-10", "AAPL", "a", "p", ALL_EXT)]
        + [(f"2022-0{m}-10", "AAPL", f"h{m}", "p", NASDAQ) for m in (1, 2)]
    )
    news["title"] = "t"
    part = root / "data" / "processed" / "news" / "year=2021"
    part.mkdir(parents=True)
    news.to_parquet(part / "p.parquet")

    import nsa.config

    real = nsa.config.load_settings
    monkeypatch.setattr(
        nsa.config, "load_settings", lambda: real(root / "configs" / "default.yaml")
    )
    result = CliRunner().invoke(app, ["data", "build-panel"])
    assert result.exit_code == 0, result.output
    res = root / "results"
    gate = json.loads((res / "gate.json").read_text())
    assert gate["passed"] is False and gate["reasons"]
    assert gate["n_eligible"] == 0  # 1 of ~42 dev member days has news
    report = json.loads((res / "build_panel_report.json").read_text())
    assert report["rows_in"] == 4 and "rows_dropped_pre2009" not in report
    assert (res / "coverage.parquet").is_file()
    assert list(pd.read_csv(res / "holdout_coverage.csv")["month"]) == ["2022-01", "2022-02"]
    assert (root / "data" / "processed" / "news_daily.parquet").is_file()
    assert "GATE: FAIL" in result.output
    # Every results/ artifact carries provenance (write_artifact).
    assert {"commit", "config_hash", "written_at"} <= set(gate["_meta"])
    assert "_meta" in report
    for name in ("coverage.parquet", "holdout_coverage.csv", "coverage_by_year.csv"):
        assert (res / f"{name}.meta.json").is_file(), name
