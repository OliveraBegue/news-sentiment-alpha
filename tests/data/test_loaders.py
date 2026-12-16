"""Guarded loaders: the single gate through which code reads data/processed."""

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from nsa.cli import app
from nsa.config import Settings, config_hash, load_settings
from nsa.data import loaders
from nsa.data.download import SP500_FILENAME
from nsa.data.loaders import (
    load_factors,
    load_news,
    load_news_daily,
    load_prices,
    load_returns,
    news_query,
)
from nsa.validation.holdout import HoldoutGuard, HoldoutLockedError, guard_from_settings

HOLDOUT = date(2022, 1, 1)
SRC = Path(__file__).resolve().parents[2] / "src" / "nsa"


def _settings(root: Path) -> Settings:
    s = load_settings()
    paths = s.paths.model_copy(
        update={
            "root": root,
            "raw": root / "data" / "raw",
            "interim": root / "data" / "interim",
            "processed": root / "data" / "processed",
            "results": root / "results",
            "reports": root / "reports",
        }
    )
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "ticker_map.yaml").write_text(
        "renames:\n  - {from: FB, to: META, since: 2022-06-09}\n", encoding="utf-8"
    )
    s = s.model_copy(update={"paths": paths})
    # load_returns excludes foreign listing segments and Yahoo jump flags by default: give it a
    # constituents file (no member among the test tickers) and an empty jump-flag artifact.
    _write_constituents(s, [("2000-01-03", "ZZZZ")])
    _write_jump_flags(s, [])
    return s


def _write_constituents(s: Settings, snapshots: list[tuple[str, str]]) -> None:
    path = s.paths.raw / "sp500" / SP500_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["date,tickers", *(f'{d},"{tickers}"' for d, tickers in snapshots)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_jump_flags(s: Settings, rows: list[tuple[str, str]]) -> None:
    s.paths.results.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["ticker", "date"])
    df.to_csv(s.paths.results / "jump_flags.csv", index=False)


def _price_frame(stem: str, dates: list[str], base: float = 10.0) -> pd.DataFrame:
    n = len(dates)
    px = base + np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates).astype("datetime64[ns]"),
            "ticker_raw": stem,
            "open": px,
            "high": px + 1,
            "low": px - 0.5,
            "close": px + 0.5,
            "adj_close": px + 0.5,
            "volume": np.full(n, 100.0),
        }
    )


def _write_prices(s: Settings, frames: dict[str, list[str]]) -> None:
    d = s.paths.processed / "prices"
    d.mkdir(parents=True, exist_ok=True)
    for stem, dates in frames.items():
        _price_frame(stem, dates).to_parquet(d / f"{stem}.parquet", index=False)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return _settings(tmp_path)


@pytest.fixture
def guard(settings) -> HoldoutGuard:
    return guard_from_settings(settings)


# --------------------------------------------------------------------------- prices


def test_load_prices_raises_on_holdout_rows(settings, guard):
    _write_prices(settings, {"AAA": ["2021-12-30", "2021-12-31", "2022-01-03"]})
    with pytest.raises(HoldoutLockedError):
        load_prices(None, settings, guard)


def test_load_prices_truncate(settings, guard):
    _write_prices(
        settings,
        {"AAA": ["2021-12-30", "2021-12-31", "2022-01-03"], "BBB": ["2021-12-31"]},
    )
    out = load_prices(None, settings, guard, truncate=True)
    assert out["date"].max() < pd.Timestamp(HOLDOUT)
    assert len(out) == 3
    assert list(out.columns) == ["ticker", "date", "ticker_raw", "open", "high", "low", "close",
                                 "adj_close", "volume", "source"]  # fmt: skip


def test_load_prices_unlocked_guard_returns_holdout(settings, guard):
    _write_prices(settings, {"AAA": ["2021-12-31", "2022-01-03"]})
    guard.unlock("test", "h")
    assert len(load_prices(None, settings, guard)) == 2


def test_load_prices_canonical_and_case(settings, guard):
    _write_prices(settings, {"fb": ["2021-01-04", "2021-01-05"], "aapl": ["2021-01-04"]})
    out = load_prices(["META"], settings, guard)
    assert set(out["ticker"]) == {"META"}
    assert set(out["ticker_raw"]) == {"fb"}  # file stem kept as stored
    allp = load_prices(None, settings, guard)
    assert sorted(allp["ticker"].unique()) == ["AAPL", "META"]
    assert load_prices(["aapl"], settings, guard)["ticker"].unique().tolist() == ["AAPL"]


def test_load_prices_unknown_ticker_raises(settings, guard):
    _write_prices(settings, {"AAA": ["2021-01-04"]})
    with pytest.raises(ValueError, match="ZZZ"):
        load_prices(["AAA", "ZZZ"], settings, guard)


def test_load_prices_canonical_collision_raises(settings, guard):
    _write_prices(settings, {"FB": ["2021-01-04"], "META": ["2021-01-04"]})
    with pytest.raises(ValueError, match="META"):
        load_prices(None, settings, guard)


def test_load_prices_validates_schema(settings, guard):
    d = settings.paths.processed / "prices"
    d.mkdir(parents=True)
    bad = _price_frame("AAA", ["2021-01-04"])
    bad.loc[0, "close"] = -1.0
    bad.to_parquet(d / "AAA.parquet", index=False)
    with pytest.raises(Exception, match="close"):
        load_prices(None, settings, guard)


def test_load_returns_uses_guarded_prices(settings, guard):
    _write_prices(settings, {"fb": ["2021-12-30", "2021-12-31", "2022-01-03"]})
    with pytest.raises(HoldoutLockedError):
        load_returns(None, settings, guard)
    r = load_returns(None, settings, guard, truncate=True)
    assert list(r["ticker"].unique()) == ["META"]
    assert len(r) == 2 and np.isnan(r["ret_cc"].iloc[0])
    assert r["ret_cc"].iloc[1] == pytest.approx(np.log(11.5 / 10.5))


# --------------------------------------------------------------------------- news


def _write_news(s: Settings) -> None:
    for year, stamps in {2021: ["2021-12-31 10:00:00"], 2022: ["2022-01-01 00:00:00"]}.items():
        part = s.paths.processed / "news" / f"year={year}"
        part.mkdir(parents=True)
        pd.DataFrame(
            {
                "ts_source": pd.to_datetime(stamps).astype("datetime64[ns]"),
                "ticker_raw": ["AAA"],
                "title": [f"title {year}"],
                "headline_hash": [f"h{year}"],
                "source_file": ["All_external.csv"],
            }
        ).to_parquet(part / "p.parquet", index=False)


def test_load_news_projects_columns_and_until(settings):
    _write_news(settings)
    out = load_news(["ts_source", "headline_hash"], settings)
    assert list(out.columns) == ["ts_source", "headline_hash"]
    assert len(out) == 2
    early = load_news(["headline_hash"], settings, until=HOLDOUT)
    assert early["headline_hash"].tolist() == ["h2021"]  # until is exclusive


def test_load_news_rejects_unknown_or_empty_columns(settings):
    _write_news(settings)
    with pytest.raises(ValueError):
        load_news([], settings)
    with pytest.raises(ValueError, match="bogus"):
        load_news(["bogus"], settings)


def test_news_query_never_selects_titles_unless_asked():
    q = news_query(["ts_source", "ticker_raw"], "x/**/*.parquet")
    assert "title" not in q and "*" not in q.split("FROM")[0]


# --------------------------------------------------------------------------- news_daily, factors


def test_load_news_daily_guards_on_session(settings, guard):
    p = settings.paths.processed
    p.mkdir(parents=True)
    pd.DataFrame(
        {
            "session": pd.to_datetime(["2021-12-31", "2022-01-03"]).astype("datetime64[ns]"),
            "ticker": ["AAA", "AAA"],
            "n_headlines": [1, 2],
        }
    ).to_parquet(p / "news_daily.parquet", index=False)
    with pytest.raises(HoldoutLockedError):
        load_news_daily(settings, guard)
    assert len(load_news_daily(settings, guard, truncate=True)) == 1


def test_load_factors_guards_on_date_index(settings, guard):
    p = settings.paths.processed
    p.mkdir(parents=True)
    idx = pd.DatetimeIndex(["2021-12-31", "2022-01-03"], name="date")
    pd.DataFrame({"mkt_rf": [0.01, 0.02]}, index=idx).to_parquet(p / "factors_daily.parquet")
    with pytest.raises(HoldoutLockedError):
        load_factors(settings, guard)
    out = load_factors(settings, guard, truncate=True)
    assert out.index.name == "date" and list(out.index) == [pd.Timestamp("2021-12-31")]
    assert list(out.columns) == ["mkt_rf"]


def test_factor_calendar_reads_dates_and_names_only(settings):
    p = settings.paths.processed
    p.mkdir(parents=True)
    idx = pd.DatetimeIndex(["2021-12-31", "2026-09-30"], name="date")
    path = p / "factors_daily.parquet"
    pd.DataFrame({"mkt_rf": [0.01, 0.02], "mom": [0.0, 0.1]}, index=idx).to_parquet(path)
    dates, cols = loaders.factor_calendar(path)
    assert list(dates) == list(idx) and cols == ["mkt_rf", "mom"]


# --------------------------------------------------------------------------- CLI unlock flag


def _cli_repo(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    (root / "configs").mkdir()
    cfg = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    (root / "configs" / "default.yaml").write_text(cfg.read_text(encoding="utf-8"))
    (root / "configs" / "ticker_map.yaml").write_text("renames: []\n")
    prices = root / "data" / "processed" / "prices"
    prices.mkdir(parents=True)
    dates = ["2021-12-28", "2021-12-29", "2021-12-30", "2021-12-31", "2022-01-03"]
    for stem in ["AAA", "BBB"]:
        _price_frame(stem, dates).to_parquet(prices / f"{stem}.parquet", index=False)

    import nsa.config
    import nsa.data.prices

    real = nsa.config.load_settings
    monkeypatch.setattr(
        nsa.config, "load_settings", lambda: real(root / "configs" / "default.yaml")
    )

    def fake_yf(tickers, start, end):
        frames = [_price_frame(t, dates[:-1]) for t in tickers]
        return pd.concat(frames, ignore_index=True)

    monkeypatch.setattr(nsa.data.prices, "fetch_yfinance", fake_yf)
    return root


@pytest.mark.parametrize(
    "command",
    [
        ["data", "crosscheck-prices"],
        ["data", "crosscheck-members"],
        ["data", "tz-audit"],
        ["data", "price-gaps"],
        ["data", "listing-segments"],
        ["data", "jump-check"],
        ["data", "vendor-splices"],
        ["data", "extend-prices"],
        ["data", "price-rejects"],
        ["data", "ingest-prices"],
        ["report", "data-audit"],
        ["version"],
    ],
)
def test_unlock_flag_errors_on_commands_that_read_no_holdout_data(tmp_path, monkeypatch, command):
    root = _cli_repo(tmp_path, monkeypatch)
    result = CliRunner().invoke(app, ["--unlock-holdout", "final evaluation run", *command])
    assert result.exit_code == 2, result.output
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)  # CI renders ANSI colours
    flat = re.sub(r"[─-╿\s]+", " ", plain)  # strip rich's box and wrapping
    assert "does not read holdout data; --unlock-holdout has no effect" in flat
    assert not (root / "results" / "holdout_log.json").exists()  # nothing logged, nothing ran


def _ctx_with_flag(reason):
    import typer

    ctx = typer.Context(typer.main.get_command(app))
    ctx.obj = {"unlock_holdout": reason}
    return ctx


def test_guard_logs_only_for_untruncated_load(tmp_path, monkeypatch):
    from nsa import cli

    root = _cli_repo(tmp_path, monkeypatch)
    s = load_settings(root / "configs" / "default.yaml")
    guard = cli._holdout_guard(_ctx_with_flag("final run"), s, truncate=False)
    assert guard.n_unlocks() == 1
    log = json.loads((root / "results" / "holdout_log.json").read_text(encoding="utf-8"))
    assert [e["reason"] for e in log] == ["final run"]
    assert log[0]["config_hash"] == config_hash(s)


def test_guard_without_flag_never_logs(tmp_path, monkeypatch):
    from nsa import cli

    root = _cli_repo(tmp_path, monkeypatch)
    s = load_settings(root / "configs" / "default.yaml")
    for truncate in (True, False):
        cli._holdout_guard(_ctx_with_flag(None), s, truncate=truncate)
    assert not (root / "results" / "holdout_log.json").exists()


def test_guard_with_flag_and_truncation_errors_without_logging(tmp_path, monkeypatch):
    import typer

    from nsa import cli

    root = _cli_repo(tmp_path, monkeypatch)
    s = load_settings(root / "configs" / "default.yaml")
    with pytest.raises(typer.BadParameter, match="has no effect"):
        cli._holdout_guard(_ctx_with_flag("x"), s, truncate=True)
    assert not (root / "results" / "holdout_log.json").exists()


def test_no_unlock_flag_writes_no_log(tmp_path, monkeypatch):
    root = _cli_repo(tmp_path, monkeypatch)
    result = CliRunner().invoke(app, ["data", "crosscheck-prices", "--n-tickers", "2"])
    assert result.exit_code == 0, result.output
    assert not (root / "results" / "holdout_log.json").exists()


def test_unlock_flag_rejects_blank_reason(tmp_path, monkeypatch):
    _cli_repo(tmp_path, monkeypatch)
    args = ["--unlock-holdout", "  ", "data", "crosscheck-prices"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0


# --------------------------------------------------------------------------- static gate

# Modules allowed to read processed Parquet directly: the loaders and the writers of processed
# data (progress.md ruling). Paths are relative to src/nsa.
ALLOWLIST = {
    "data/loaders.py",
    "data/news.py",
    "data/prices.py",
    "data/coverage.py",
    "data/factors.py",
    "data/download.py",
    "text/scoring.py",
    "features/sentiment.py",
}
# Lines reading results/ artifacts (not data/processed) carry this marker.
EXEMPT_MARKER = "# loader-exempt: results/"
_READ = re.compile(
    r"read_parquet\s*\(|parquet_scan\s*\(|read_table\s*\(|ParquetFile\s*\(|ParquetDataset\s*\("
)


def parquet_read_violations(src_root: Path, allowlist: set[str]) -> list[str]:
    """``file:line`` for every Parquet read outside ``allowlist`` without the exempt marker."""
    found = []
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root).as_posix()
        if rel in allowlist:
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if _READ.search(code) and EXEMPT_MARKER not in line:
                found.append(f"{rel}:{i}: {line.strip()}")
    return found


def test_no_raw_read_parquet_outside_loaders():
    assert parquet_read_violations(SRC, ALLOWLIST) == []


def test_scan_flags_reads_but_not_writes(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "data").mkdir(parents=True)
    (pkg / "data" / "loaders.py").write_text("pd.read_parquet(p)\n")
    (pkg / "w.py").write_text("df.to_parquet(p)\ncon.sql('COPY x TO y (FORMAT PARQUET)')\n")
    (pkg / "r1.py").write_text("x = pd.read_parquet(p)\n")
    (pkg / "r2.py").write_text("con.sql(f\"SELECT * FROM read_parquet('{g}')\")\n")
    (pkg / "r3.py").write_text("t = pq.read_table(p)\n")
    (pkg / "ok.py").write_text(f"c = pd.read_parquet(res / 'c.parquet')  {EXEMPT_MARKER}\n")
    (pkg / "doc.py").write_text("# mentions read_parquet( in a comment only\n")
    hits = parquet_read_violations(pkg, {"data/loaders.py"})
    assert [h.split(":")[0] for h in hits] == ["r1.py", "r2.py", "r3.py"]


def test_data_audit_footer_uses_artifact_commit_with_dirty_marker(tmp_path, monkeypatch):
    import nsa.artifacts
    import nsa.reporting.data_audit as audit

    _cli_repo(tmp_path, monkeypatch)
    seen = {}
    monkeypatch.setattr(nsa.artifacts, "_git_commit", lambda cwd=None: "abc1234+dirty")
    monkeypatch.setattr(audit, "render_data_audit", lambda *a, **kw: seen.update(kw))
    result = CliRunner().invoke(app, ["report", "data-audit", "--skip-collect"])
    assert result.exit_code == 0, result.output
    assert seen["git_commit"] == "abc1234+dirty"


# --------------------------------------------------------------------------- price gaps


def test_load_returns_flags_gaps(settings, guard):
    # 2021-12-29 (a session) is missing for "aaa".
    _write_prices(settings, {"aaa": ["2021-12-27", "2021-12-28", "2021-12-30", "2021-12-31"]})
    out = load_returns(None, settings, guard, truncate=True)
    assert out["gap_sessions"].tolist() == [0, 0, 1, 0]
    assert out["ret_cc_valid"].tolist() == [False, True, False, True]
    assert out["on_session"].all()


def _coverage_frame(tickers: list[str]) -> pd.DataFrame:
    """A results/coverage.parquet with the real file's columns (CCC-style members may lack a
    price file: coverage has no price column, membership comes from constituents)."""
    n = len(tickers)
    ts = pd.Timestamp("2020-01-02")
    return pd.DataFrame(
        {
            "ticker": tickers,
            "days_member": np.full(n, 100, dtype="int64"),
            "days_with_news": np.full(n, 50, dtype="int64"),
            "frac_days_with_news": np.full(n, 0.5),
            "first_news": pd.Series([ts] * n, dtype="datetime64[ns]"),
            "last_news": pd.Series([ts] * n, dtype="datetime64[ns]"),
            "frac_days_with_news_all_external": np.full(n, 0.4),
            "frac_days_with_news_nasdaq": np.full(n, 0.1),
        }
    )


def test_price_gaps_command_writes_artifact(tmp_path, monkeypatch):
    root = _cli_repo(tmp_path, monkeypatch)
    (root / "results").mkdir()
    _coverage_frame(["AAA", "BBB", "CCC"]).to_parquet(root / "results" / "coverage.parquet")
    p = root / "data" / "processed" / "prices" / "BBB.parquet"
    df = pd.read_parquet(p)
    df = df.drop(index=1)  # miss 2021-12-29, a session
    df.loc[0, "open"] = np.nan
    df.to_parquet(p, index=False)
    result = CliRunner().invoke(app, ["data", "price-gaps"])
    assert result.exit_code == 0, result.output
    out = pd.read_csv(root / "results" / "price_gaps_members.csv").set_index("ticker")
    assert list(out.index) == ["AAA", "BBB"]  # CCC has no price file; holdout row excluded
    assert out.loc["BBB", ["n_rows", "n_open_nan", "n_gaps", "max_gap_sessions"]].tolist() == [
        3,
        1,
        1,
        1,
    ]
    assert out.loc["AAA", ["n_rows", "n_open_nan", "n_gaps", "max_gap_sessions"]].tolist() == [
        4,
        0,
        0,
        0,
    ]
    assert (root / "results" / "price_gaps_members.csv.meta.json").is_file()


# --------------------------------------------------------------------------- sentiment panel


@pytest.mark.parametrize(
    ("variant", "name"),
    [
        ("daily", "sentiment_daily.parquet"),
        ("by_source", "sentiment_daily_by_source.parquet"),
        ("shift", "sentiment_daily_shift.parquet"),
    ],
)
def test_load_sentiment_guards_on_session(settings, guard, variant, name):
    p = settings.paths.processed
    p.mkdir(parents=True)
    pd.DataFrame(
        {
            "session": pd.to_datetime(["2021-12-31", "2022-01-03"]).astype("datetime64[ns]"),
            "ticker": ["AAA", "AAA"],
            "method": ["lm", "lm"],
            "mean_score": [0.1, 0.2],
        }
    ).to_parquet(p / name, index=False)
    assert loaders.sentiment_path(settings, variant) == p / name
    with pytest.raises(HoldoutLockedError):
        loaders.load_sentiment(settings, guard, variant=variant)
    assert len(loaders.load_sentiment(settings, guard, variant=variant, truncate=True)) == 1
    guard.unlock("test", config_hash(settings))
    assert len(loaders.load_sentiment(settings, guard, variant=variant)) == 2


def test_load_sentiment_rejects_unknown_variant(settings, guard):
    with pytest.raises(ValueError, match="variant"):
        loaders.load_sentiment(settings, guard, variant="nofilter")
