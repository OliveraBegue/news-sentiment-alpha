import json
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nsa.data.calendar import trading_sessions
from nsa.data.prices import (
    PriceIngestReport,
    compare_sources,
    daily_returns,
    fetch_yfinance,
    ingest_fnspid_prices,
)
from nsa.data.schemas import PriceSchema

FIXTURES = Path(__file__).parent.parent / "fixtures" / "prices_sample"
SESSIONS = trading_sessions(date(2019, 12, 1), date(2020, 12, 31))


@pytest.fixture
def price_zip(tmp_path: Path) -> Path:
    """Zip with the real FNSPID structure, including macOS junk and a directory entry."""
    out = tmp_path / "full_history.zip"
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("full_history/", "")
        for csv in sorted((FIXTURES / "full_history").glob("*.csv")):
            zf.write(csv, f"full_history/{csv.name}")
        zf.writestr("__MACOSX/full_history/._AAPL.csv", b"\x00\x05junk")
        zf.writestr("__MACOSX/", "")
    return out


def _frame(ticker: str, adj: list[float], opens=None, closes=None) -> pd.DataFrame:
    n = len(adj)
    closes = closes if closes is not None else adj
    opens = opens if opens is not None else adj
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-02", periods=n),
            "ticker_raw": ticker,
            "open": opens,
            "high": np.maximum(opens, closes) + 1.0,
            "low": np.minimum(opens, closes) - 1.0,
            "close": closes,
            "adj_close": adj,
            "volume": 100.0,
        }
    )


def test_ingest_validates_schema(price_zip: Path, tmp_path: Path):
    out = tmp_path / "prices"
    report = ingest_fnspid_prices(price_zip, out)
    assert isinstance(report, PriceIngestReport)
    aapl = pd.read_parquet(out / "AAPL.parquet")
    PriceSchema.validate(aapl)
    assert aapl["date"].is_monotonic_increasing
    assert aapl["ticker_raw"].eq("AAPL").all()
    assert len(aapl) == 5
    assert aapl["adj_close"].iloc[0] == pytest.approx(73.91)
    # junk entries and the directory entry are skipped, not read
    assert report.members_ignored == 3
    assert report.files_skipped == 0
    assert report.skipped_files == []
    assert report.tickers_empty == ["EMPT"]
    assert report.files_read == 6
    assert report.tickers_written == 5  # EMPT has no rows


def test_ingest_accounting(price_zip: Path, tmp_path: Path):
    out = tmp_path / "prices"
    r = ingest_fnspid_prices(price_zip, out)
    assert r.rows_read == 5 + 5 + 3 + 4 + 2
    assert r.rows_rejected_nan == 1  # NANR empty close
    assert r.rows_rejected_duplicate_date == 2  # both 2020-01-03 rows of DUPL
    assert r.rows_rejected_nonpositive == 1  # BADX close=-1 (its open=0 row is kept)
    assert r.rows_open_set_nan == 1  # BADX open=0, other prices valid
    assert r.rows_written == r.rows_read - 1 - 2 - 1
    assert r.rows_written == sum(len(pd.read_parquet(p)) for p in out.glob("*.parquet"))


def test_duplicate_dates_rejected(price_zip: Path, tmp_path: Path):
    out = tmp_path / "prices"
    ingest_fnspid_prices(price_zip, out)
    dupl = pd.read_parquet(out / "DUPL.parquet")
    assert list(dupl["date"].dt.strftime("%Y-%m-%d")) == ["2020-01-02", "2020-01-06"]


def test_ingest_does_not_extract_to_disk(price_zip: Path, tmp_path: Path):
    out = tmp_path / "prices"
    ingest_fnspid_prices(price_zip, out)
    assert not list(tmp_path.rglob("*.csv"))


def test_returns_use_only_past_prices():
    base = _frame("AAA", [100.0, 101.0, 102.0, 103.0, 104.0])
    changed = base.copy()
    changed.loc[4, ["open", "high", "low", "close", "adj_close"]] = 500.0  # change t+1
    r0 = daily_returns(base, SESSIONS)
    r1 = daily_returns(changed, SESSIONS)
    cols = ["ret_cc", "ret_oc", "ret_co"]
    pd.testing.assert_frame_equal(r0[cols].iloc[:4], r1[cols].iloc[:4])
    assert r0["ret_cc"].iloc[3] == pytest.approx(np.log(103.0 / 102.0))


def test_returns_first_row_nan_and_per_ticker():
    a = _frame("AAA", [100.0, 110.0])
    b = _frame("BBB", [10.0, 11.0])
    out = daily_returns(pd.concat([b, a], ignore_index=True), SESSIONS)
    firsts = out.groupby("ticker_raw").head(1)
    assert firsts[["ret_cc", "ret_co"]].isna().all().all()
    assert len(out) == 4
    assert out.loc[out.ticker_raw == "AAA", "ret_cc"].iloc[1] == pytest.approx(np.log(1.1))


def test_returns_definitions():
    df = _frame("AAA", [100.0, 104.0], opens=[100.0, 102.0], closes=[100.0, 104.0])
    r = daily_returns(df, SESSIONS)
    assert r["ret_oc"].iloc[1] == pytest.approx(np.log(104.0 / 102.0))
    assert r["ret_co"].iloc[1] == pytest.approx(np.log(102.0 / 100.0))


def test_returns_split_adjusted_overnight():
    # 2:1 split on day 3: raw close 100 -> raw open 50; adj factors halve earlier prices.
    df = _frame(
        "AAA",
        adj=[50.0, 50.0, 51.0],
        opens=[100.0, 100.0, 50.0],
        closes=[100.0, 100.0, 51.0],
    )
    r = daily_returns(df, SESSIONS)
    assert r["ret_co"].iloc[2] == pytest.approx(0.0)  # not log(50/100)
    assert r["ret_oc"].iloc[2] == pytest.approx(np.log(51.0 / 50.0))
    assert r["ret_cc"].iloc[2] == pytest.approx(np.log(51.0 / 50.0))


def test_compare_sources_detects_split_mismatch():
    smooth = [100.0, 101.0, 100.5, 102.0, 101.0, 103.0]
    a = _frame("AAA", smooth)
    unadj = [x * 2 for x in smooth[:3]] + smooth[3:]  # split not back-adjusted in b
    b = _frame("AAA", unadj)
    out = compare_sources(a, b)
    row = out.set_index("ticker_raw").loc["AAA"]
    assert row["n_overlap"] == 6
    assert row["n_days_abs_diff_gt_1pct"] == 1
    assert row["max_abs_ret_diff"] == pytest.approx(np.log(2), rel=1e-6)


def test_compare_sources_identical():
    a = _frame("AAA", [100.0, 101.0, 100.5, 102.0])
    out = compare_sources(a, a.copy()).iloc[0]
    assert out["n_days_abs_diff_gt_1pct"] == 0
    assert out["return_corr"] == pytest.approx(1.0)


@pytest.mark.slow
def test_fetch_yfinance_one_ticker():
    df = fetch_yfinance(["AAPL"], date(2023, 1, 3), date(2023, 1, 20))
    PriceSchema.validate(df)
    assert set(df["ticker_raw"]) == {"AAPL"}
    assert len(df) > 5


def _real_settings(tmp_path: Path, raw: Path | None = None):
    """Default settings with paths under ``tmp_path`` (proc/, res/; raw/ unless given)."""
    from nsa.config import load_settings

    s = load_settings()
    paths = s.paths.model_copy(
        update={
            "root": tmp_path,
            "raw": raw or tmp_path / "raw",
            "processed": tmp_path / "proc",
            "results": tmp_path / "res",
        }
    )
    return s.model_copy(update={"paths": paths})


def test_cli_ingest_prices(price_zip: Path, tmp_path: Path, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    raw = tmp_path / "raw"
    (raw / "fnspid" / "Stock_price").mkdir(parents=True)
    (raw / "fnspid" / "Stock_price" / "full_history.zip").write_bytes(price_zip.read_bytes())
    settings = _real_settings(tmp_path, raw=raw)
    monkeypatch.setattr("nsa.config.load_settings", lambda: settings)
    result = CliRunner().invoke(app, ["data", "ingest-prices"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "proc" / "prices" / "AAPL.parquet").is_file()
    report = json.loads((tmp_path / "res" / "ingest_prices_report.json").read_text())
    assert report["tickers_written"] >= 1 and "_meta" in report


def _zip_with(tmp_path: Path, members: dict[str, str]) -> Path:
    out = tmp_path / "custom.zip"
    with zipfile.ZipFile(out, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
    return out


_H = "date,open,high,low,close,adj close,volume\n"


def test_skipped_files_and_empty_tickers_listed(tmp_path: Path):
    z = _zip_with(
        tmp_path,
        {
            "full_history/WRNG.csv": "date,px\n2020-01-02,1\n",
            "full_history/ALLB.csv": _H + "2020-01-02,1,1,1,1,0,1\n",
            "full_history/GOOD.csv": _H + "2020-01-02,1,2,1,1.5,1.5,10\n",
        },
    )
    r = ingest_fnspid_prices(z, tmp_path / "out")
    assert r.files_skipped == 1
    assert len(r.skipped_files) == 1
    assert r.skipped_files[0].startswith("full_history/WRNG.csv: missing columns")
    assert r.tickers_empty == ["ALLB"]
    assert r.files_read == 2
    assert r.tickers_written == 1


def test_duplicate_date_with_nan_row_drops_both(tmp_path: Path):
    rows = "2020-01-03,5,6,4,5,5,10\n2020-01-03,5,6,4,,5,10\n2020-01-02,5,6,4,5,5,10\n"
    z = _zip_with(tmp_path, {"full_history/DNAN.csv": _H + rows})
    r = ingest_fnspid_prices(z, tmp_path / "out")
    assert r.rows_rejected_duplicate_date == 2
    assert r.rows_rejected_nan == 0
    df = pd.read_parquet(tmp_path / "out" / "DNAN.parquet")
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2020-01-02"]


def _crosscheck_env(tmp_path: Path, monkeypatch, fetch, compare):
    proc = tmp_path / "proc" / "prices"
    proc.mkdir(parents=True)
    f = _frame("AAA", [100.0, 101.0, 102.0, 103.0])
    f["date"] = pd.to_datetime(["2021-12-29", "2021-12-30", "2022-01-03", "2022-01-04"])
    f.to_parquet(proc / "AAA.parquet", index=False)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "ticker_map.yaml").write_text("renames: []\n")
    settings = _real_settings(tmp_path)
    monkeypatch.setattr("nsa.config.load_settings", lambda: settings)
    monkeypatch.setattr("nsa.data.prices.fetch_yfinance", fetch)
    monkeypatch.setattr("nsa.data.prices.compare_sources", compare)


def test_crosscheck_guard_raises_on_holdout_rows_from_yfinance(tmp_path: Path, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    seen = {}

    def fetch(tickers, start, end):
        df = _frame("AAA", [100.0, 101.0, 102.0, 103.0])
        df["date"] = pd.to_datetime(["2021-12-29", "2021-12-30", "2022-01-03", "2022-01-04"])
        return df

    def compare(a, b):
        seen["called"] = True
        return pd.DataFrame()

    _crosscheck_env(tmp_path, monkeypatch, fetch, compare)
    result = CliRunner().invoke(app, ["data", "crosscheck-prices"])
    assert result.exit_code != 0
    assert "holdout" in str(result.exception).lower()
    assert "called" not in seen


def test_crosscheck_truncates_fnspid_and_fails_on_no_comparison(tmp_path: Path, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    captured = {}

    def fetch(tickers, start, end):
        df = _frame("AAA", [100.0, 101.0])
        df["date"] = pd.to_datetime(["2021-12-29", "2021-12-30"])
        return df

    def compare(a, b):
        captured["max_a"] = a["date"].max()
        cols = ["ticker_raw", "n_overlap", "return_corr", "max_abs_ret_diff"]
        return pd.DataFrame({c: [] for c in [*cols, "n_days_abs_diff_gt_1pct"]})

    _crosscheck_env(tmp_path, monkeypatch, fetch, compare)
    result = CliRunner().invoke(app, ["data", "crosscheck-prices"])
    assert captured["max_a"] < pd.Timestamp("2022-01-01")
    assert result.exit_code == 1
    assert "no ticker could be compared" in result.output


def test_price_rejects_match_ingest_report(price_zip: Path, tmp_path: Path):
    from nsa.data.prices import price_rejects

    report = ingest_fnspid_prices(price_zip, tmp_path / "prices")
    rej = price_rejects(price_zip)
    totals = rej.groupby("reason")["n_rows"].sum().to_dict()
    assert totals == {
        "duplicate_date": report.rows_rejected_duplicate_date,
        "nan": report.rows_rejected_nan,
        "nonpositive": report.rows_rejected_nonpositive,
        "open_set_nan": report.rows_open_set_nan,
    }
    badx = rej[rej["ticker_raw"] == "BADX"].set_index("reason")
    assert badx.loc["open_set_nan", "n_open_le0"] == 1  # kept row: open=0
    assert badx.loc["nonpositive", "n_open_le0"] == 0  # the close=-1 row has a positive open
    assert list(rej.columns) == ["ticker_raw", "year", "reason", "n_rows", "n_open_le0"]


# --------------------------------------------------------------------------- price policy


def _one_csv_zip(tmp_path: Path, name: str, rows: list[str]) -> Path:
    out = tmp_path / "p.zip"
    header = "date,open,high,low,close,adj close,volume" + chr(10)
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr(f"full_history/{name}.csv", header + chr(10).join(rows) + chr(10))
    return out


def test_open_zero_kept_as_nan(price_zip: Path, tmp_path: Path):
    out = tmp_path / "prices"
    ingest_fnspid_prices(price_zip, out)
    badx = pd.read_parquet(out / "BADX.parquet")
    assert list(badx["date"].dt.strftime("%Y-%m-%d")) == ["2020-01-03", "2020-01-06"]
    assert np.isnan(badx["open"].iloc[0]) and badx["close"].iloc[0] == 10.5
    PriceSchema.validate(badx)


def test_adj_close_zero_dropped_and_counted(tmp_path: Path):
    z = _one_csv_zip(
        tmp_path,
        "ZZZ",
        [
            "2020-01-02,10,11,9,10,10,100",
            "2020-01-03,10,11,9,10,0,100",  # adj close 0 -> dropped
            "2020-01-06,10,11,0,10,10,100",  # low 0 -> dropped
            "2020-01-07,0,11,9,10,10,100",  # open 0 -> kept, open NaN
        ],
    )
    r = ingest_fnspid_prices(z, tmp_path / "prices")
    assert (r.rows_rejected_nonpositive, r.rows_open_set_nan, r.rows_written) == (2, 1, 2)
    kept = pd.read_parquet(tmp_path / "prices" / "ZZZ.parquet")
    assert kept["open"].isna().tolist() == [False, True]


def test_missing_open_is_not_a_nan_reject(tmp_path: Path):
    z = _one_csv_zip(
        tmp_path,
        "ZZZ",
        ["2020-01-02,,11,9,10,10,100", "2020-01-03,10,11,9,,10,100"],  # open empty / close empty
    )
    r = ingest_fnspid_prices(z, tmp_path / "prices")
    assert r.rows_rejected_nan == 1  # only the empty close
    assert r.rows_open_set_nan == 0  # an already-missing open is not a policy action
    assert r.rows_written == 1
    from nsa.data.prices import price_rejects

    assert price_rejects(z).groupby("reason")["n_rows"].sum().to_dict() == {"nan": 1}


def test_duplicate_date_precedes_open_policy(tmp_path: Path):
    z = _one_csv_zip(
        tmp_path, "ZZZ", ["2020-01-02,0,11,9,10,10,100", "2020-01-02,10,11,9,10,10,100"]
    )
    r = ingest_fnspid_prices(z, tmp_path / "prices")
    assert (r.rows_rejected_duplicate_date, r.rows_open_set_nan, r.rows_written) == (2, 0, 0)


def test_gap_flagged():
    # 2020-01-02 Thu, 01-03 Fri, 01-07 Tue: Monday 01-06 (a session) is missing.
    df = _frame("AAA", [100.0, 101.0, 103.0])
    df["date"] = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-07"])
    r = daily_returns(df, SESSIONS)
    assert r["gap_sessions"].tolist() == [0, 0, 1]
    assert r["ret_cc_valid"].tolist() == [False, True, False]
    assert r["ret_cc"].iloc[2] == pytest.approx(np.log(103.0 / 101.0))  # still computed


def test_weekend_and_holiday_are_not_gaps():
    # 2020-01-17 Fri -> 2020-01-21 Tue spans a weekend and MLK day (01-20): no missed session.
    df = _frame("AAA", [100.0, 101.0])
    df["date"] = pd.to_datetime(["2020-01-17", "2020-01-21"])
    r = daily_returns(df, SESSIONS)
    assert r["gap_sessions"].tolist() == [0, 0] and r["ret_cc_valid"].tolist() == [False, True]


def test_gap_counted_per_ticker():
    a = _frame("AAA", [100.0, 101.0, 102.0])
    b = _frame("BBB", [10.0, 11.0, 12.0])
    b["date"] = pd.to_datetime(["2020-01-02", "2020-01-06", "2020-01-07"])  # misses 01-03
    r = daily_returns(pd.concat([a, b], ignore_index=True), SESSIONS)
    assert r["gap_sessions"].tolist() == [0, 0, 0, 0, 1, 0]
    assert r["ret_cc_valid"].tolist() == [False, True, True, False, False, True]


def test_missing_open_gives_nan_intraday_returns():
    df = _frame("AAA", [100.0, 101.0, 102.0])
    df.loc[1, "open"] = np.nan
    r = daily_returns(df, SESSIONS)
    assert np.isnan(r.loc[1, "ret_oc"]) and np.isnan(r.loc[1, "ret_co"])
    assert r.loc[1, "ret_cc_valid"] and np.isfinite(r.loc[1, "ret_cc"])


def test_duplicate_rows_raise():
    df = _frame("AAA", [100.0, 101.0])
    with pytest.raises(ValueError, match="duplicate"):
        daily_returns(pd.concat([df, df.iloc[[1]]], ignore_index=True), SESSIONS)


def test_index_preserved():
    a = _frame("AAA", [100.0, 101.0, 102.0])
    b = _frame("BBB", [10.0, 11.0, 12.0])
    df = pd.concat([b, a]).iloc[[4, 1, 5, 0, 3, 2]]  # shuffled; index 0..2 repeated across tickers
    df.index = [50, 10, 60, 5, 40, 20]
    r = daily_returns(df, SESSIONS)
    assert list(r.index) == [50, 10, 60, 5, 40, 20]
    assert (r["ticker_raw"] == df["ticker_raw"]).all() and (r["date"] == df["date"]).all()
    by_date = r[r["ticker_raw"] == "AAA"].sort_values("date")
    assert by_date["ret_cc"].iloc[1] == pytest.approx(np.log(101 / 100))


def test_non_session_dates_reported():
    df = _frame("AAA", [100.0, 101.0])
    df["date"] = pd.to_datetime(["2020-01-03", "2020-01-04"])  # Saturday
    r = daily_returns(df, SESSIONS)
    assert r["on_session"].tolist() == [True, False] and len(r) == 2


def test_dates_outside_sessions_raise():
    df = _frame("AAA", [100.0, 101.0])
    with pytest.raises(ValueError, match="sessions"):
        daily_returns(df, trading_sessions(date(2020, 1, 3), date(2020, 1, 31)))


def test_ret_co_valid_flags():
    # Row 0 first; row 2 misses its open; row 3 follows a missed session (01-07 Tue after 01-03).
    df = _frame("AAA", [100.0, 101.0, 102.0, 103.0])
    df["date"] = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-08"])
    df.loc[2, "open"] = np.nan
    r = daily_returns(df, SESSIONS)
    assert r["ret_co_valid"].tolist() == [False, True, False, False]


def test_off_session_rows_are_not_valid():
    df = _frame("AAA", [100.0, 101.0, 102.0])
    df["date"] = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-04"])  # Saturday
    r = daily_returns(df, SESSIONS)
    assert r["on_session"].tolist() == [True, True, False]
    assert r["ret_cc_valid"].tolist() == [False, True, False]
    assert r["ret_co_valid"].tolist() == [False, True, False]
