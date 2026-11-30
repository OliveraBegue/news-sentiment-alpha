import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nsa.data.prices import (
    PriceIngestReport,
    compare_sources,
    daily_returns,
    fetch_yfinance,
    ingest_fnspid_prices,
)
from nsa.data.schemas import PriceSchema

FIXTURES = Path(__file__).parent.parent / "fixtures" / "prices_sample"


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
    assert report.files_skipped == 3
    assert report.files_read == 6
    assert report.tickers_written == 5  # EMPT has no rows


def test_ingest_accounting(price_zip: Path, tmp_path: Path):
    out = tmp_path / "prices"
    r = ingest_fnspid_prices(price_zip, out)
    assert r.rows_read == 5 + 5 + 3 + 4 + 2
    assert r.rows_rejected_nan == 1  # NANR empty close
    assert r.rows_rejected_duplicate_date == 2  # both 2020-01-03 rows of DUPL
    assert r.rows_rejected_nonpositive == 2  # BADX open=0 and close=-1
    assert r.rows_written == r.rows_read - 1 - 2 - 2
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
    r0 = daily_returns(base)
    r1 = daily_returns(changed)
    cols = ["ret_cc", "ret_oc", "ret_co"]
    pd.testing.assert_frame_equal(r0[cols].iloc[:4], r1[cols].iloc[:4])
    assert r0["ret_cc"].iloc[3] == pytest.approx(np.log(103.0 / 102.0))


def test_returns_first_row_nan_and_per_ticker():
    a = _frame("AAA", [100.0, 110.0])
    b = _frame("BBB", [10.0, 11.0])
    out = daily_returns(pd.concat([b, a], ignore_index=True))
    firsts = out.groupby("ticker_raw").head(1)
    assert firsts[["ret_cc", "ret_co"]].isna().all().all()
    assert len(out) == 4
    assert out.loc[out.ticker_raw == "AAA", "ret_cc"].iloc[1] == pytest.approx(np.log(1.1))


def test_returns_definitions():
    df = _frame("AAA", [100.0, 104.0], opens=[100.0, 102.0], closes=[100.0, 104.0])
    r = daily_returns(df)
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
    r = daily_returns(df)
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


def test_cli_ingest_prices(price_zip: Path, tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from nsa.cli import app

    raw = tmp_path / "raw"
    (raw / "fnspid" / "Stock_price").mkdir(parents=True)
    (raw / "fnspid" / "Stock_price" / "full_history.zip").write_bytes(price_zip.read_bytes())
    paths = SimpleNamespace(raw=raw, processed=tmp_path / "proc", results=tmp_path / "res")
    monkeypatch.setattr("nsa.config.load_settings", lambda: SimpleNamespace(paths=paths))
    result = CliRunner().invoke(app, ["data", "ingest-prices"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "proc" / "prices" / "AAPL.parquet").is_file()
    assert (tmp_path / "res" / "ingest_prices_report.json").is_file()
