"""Split and jump consistency check of local prices against a reference source (Yahoo)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from nsa.data.jumps import (
    JUMP_COLUMNS,
    fetch_reference,
    jump_flags,
    missing_on_reference,
    yahoo_symbol,
)
from nsa.data.loaders import load_returns
from nsa.validation.holdout import guard_from_settings

from .test_loaders import _price_frame, _settings, _write_jump_flags, _write_prices

DATES = list(pd.bdate_range("2020-01-02", periods=8).strftime("%Y-%m-%d"))


def _px(stem: str, adj: list[float]) -> pd.DataFrame:
    df = _price_frame(stem, DATES[: len(adj)])
    df["adj_close"] = adj
    df["close"] = adj
    return df


def test_split_detected_k2():
    ref = _px("AAA", [100.0, 101.0, 102.0, 103.0, 104.0])
    local = _px("AAA", [100.0, 101.0, 51.0, 51.5, 52.0])  # unadjusted 2:1 split on day 3
    out = jump_flags(local, ref)
    assert list(out.columns) == JUMP_COLUMNS
    assert len(out) == 1
    row = out.iloc[0]
    assert row["ticker"] == "AAA" and row["date"] == pd.Timestamp(DATES[2])
    assert row["diff"] == pytest.approx(np.log(51 / 101) - np.log(102 / 101))
    assert row["likely_split_k"] == 2


def test_small_diff_not_flagged():
    ref = _px("AAA", [100.0, 101.0, 102.0, 103.0])
    local = _px("AAA", [100.0, 101.0, 102.5, 103.5])  # ~0.5% differences only
    assert jump_flags(local, ref).empty


def test_non_split_jump_has_nan_k():
    ref = _px("AAA", [100.0, 101.0, 102.0])
    local = _px("AAA", [100.0, 101.0, 112.0])  # a 10% jump the reference does not have
    out = jump_flags(local, ref)
    assert len(out) == 1 and np.isnan(out["likely_split_k"].iloc[0])


def test_reverse_split_k3():
    ref = _px("AAA", [10.0, 10.0, 10.0])
    local = _px("AAA", [10.0, 10.0, 30.0])
    assert jump_flags(local, ref)["likely_split_k"].tolist() == [3]


def test_missing_reference_listed():
    local = pd.concat([_px("AAA", [1.0, 2.0]), _px("BBB", [1.0, 2.0])], ignore_index=True)
    ref = _px("AAA", [1.0, 2.0])
    assert missing_on_reference(local, ref) == ["BBB"]
    assert jump_flags(local, ref).empty


def test_yahoo_symbol():
    assert yahoo_symbol("BRK.B") == "BRK-B" and yahoo_symbol("META") == "META"


def test_fetch_reference_chunks_and_retries():
    calls: list[list[str]] = []
    failures = {"B": 1}  # chunk with B fails once, then succeeds

    def fake(symbols, start, end):
        calls.append(list(symbols))
        for s in symbols:
            if failures.get(s):
                failures[s] -= 1
                raise RuntimeError("rate limited")
        frames = [_px(s, [1.0, 2.0]) for s in symbols if s != "ZZZ"]
        return pd.concat(frames, ignore_index=True) if frames else _px("ZZZ", [])

    out, failed = fetch_reference(
        ["A", "B", "C", "ZZZ"],
        date(2020, 1, 1),
        date(2020, 1, 31),
        fetch=fake,
        chunk_size=2,
        pause=0,
        sleep=lambda s: None,
    )
    assert sorted(out["ticker_raw"].unique()) == ["A", "B", "C"]
    assert failed == []
    assert calls[:3] == [["A", "B"], ["A", "B"], ["C", "ZZZ"]]
    assert calls[-1] == ["ZZZ"]  # tickers with no rows are asked once more, alone


def test_fetch_reference_reports_chunks_that_keep_failing():
    def boom(symbols, start, end):
        raise RuntimeError("down")

    out, failed = fetch_reference(
        ["A", "B"], date(2020, 1, 1), date(2020, 1, 2), fetch=boom, pause=0, sleep=lambda s: None
    )
    assert out.empty and failed == ["A", "B"]


def test_load_returns_excludes_flagged(tmp_path):
    s = _settings(tmp_path)
    _write_prices(s, {"AAA": DATES[:4]})
    _write_jump_flags(s, [("AAA", DATES[2])])
    guard = guard_from_settings(s)
    r = load_returns(["AAA"], s, guard, truncate=True)
    assert r["ret_cc_valid"].tolist() == [False, True, False, True]
    assert not r["ret_co_valid"].iloc[2]
    kept = load_returns(["AAA"], s, guard, truncate=True, exclude_jump_flags=False)
    assert kept["ret_cc_valid"].tolist() == [False, True, True, True]


def test_load_returns_requires_jump_artifact(tmp_path):
    s = _settings(tmp_path)
    _write_prices(s, {"AAA": DATES[:2]})
    (s.paths.results / "jump_flags.csv").unlink()
    guard = guard_from_settings(s)
    with pytest.raises(FileNotFoundError, match="jump-check"):
        load_returns(["AAA"], s, guard, truncate=True)


# --------------------------------------------------------------------------- CLI


def _cli_with_members(tmp_path, monkeypatch, members: list[str]):
    from .test_loaders import _cli_repo, _coverage_frame

    root = _cli_repo(tmp_path, monkeypatch)
    (root / "results").mkdir(exist_ok=True)
    _coverage_frame(members).to_parquet(root / "results" / "coverage.parquet")
    sp = root / "data" / "raw" / "sp500"
    sp.mkdir(parents=True, exist_ok=True)
    (sp / "S&P 500 Historical Components & Changes (Updated).csv").write_text(
        f'date,tickers\n2021-12-29,"{",".join(members)}"\n', encoding="utf-8"
    )
    return root


def test_jump_check_command(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import nsa.data.prices
    from nsa.cli import app

    root = _cli_with_members(tmp_path, monkeypatch, ["AAA", "BBB"])
    p = root / "data" / "processed" / "prices" / "AAA.parquet"
    df = pd.read_parquet(p)
    df.loc[2:, ["close", "adj_close"]] /= 2  # unadjusted 2:1 split on 2021-12-30
    df.to_parquet(p, index=False)
    real = nsa.data.prices.fetch_yfinance  # _cli_repo's fake: clean prices for every symbol
    seen: list[list[str]] = []

    def fake(tickers, start, end):
        seen.append(list(tickers))
        assert end < date(2022, 1, 1)
        kept = [t for t in tickers if t != "BBB"]
        return real(kept, start, end) if kept else _price_frame("BBB", [])

    monkeypatch.setattr(nsa.data.prices, "fetch_yfinance", fake)
    result = CliRunner().invoke(app, ["data", "jump-check", "--pause", "0"])
    assert result.exit_code == 0, result.output
    flags = pd.read_csv(root / "results" / "jump_flags.csv")
    assert flags["ticker"].tolist() == ["AAA"] and flags["date"].tolist() == ["2021-12-30"]
    assert flags["likely_split_k"].tolist() == [2]
    missing = pd.read_csv(root / "results" / "jump_check_missing.csv")
    assert missing.to_dict("records") == [
        {"ticker": "BBB", "yahoo_symbol": "BBB", "reason": "no_yahoo_data"}
    ]
    assert (root / "results" / "jump_flags.csv.meta.json").is_file()
    assert seen[0] == ["AAA", "BBB"] and seen[-1] == ["BBB"]


def test_jump_check_sample_needs_out_dir(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    _cli_with_members(tmp_path, monkeypatch, ["AAA"])
    result = CliRunner().invoke(app, ["data", "jump-check", "--limit", "1"])
    assert result.exit_code != 0 and not (tmp_path / "repo" / "results" / "jump_flags.csv").exists()


def test_crosscheck_members_matches_by_canonical_id(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    root = _cli_with_members(tmp_path, monkeypatch, ["AAA", "META"])
    (root / "configs" / "ticker_map.yaml").write_text(
        "renames:\n  - {from: FB, to: META, since: 2022-06-09}\n"
    )
    prices = root / "data" / "processed" / "prices"
    df = pd.read_parquet(prices / "BBB.parquet").assign(ticker_raw="fb")
    df.to_parquet(prices / "fb.parquet", index=False)
    result = CliRunner().invoke(app, ["data", "crosscheck-members", "--min-frac", "0"])
    assert result.exit_code == 0, result.output
    out = pd.read_csv(root / "results" / "price_crosscheck_members.csv")
    assert sorted(out["ticker_raw"]) == ["AAA", "META"]


def test_fetch_reference_retries_symbols_alone_after_chunk_failure():
    calls: list[list[str]] = []

    def fake(symbols, start, end):
        calls.append(list(symbols))
        if "BAD" in symbols:
            raise RuntimeError("one bad symbol breaks the whole chunk")
        return pd.concat([_px(s, [1.0, 2.0]) for s in symbols], ignore_index=True)

    out, failed = fetch_reference(
        ["A", "BAD", "C"],
        date(2020, 1, 1),
        date(2020, 1, 2),
        fetch=fake,
        chunk_size=3,
        retries=1,
        pause=0,
        sleep=lambda s: None,
    )
    assert sorted(out["ticker_raw"].unique()) == ["A", "C"]
    assert failed == ["BAD"]
    assert ["A"] in calls and ["C"] in calls


# --------------------------------------------------------------------------- vendor splices


def test_load_returns_invalidates_vendor_splice_dates_without_yahoo_flag(tmp_path):
    from datetime import date as _date

    from nsa.data.loaders import invalidate_vendor_splices

    s = _settings(tmp_path)
    s = s.model_copy(
        update={
            "prices": s.prices.model_copy(
                update={"vendor_splice_dates": [_date.fromisoformat(DATES[2])]}
            )
        }
    )
    _write_prices(s, {"AAA": DATES[:4]})  # no jump flag for AAA at all
    guard = guard_from_settings(s)
    r = load_returns(["AAA"], s, guard, truncate=True)
    assert r["ret_cc_valid"].tolist() == [False, True, False, True]
    assert r["ret_co_valid"].tolist() == [False, True, False, True]
    raw = load_returns(["AAA"], s, guard, truncate=True, exclude_jump_flags=False)
    assert not raw["ret_cc_valid"].iloc[2]  # applies regardless of the Yahoo flags
    again = invalidate_vendor_splices(raw.assign(ret_cc_valid=True), s)
    assert again["ret_cc_valid"].tolist() == [True, True, False, True]


def test_splice_jump_counts():
    from nsa.data.calendar import trading_sessions
    from nsa.data.prices import daily_returns, splice_jump_counts

    a = _px("AAA", [100.0, 101.0, 30.0, 30.5])  # -120% on DATES[2]
    b = _px("BBB", [100.0, 101.0, 102.0, 103.0])
    sessions = trading_sessions(date(2019, 12, 1), date(2020, 2, 28))
    rets = daily_returns(pd.concat([a, b], ignore_index=True), sessions)
    out = splice_jump_counts(rets, [date.fromisoformat(DATES[2])], sessions)
    assert out.to_dict("records") == [
        {
            "splice_date": DATES[2],
            "prev_session": DATES[1],
            "n_returns": 2,
            "n_abs_gt_10pct": 1,
            "prev_n_returns": 2,
            "prev_n_abs_gt_10pct": 0,
        }
    ]


def test_vendor_splices_command(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    root = _cli_with_members(tmp_path, monkeypatch, ["AAA", "BBB"])
    p = root / "data" / "processed" / "prices" / "AAA.parquet"
    df = pd.read_parquet(p)
    df.loc[2:, ["close", "adj_close"]] /= 4  # level break on 2021-12-30
    df.to_parquet(p, index=False)
    cfg = root / "configs" / "default.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace("[2015-01-02, 2020-07-06]", "[2021-12-30]"),
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["data", "vendor-splices"])
    assert result.exit_code == 0, result.output
    out = pd.read_csv(root / "results" / "vendor_splices.csv")
    assert out[["splice_date", "n_returns", "n_abs_gt_10pct", "prev_n_abs_gt_10pct"]].to_dict(
        "records"
    ) == [
        {"splice_date": "2021-12-30", "n_returns": 2, "n_abs_gt_10pct": 1, "prev_n_abs_gt_10pct": 0}
    ]
    assert out["n_files"].tolist() == [2]
