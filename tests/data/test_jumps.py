"""Split and jump consistency check of local prices against a reference source (Yahoo)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from nsa.data.jumps import (
    JUMP_COLUMNS,
    MISMATCH_COLUMNS,
    compared_days,
    fetch_reference,
    fetch_reference_slow,
    jump_flags,
    missing_on_reference,
    split_reference_mismatch,
    yahoo_symbol,
    yahoo_symbols,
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


def test_yahoo_symbols_rejects_alias_collisions():
    # an alias target with a FNSPID file that is not in scope stays allowed (ABC -> COR)
    assert yahoo_symbols(["ABC", "BRK.B"], {"ABC": "COR"}) == {"ABC": "COR", "BRK.B": "BRK-B"}
    # two in-scope tickers resolving to the same Yahoo symbol
    with pytest.raises(ValueError, match=r"DISCA, DISCK -> WBD"):
        yahoo_symbols(["DISCA", "DISCK"], {"DISCA": "WBD", "DISCK": "WBD"})
    # an alias target that is another in-scope ticker's own symbol
    with pytest.raises(ValueError, match=r"AAA -> BBB"):
        yahoo_symbols(["AAA", "BBB"], {"AAA": "BBB"})
    with pytest.raises(ValueError, match=r"AAA -> BBB"):  # even if BBB is aliased away
        yahoo_symbols(["AAA", "BBB"], {"AAA": "BBB", "BBB": "CCC"})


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
    result = CliRunner().invoke(app, ["data", "jump-check", "--pause", "0", "--slow-pause", "0"])
    assert result.exit_code == 0, result.output
    flags = pd.read_csv(root / "results" / "jump_flags.csv")
    assert flags["ticker"].tolist() == ["AAA"] and flags["date"].tolist() == ["2021-12-30"]
    assert flags["likely_split_k"].tolist() == [2]
    missing = pd.read_csv(root / "results" / "jump_check_missing.csv")
    assert missing.to_dict("records") == [
        {
            "ticker": "BBB",
            "yahoo_symbol": "BBB",
            "reason": "no_yahoo_data",
            "detail": "empty: no rows",
        }
    ]
    mismatch = pd.read_csv(root / "results" / "jump_reference_mismatch.csv")
    assert mismatch.empty and list(mismatch.columns) == MISMATCH_COLUMNS
    assert (root / "results" / "jump_flags.csv.meta.json").is_file()
    assert seen[0] == ["AAA", "BBB"] and seen[-1] == ["BBB"]


def test_jump_check_drops_mismatch_flags_and_reports_aliases_canonically(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import nsa.data.prices
    from nsa.cli import app

    root = _cli_with_members(tmp_path, monkeypatch, ["AAA", "BBB"])
    tm = root / "configs" / "ticker_map.yaml"
    tm.write_text("renames: []\nyahoo_aliases:\n  BBB: BBB2\n", encoding="utf-8")
    dates = list(pd.bdate_range("2021-09-01", "2021-12-31").strftime("%Y-%m-%d"))
    rng = np.random.default_rng(3)
    ra, rb = rng.normal(0, 0.02, len(dates)), rng.normal(0, 0.02, len(dates))
    pdir = root / "data" / "processed" / "prices"
    _walk("AAA", ra, dates).to_parquet(pdir / "AAA.parquet", index=False)
    _walk("BBB", rb, dates).to_parquet(pdir / "BBB.parquet", index=False)
    rb2 = rb.copy()
    rb2[30] += 0.03  # one genuine disagreement on the aliased symbol
    yahoo = {
        "AAA": _walk("AAA", rng.normal(0, 0.02, len(dates)), dates),  # another security
        "BBB2": _walk("BBB2", rb2, dates),
    }
    seen: list[str] = []

    def fake(tickers, start, end):
        assert end < date(2022, 1, 1)
        seen.extend(tickers)
        frames = [yahoo[t] for t in tickers if t in yahoo]
        return pd.concat(frames, ignore_index=True) if frames else _price_frame("X", [])

    monkeypatch.setattr(nsa.data.prices, "fetch_yfinance", fake)
    result = CliRunner().invoke(app, ["data", "jump-check", "--pause", "0", "--slow-pause", "0"])
    assert result.exit_code == 0, result.output
    assert "BBB2" in seen and "BBB" not in seen  # compared under its Yahoo symbol
    mismatch = pd.read_csv(root / "results" / "jump_reference_mismatch.csv", comment="#")
    assert mismatch["ticker"].tolist() == ["AAA"]
    assert mismatch["n_flagged"].iloc[0] / mismatch["n_compared"].iloc[0] > 0.05
    flags = pd.read_csv(root / "results" / "jump_flags.csv", comment="#")
    assert "AAA" not in set(flags["ticker"])  # the mismatched ticker's flags are dropped
    assert flags["ticker"].tolist() == ["BBB"]  # reported under its canonical id
    assert flags["date"].tolist() == [dates[30]]
    missing = pd.read_csv(root / "results" / "jump_check_missing.csv", comment="#")
    assert missing.empty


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
    assert (root / "results" / "price_crosscheck_members.csv.meta.json").is_file()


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


# --------------------------------------------------------------------------- reference mismatch


def test_reference_mismatch_drops_flags_of_mass_flagged_ticker():
    n = 40
    dates = list(pd.bdate_range("2020-01-02", periods=n).strftime("%Y-%m-%d"))
    rng = np.random.default_rng(0)

    def frame(stem, rets):
        df = _price_frame(stem, dates)
        df["adj_close"] = df["close"] = 100 * np.exp(np.cumsum(rets))
        return df

    base = rng.normal(0, 0.01, n)
    other = rng.normal(0, 0.03, n)  # another company: most days differ by > 1%
    split = base.copy()
    split[20] -= np.log(2)  # one genuine unadjusted split
    local = pd.concat([frame("AAA", base), frame("BBB", split)], ignore_index=True)
    ref = pd.concat([frame("AAA", other), frame("BBB", base)], ignore_index=True)
    flags = jump_flags(local, ref)
    n_cmp = compared_days(local, ref)
    assert n_cmp["AAA"] == n_cmp["BBB"] >= 30  # holidays in bdate_range are gaps
    kept, mismatch = split_reference_mismatch(flags, n_cmp)
    assert list(mismatch.columns) == MISMATCH_COLUMNS
    assert mismatch["ticker"].tolist() == ["AAA"]
    row = mismatch.iloc[0]
    assert (
        row["flag_rate"] == pytest.approx(row["n_flagged"] / n_cmp["AAA"])
        and row["flag_rate"] > 0.05
    )
    assert kept["ticker"].tolist() == ["BBB"] and kept["likely_split_k"].tolist() == [2]


def test_reference_mismatch_needs_rate_above_threshold_and_min_flags():
    flags = pd.DataFrame({"ticker": ["A"] * 5 + ["B"] * 2 + ["C"] * 5})
    n_cmp = pd.Series({"A": 100, "B": 10, "C": 200})  # A 5%, B 20% but 2 flags, C 2.5%
    kept, mismatch = split_reference_mismatch(flags, n_cmp)
    assert mismatch.empty and len(kept) == 12
    kept, mismatch = split_reference_mismatch(flags, pd.Series({"A": 99, "B": 10, "C": 200}))
    assert mismatch["ticker"].tolist() == ["A"]  # 5/99 > 5%


# --------------------------------------------------------------------------- slow second pass


def test_fetch_reference_slow_recovers_throttled_symbol_and_records_reasons():
    calls: list[list[str]] = []
    waits: list[float] = []
    answers = {"B": [False, False, False, True]}  # empty 3 times (throttled), then data

    def fake(symbols, start, end):
        calls.append(list(symbols))
        frames = []
        for s in symbols:
            if s == "BAD":
                raise RuntimeError("boom\nsecond line")
            if s == "GONE":
                continue
            seq = answers.get(s)
            if seq is not None and not seq.pop(0):
                continue
            frames.append(_px(s, [1.0, 2.0]))
        return pd.concat(frames, ignore_index=True) if frames else _px("X", [])

    out, reasons = fetch_reference_slow(
        ["BAD", "A", "B", "GONE"],
        date(2020, 1, 1),
        date(2020, 1, 10),
        fetch=fake,
        chunk_size=4,
        pause=0,
        slow_pause=5.0,
        slow_retries=1,
        sleep=waits.append,
        explain=lambda s: "possibly delisted" if s == "GONE" else None,
    )
    assert sorted(out["ticker_raw"].unique()) == ["A", "B"]  # B recovered by the slow pass
    assert reasons == {
        "BAD": "error: RuntimeError: boom second line",
        "GONE": "empty: possibly delisted",
    }
    assert ["B"] in calls[-6:] and waits[-2:] == [5.0, 10.0]  # one symbol at a time, backoff


# --------------------------------------------------------------------------- yahoo aliases


def _walk(stem: str, rets: np.ndarray, dates: list[str]) -> pd.DataFrame:
    df = _price_frame(stem, dates)
    df["adj_close"] = df["close"] = 50 * np.exp(np.cumsum(rets))
    return df


def test_alias_accepted_only_with_high_correlation_and_enough_days():
    from nsa.data.jumps import alias_evidence, alias_yaml

    dates = list(pd.bdate_range("2019-01-02", periods=120).strftime("%Y-%m-%d"))
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.015, len(dates))
    fnspid = _walk("ANTM", r, dates)
    same = _walk("ANTM", r + rng.normal(0, 0.0005, len(dates)), dates)  # renamed: ELV
    reused = _walk("ANTM", rng.normal(0, 0.015, len(dates)), dates)  # another company
    ok = alias_evidence(fnspid, same)
    assert ok["accepted"] and ok["corr"] > 0.99 and ok["n_overlap"] >= 60
    assert ok["share_within_1pct"] == 1.0 and ok["n_outliers"] == 0 and ok["corr_robust"] > 0.99
    bad = alias_evidence(fnspid, reused)
    assert not bad["accepted"] and bad["corr"] < 0.5
    assert bad["share_within_1pct"] < 0.95 and bad["corr_robust"] < 0.5
    # a correlated low-volatility peer passes the 1% share leg; corr_robust must reject it
    base = rng.normal(0, 0.008, len(dates))
    peer = 0.8 * base + np.sqrt(1 - 0.8**2) * rng.normal(0, 0.008, len(dates))
    quiet = alias_evidence(_walk("ANTM", base, dates), _walk("ANTM", peer, dates))
    assert not quiet["accepted"] and quiet["corr_robust"] < 0.99
    short = alias_evidence(fnspid.iloc[:40], same.iloc[:40])  # too few common days
    assert short["corr"] > 0.99 and not short["accepted"]
    none = alias_evidence(fnspid, same.iloc[0:0])
    assert none["n_overlap"] == 0 and not none["accepted"]
    # vendor splice dates are left out of the comparison
    spliced = fnspid.copy()
    spliced.loc[60:, ["close", "adj_close"]] *= 0.25
    day = spliced["date"].iloc[60].date()
    one_outlier = alias_evidence(spliced, same)
    assert one_outlier["n_outliers"] == 1 and one_outlier["corr"] < 0.9
    excluded = alias_evidence(spliced, same, exclude_dates=[day])
    assert excluded["accepted"] and excluded["n_outliers"] == 0
    assert excluded["n_overlap"] == ok["n_overlap"] - 1
    rows = pd.DataFrame([{**ok, "ticker": "ANTM", "yahoo_symbol": "ELV"}])
    rows = pd.concat(
        [rows, pd.DataFrame([{**bad, "ticker": "TT", "yahoo_symbol": "TT"}])], ignore_index=True
    )
    text = alias_yaml(rows, date(2026, 12, 2))
    assert text.splitlines()[1] == "  ANTM: ELV" and "TT" not in text
    assert text.startswith(
        f"  # corr {ok['corr']:.4f} (robust {ok['corr_robust']:.4f}, 0 outliers)"
    )
    assert f"100.0% within 1% on {ok['n_overlap']} days " in text


def test_alias_with_two_vendor_outlier_days_is_accepted():
    """PEAK -> DOC: the same company, but two FNSPID bad prints (2019-11-05/06) push the plain
    Pearson correlation below 0.99. The robust rule still accepts it."""
    from nsa.data.jumps import alias_evidence

    dates = list(pd.bdate_range("2019-06-03", periods=250).strftime("%Y-%m-%d"))
    rng = np.random.default_rng(7)
    r = rng.normal(0, 0.012, len(dates))
    same = _walk("PEAK", r, dates)
    bad_print = r.copy()
    bad_print[100] += 0.35  # one-day bad print that reverts the next day
    bad_print[101] -= 0.35
    fnspid = _walk("PEAK", bad_print, dates)
    ev = alias_evidence(fnspid, same)
    assert ev["corr"] < 0.99  # the plain rule would reject it
    assert ev["n_outliers"] == 2 and ev["corr_robust"] > 0.99
    assert ev["share_within_1pct"] >= 0.95 and ev["accepted"]
    # a reused symbol stays rejected even when its outliers are dropped
    other = _walk("PEAK", r * 0.5 + rng.normal(0, 0.01, len(dates)), dates)
    ev_other = alias_evidence(fnspid, other)
    assert not ev_other["accepted"] and ev_other["share_within_1pct"] < 0.95


def test_ticker_map_reads_yahoo_aliases(tmp_path):
    from nsa.data.universe import TickerMap

    p = tmp_path / "tm.yaml"
    p.write_text("renames: []\nyahoo_aliases:\n  # corr 0.999 on 2000 days\n  ANTM: ELV\n")
    tm = TickerMap.from_yaml(p)
    assert tm.yahoo_aliases == {"ANTM": "ELV"}
    assert yahoo_symbol("ANTM", tm.yahoo_aliases) == "ELV" and yahoo_symbol("BRK.B") == "BRK-B"


def test_yahoo_aliases_propose_command(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import nsa.data.jumps
    import nsa.data.prices
    from nsa.cli import app

    root = _cli_with_members(tmp_path, monkeypatch, ["AAA", "BBB"])
    dates = list(pd.bdate_range("2021-06-01", "2021-12-31").strftime("%Y-%m-%d"))
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.015, len(dates))
    pdir = root / "data" / "processed" / "prices"
    _walk("AAA", r, dates).to_parquet(pdir / "AAA.parquet", index=False)
    _walk("BBB", r, dates).to_parquet(pdir / "BBB.parquet", index=False)
    yahoo = {"NEWA": _walk("NEWA", r, dates), "NEWB": _walk("NEWB", -r, dates)}

    def fake(tickers, start, end):
        assert end < date(2022, 1, 1)
        frames = [yahoo[t] for t in tickers if t in yahoo]
        return pd.concat(frames, ignore_index=True) if frames else _price_frame("X", [])

    monkeypatch.setattr(nsa.data.prices, "fetch_yfinance", fake)
    monkeypatch.setattr(nsa.data.jumps, "ALIAS_CANDIDATES", {"AAA": ["NEWA"]})
    args = ["data", "yahoo-aliases", "--propose", "--slow-pause", "0", "--candidate", "BBB=NEWB"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    out = pd.read_csv(root / "results" / "yahoo_alias_candidates.csv").set_index("ticker")
    assert out.loc["AAA", "accepted"] and not out.loc["BBB", "accepted"]
    assert "  AAA: NEWA" in result.output and "BBB: NEWB" not in result.output


def test_fetch_yfinance_keeps_the_logged_reason_for_an_empty_symbol(monkeypatch):
    import logging

    import yfinance

    from nsa.data.prices import fetch_yfinance, yfinance_error

    def fake_download(ticker, **kwargs):
        logging.getLogger("yfinance").error("$%s: possibly delisted; no timezone found", ticker)
        return pd.DataFrame()

    monkeypatch.setattr(yfinance, "download", fake_download)
    out = fetch_yfinance(["GONE"], date(2020, 1, 1), date(2020, 1, 31))
    assert out.empty
    assert yfinance_error("GONE") == "possibly delisted; no timezone found"
