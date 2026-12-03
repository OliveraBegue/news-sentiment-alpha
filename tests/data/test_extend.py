"""Extension of truncated FNSPID price files with a pinned Yahoo snapshot (Yahoo simulated)."""

import json
from datetime import date

import pandas as pd
import pytest

from nsa.data import download as dl
from nsa.data.extend import EXTENSION_COLUMNS, TRUNCATED_COLUMNS, extend_prices, find_truncated
from nsa.data.loaders import load_prices, load_returns
from nsa.validation.holdout import guard_from_settings

from .test_loaders import _price_frame, _settings, _write_constituents

HOLDOUT = pd.Timestamp("2022-01-01")
FNSPID_AAA = list(pd.bdate_range("2020-06-26", "2020-07-02").strftime("%Y-%m-%d"))
YAHOO_AAA = ["2020-07-02", "2020-07-06", "2020-07-07", "2020-07-08"]  # 07-03 is a holiday


def _write(s, sub: str, frames: dict[str, pd.DataFrame]) -> None:
    d = s.paths.processed / sub
    d.mkdir(parents=True, exist_ok=True)
    for stem, df in frames.items():
        df.to_parquet(d / f"{stem}.parquet", index=False)


def _px(stem: str, dates: list[str], base: float = 10.0) -> pd.DataFrame:
    return _price_frame(stem, dates, base=base)


class FakeYahoo:
    """Returns ``data[symbol]`` restricted to ``[start, end]``; records every call."""

    def __init__(self, data: dict[str, pd.DataFrame]) -> None:
        self.data = data
        self.calls: list[tuple[list[str], date, date]] = []

    def __call__(self, symbols, start, end):
        self.calls.append((list(symbols), start, end))
        frames = []
        for s in symbols:
            df = self.data.get(s)
            if df is None:
                continue
            inside = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
            frames.append(df[inside].assign(ticker_raw=s))
        if not frames:
            return _px("X", [])
        return pd.concat(frames, ignore_index=True)


def _repo(tmp_path):
    """AAA: member to the end, FNSPID ends 2020-07-02. BBB: FNSPID ends 2020-07-02 but left the
    index on 2020-06-01. CCC: member, complete. GOOGL: not a member, FAANG, ends 2020-04-01.
    ZZZ: neither member nor FAANG, truncated."""
    s = _settings(tmp_path)
    _write_constituents(s, [("2015-01-02", "AAA,BBB,CCC"), ("2020-06-01", "AAA,CCC")])
    _write(
        s,
        "prices",
        {
            "AAA": _px("AAA", FNSPID_AAA, base=100.0),
            "BBB": _px("BBB", FNSPID_AAA),
            "CCC": _px("CCC", ["2021-12-30", "2021-12-31", "2022-01-03"]),
            "googl": _px("googl", ["2020-03-31", "2020-04-01"]),
            "ZZZ": _px("ZZZ", ["2020-03-31", "2020-04-01"]),
        },
    )
    return s


def test_find_truncated_uses_membership(tmp_path):
    s = _repo(tmp_path)
    out = find_truncated(s, guard_from_settings(s))
    assert list(out.columns) == TRUNCATED_COLUMNS
    rows = out.set_index("ticker")
    assert sorted(rows.index) == ["AAA", "BBB", "GOOGL"]  # CCC complete, ZZZ out of scope
    assert rows.loc["AAA", "needs_extension"]
    assert not rows.loc["BBB", "needs_extension"]  # membership ended before the file did
    assert rows.loc["BBB", "membership_end"] == pd.Timestamp("2020-05-29")
    assert rows.loc["GOOGL", "needs_extension"]  # FAANG always run to 2021-12-31
    assert rows.loc["GOOGL", "membership_end"] == pd.Timestamp("2021-12-31")
    assert rows.loc["GOOGL", "ticker_raw"] == "googl"
    assert rows.loc["AAA", "fnspid_last_date"] == pd.Timestamp("2020-07-02")


def _yahoo_aaa() -> pd.DataFrame:
    # Yahoo levels on another adjustment basis (x0.5), plus rows past the holdout.
    df = _px("AAA", [*YAHOO_AAA, "2021-12-31", "2022-01-03"], base=50.0)
    return df


def test_extension_never_reaches_holdout(tmp_path):
    s = _repo(tmp_path)
    fake = FakeYahoo({"AAA": _yahoo_aaa()})
    rep = extend_prices(
        find_truncated(s, guard_from_settings(s)), s, snapshot=date(2026, 12, 2), fetch=fake,
        pause=0, sleep=lambda x: None,
    )  # fmt: skip
    assert all(end < HOLDOUT.date() for _, _, end in fake.calls)
    snap = s.paths.raw / "yahoo" / "2026-12-02" / "AAA.parquet"
    assert pd.read_parquet(snap)["date"].max() < HOLDOUT
    ext = pd.read_parquet(s.paths.processed / "prices_ext" / "AAA.parquet")
    assert ext["date"].max() == pd.Timestamp("2021-12-31")
    assert ext["date"].min() == pd.Timestamp("2020-07-06")  # strictly after the FNSPID end
    assert set(ext["ticker_raw"]) == {"AAA"}
    # the loaders accept it without truncation (no holdout row)
    px = load_prices(["AAA"], s, guard_from_settings(s))
    assert px["date"].max() == pd.Timestamp("2021-12-31")
    assert rep.n_candidates == 2 and rep.n_extended == 1
    assert rep.missing_on_yahoo == ["GOOGL"] and rep.n_missing_on_yahoo == 1
    assert rep.n_rows_added == 4


def test_extension_records_manifest_and_artifact(tmp_path):
    s = _repo(tmp_path)
    fake = FakeYahoo({"AAA": _yahoo_aaa()})
    extend_prices(
        find_truncated(s, guard_from_settings(s)), s, snapshot=date(2026, 12, 2), fetch=fake,
        pause=0, sleep=lambda x: None,
    )  # fmt: skip
    entry = dl.manifest_entry(s.paths.raw, s.paths.raw / "yahoo" / "2026-12-02" / "AAA.parquet")
    assert entry["source_url_or_repo"] == "yahoo" and entry["revision"] == "2026-12-02"
    public = json.loads((s.paths.results / "raw_manifest.json").read_text(encoding="utf-8"))
    assert [e["file"] for e in public] == ["yahoo/2026-12-02/AAA.parquet"]
    art = pd.read_csv(s.paths.results / "price_extension.csv", comment="#")
    assert list(art.columns) == EXTENSION_COLUMNS
    a = art.set_index("ticker")
    assert a.loc["AAA", "status"] == "extended"
    assert a.loc["AAA", "join_date"] == "2020-07-06"
    assert a.loc["AAA", "last_added"] == "2021-12-31"
    assert a.loc["AAA", "n_rows_added"] == 4
    assert a.loc["AAA", "overlap_date"] == "2020-07-02"
    assert a.loc["AAA", "adj_close_ratio"] == pytest.approx(50.5 / 104.5)
    assert a.loc["GOOGL", "status"] == "missing_on_yahoo"
    assert a.loc["GOOGL", "detail"] == "empty: no rows"
    assert a.loc["BBB", "status"] == "not_needed"  # truncated, membership ended first
    assert a.loc["BBB", "n_rows_added"] == 0


def test_fnspid_wins_on_overlap(tmp_path):
    s = _repo(tmp_path)
    _write(s, "prices_ext", {"AAA": _px("AAA", YAHOO_AAA[:-1], base=7.0)})  # overlaps 07-02
    px = load_prices(["AAA"], s, guard_from_settings(s))
    assert px["date"].is_unique
    last_fnspid = px[px["date"] == pd.Timestamp("2020-07-02")].iloc[0]
    assert last_fnspid["source"] == "fnspid" and last_fnspid["close"] == pytest.approx(104.5)
    assert px.loc[px["source"] == "yahoo", "date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-07-06",
        "2020-07-07",
    ]


def test_join_day_invalid(tmp_path):
    s = _repo(tmp_path)
    s = s.model_copy(update={"prices": s.prices.model_copy(update={"vendor_splice_dates": []})})
    _write(s, "prices_ext", {"AAA": _px("AAA", YAHOO_AAA[1:], base=7.0)})
    r = load_returns(["AAA"], s, guard_from_settings(s)).set_index("date")
    join = r.loc[pd.Timestamp("2020-07-06")]
    assert join["source"] == "yahoo"
    assert join["gap_sessions"] == 0  # the join itself is contiguous ...
    assert not join["ret_cc_valid"] and not join["ret_co_valid"]  # ... but never valid
    after = r.loc[pd.Timestamp("2020-07-07")]
    assert after["ret_cc_valid"] and after["ret_co_valid"]
    assert r.loc[pd.Timestamp("2020-07-02"), "ret_cc_valid"]


def test_snapshot_reused_when_sha_matches(tmp_path):
    s = _repo(tmp_path)
    fake = FakeYahoo({"AAA": _yahoo_aaa()})
    trunc = find_truncated(s, guard_from_settings(s))
    kw = {"fetch": fake, "pause": 0, "sleep": lambda x: None}
    extend_prices(trunc, s, snapshot=date(2026, 12, 2), **kw)
    n_calls = len(fake.calls)
    first = pd.read_parquet(s.paths.processed / "prices_ext" / "AAA.parquet")
    fake.data["AAA"] = _px("AAA", YAHOO_AAA, base=1.0)  # Yahoo changed since the snapshot
    rep = extend_prices(trunc, s, snapshot=date(2026, 12, 9), **kw)
    called = [sym for syms, _, _ in fake.calls[n_calls:] for sym in syms]
    assert "AAA" not in called  # reused without network
    again = pd.read_parquet(s.paths.processed / "prices_ext" / "AAA.parquet")
    pd.testing.assert_frame_equal(first, again)
    assert rep.per_ticker.set_index("ticker").loc["AAA", "snapshot"] == "2026-12-02"
    # a corrupted snapshot (sha mismatch) is downloaded again under the new date
    snap = s.paths.raw / "yahoo" / "2026-12-02" / "AAA.parquet"
    snap.write_bytes(snap.read_bytes() + b"x")
    with pytest.warns(UserWarning, match="Yahoo revised its history"):
        rep = extend_prices(trunc, s, snapshot=date(2026, 12, 9), **kw)
    assert rep.sha_changed == ["AAA"]  # Yahoo's bars changed since the committed manifest
    assert "AAA" in [sym for syms, _, _ in fake.calls for sym in syms][n_calls:]
    assert rep.per_ticker.set_index("ticker").loc["AAA", "snapshot"] == "2026-12-09"
    assert (s.paths.raw / "yahoo" / "2026-12-09" / "AAA.parquet").is_file()


def test_identical_redownload_gives_no_sha_warning(tmp_path):
    import warnings

    s = _repo(tmp_path)
    fake = FakeYahoo({"AAA": _yahoo_aaa()})
    trunc = find_truncated(s, guard_from_settings(s))
    kw = {"fetch": fake, "pause": 0, "sleep": lambda x: None}
    extend_prices(trunc, s, snapshot=date(2026, 12, 2), **kw)  # writes the committed manifest
    (s.paths.raw / "yahoo" / "2026-12-02" / "AAA.parquet").unlink()  # forces a re-download
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = extend_prices(trunc, s, snapshot=date(2026, 12, 9), **kw)
    assert rep.sha_changed == []
    assert rep.per_ticker.set_index("ticker").loc["AAA", "snapshot"] == "2026-12-09"


def test_source_column(tmp_path):
    s = _repo(tmp_path)
    _write(s, "prices_ext", {"AAA": _px("AAA", YAHOO_AAA[1:], base=7.0)})
    g = guard_from_settings(s)
    px = load_prices(["AAA", "CCC"], s, g, truncate=True)
    assert set(px["source"]) == {"fnspid", "yahoo"}
    assert (px.loc[px["ticker"] == "CCC", "source"] == "fnspid").all()
    assert px.loc[px["source"] == "yahoo", "date"].min() == pd.Timestamp("2020-07-06")
    only = load_prices(["AAA"], s, g, include_extensions=False)
    assert set(only["source"]) == {"fnspid"} and only["date"].max() == pd.Timestamp("2020-07-02")
    r = load_returns(["AAA"], s, g, include_extensions=False)
    assert set(r["source"]) == {"fnspid"}
    empty = load_prices([], s, g)
    assert "source" in empty.columns and empty.empty


def test_stale_extension_removed(tmp_path):
    s = _repo(tmp_path)
    _write(s, "prices_ext", {"OLD": _px("OLD", YAHOO_AAA)})
    fake = FakeYahoo({"AAA": _yahoo_aaa()})
    extend_prices(
        find_truncated(s, guard_from_settings(s)), s, snapshot=date(2026, 12, 2), fetch=fake,
        pause=0, sleep=lambda x: None,
    )  # fmt: skip
    assert sorted(p.stem for p in (s.paths.processed / "prices_ext").glob("*.parquet")) == ["AAA"]


def test_extend_prices_command(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import nsa.data.prices
    from nsa.cli import app

    from .test_loaders import _cli_repo

    root = _cli_repo(tmp_path, monkeypatch)  # AAA, BBB run to 2022-01-03: nothing truncated
    p = root / "data" / "processed" / "prices" / "AAA.parquet"
    df = pd.read_parquet(p)
    df.iloc[:2].to_parquet(p, index=False)  # AAA now ends 2021-12-29
    sp = root / "data" / "raw" / "sp500"
    sp.mkdir(parents=True)
    (sp / "S&P 500 Historical Components & Changes (Updated).csv").write_text(
        'date,tickers\n2021-12-01,"AAA,BBB"\n', encoding="utf-8"
    )
    seen: list[tuple[list[str], date, date]] = []
    real = nsa.data.prices.fetch_yfinance  # _cli_repo's fake

    def fake(tickers, start, end):
        seen.append((list(tickers), start, end))
        return real(tickers, start, end)

    monkeypatch.setattr(nsa.data.prices, "fetch_yfinance", fake)
    result = CliRunner().invoke(app, ["data", "extend-prices", "--pause", "0"])
    assert result.exit_code == 0, result.output
    assert seen and seen[0][0] == ["AAA"] and seen[0][2] == date(2021, 12, 31)
    art = pd.read_csv(root / "results" / "price_extension.csv", comment="#")
    assert art["ticker"].tolist() == ["AAA"] and art["n_rows_added"].tolist() == [2]
    assert "extended=1" in result.output


def test_vendor_splice_dates_do_not_invalidate_yahoo_rows(tmp_path):
    s = _repo(tmp_path)
    splice = date(2020, 7, 7)
    s = s.model_copy(
        update={"prices": s.prices.model_copy(update={"vendor_splice_dates": [splice]})}
    )
    _write(s, "prices_ext", {"AAA": _px("AAA", YAHOO_AAA[1:], base=7.0)})
    r = load_returns(["AAA", "BBB"], s, guard_from_settings(s), include_extensions=True)
    r = r.set_index(["ticker", "date"])
    assert r.loc[("AAA", pd.Timestamp(splice)), "ret_cc_valid"]  # a Yahoo row: no FNSPID splice
    assert not r.loc[("AAA", pd.Timestamp("2020-07-06")), "ret_cc_valid"]  # the join


def test_snapshot_refetched_when_it_starts_too_late(tmp_path):
    s = _repo(tmp_path)
    trunc = find_truncated(s, guard_from_settings(s))
    late = _px("AAA", ["2020-07-08", "2021-12-31"], base=50.0)  # misses 07-02 and 07-06
    dl.save_yahoo_snapshot(s.paths.raw, "AAA", late, date(2026, 12, 1))
    dl.write_public_manifest(s.paths.raw, s.paths.results / "raw_manifest.json")  # committed
    fake = FakeYahoo({"AAA": _yahoo_aaa()})
    with pytest.warns(UserWarning, match="starts too late") as rec:
        rep = extend_prices(
            trunc, s, snapshot=date(2026, 12, 2), fetch=fake, pause=0, sleep=lambda x: None
        )
    assert not any("revised" in str(w.message) for w in rec)
    assert rep.sha_changed == ["AAA"]
    assert "AAA" in [sym for syms, _, _ in fake.calls for sym in syms]
    row = rep.per_ticker.set_index("ticker").loc["AAA"]
    assert row["snapshot"] == "2026-12-02" and row["join_date"] == "2020-07-06"


def test_yahoo_alias_used_for_fetch(tmp_path):
    s = _repo(tmp_path)
    tm = s.paths.root / "configs" / "ticker_map.yaml"
    tm.write_text(tm.read_text(encoding="utf-8") + "yahoo_aliases:\n  AAA: AAA2\n")
    fake = FakeYahoo({"AAA2": _yahoo_aaa()})
    rep = extend_prices(
        find_truncated(s, guard_from_settings(s)), s, snapshot=date(2026, 12, 2), fetch=fake,
        pause=0, sleep=lambda x: None,
    )  # fmt: skip
    row = rep.per_ticker.set_index("ticker").loc["AAA"]
    assert row["yahoo_symbol"] == "AAA2" and row["status"] == "extended"
    assert (s.paths.raw / "yahoo" / "2026-12-02" / "AAA2.parquet").is_file()
    ext = pd.read_parquet(s.paths.processed / "prices_ext" / "AAA.parquet")
    assert set(ext["ticker_raw"]) == {"AAA"}


def test_alias_collision_raises_before_any_fetch(tmp_path):
    s = _repo(tmp_path)
    tm = s.paths.root / "configs" / "ticker_map.yaml"
    tm.write_text(tm.read_text(encoding="utf-8") + "yahoo_aliases:\n  AAA: GOOGL\n")
    fake = FakeYahoo({"GOOGL": _yahoo_aaa()})
    with pytest.raises(ValueError, match="AAA -> GOOGL"):
        extend_prices(
            find_truncated(s, guard_from_settings(s)), s, snapshot=date(2026, 12, 2), fetch=fake,
            pause=0, sleep=lambda x: None,
        )  # fmt: skip
    assert fake.calls == []


def test_reference_mismatch_ticker_still_extended_with_a_note(tmp_path):
    # AMCR-like: the jump check found Yahoo serving another security on most days
    s = _repo(tmp_path)
    s.paths.results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"ticker": ["AAA", "ZZZ"], "n_compared": [2037, 900], "n_flagged": [475, 90],
         "flag_rate": [475 / 2037, 0.1]}
    ).to_csv(s.paths.results / "jump_reference_mismatch.csv", index=False)  # fmt: skip
    fake = FakeYahoo({"AAA": _yahoo_aaa()})
    rep = extend_prices(
        find_truncated(s, guard_from_settings(s)), s, snapshot=date(2026, 12, 2), fetch=fake,
        pause=0, sleep=lambda x: None,
    )  # fmt: skip
    per = rep.per_ticker.set_index("ticker")
    assert per.loc["AAA", "status"] == "extended"
    assert per.loc["AAA", "detail"] == "reference_mismatch: flags rate 23.3%"
    assert pd.isna(per.loc["BBB", "detail"])  # not in the mismatch list
    art = pd.read_csv(s.paths.results / "price_extension.csv", comment="#").set_index("ticker")
    assert art.loc["AAA", "detail"] == "reference_mismatch: flags rate 23.3%"


def test_extension_row_in_the_holdout_raises_even_when_truncating(tmp_path):
    s = _repo(tmp_path)
    _write(s, "prices_ext", {"AAA": _px("AAA", ["2020-07-06", "2022-01-03"], base=7.0)})
    g = guard_from_settings(s)
    with pytest.raises(ValueError, match="Yahoo extension of AAA has rows on or after"):
        load_prices(["AAA"], s, g, truncate=True)
    with pytest.raises(ValueError, match="on or after 2022-01-01"):
        load_returns(["AAA"], s, g, truncate=True)


def test_fully_overlapped_extension_raises(tmp_path):
    s = _repo(tmp_path)
    _write(s, "prices_ext", {"AAA": _px("AAA", FNSPID_AAA[-2:], base=7.0)})  # nothing new
    with pytest.raises(ValueError, match="re-run `nsa data extend-prices`"):
        load_prices(["AAA"], s, guard_from_settings(s))


def test_overlap_cut_uses_pre_holdout_fnspid_end(tmp_path):
    s = _repo(tmp_path)
    fn = _px("AAA", [*FNSPID_AAA, "2022-01-03"], base=100.0)  # a stray holdout row
    _write(s, "prices", {"AAA": fn})
    _write(s, "prices_ext", {"AAA": _px("AAA", YAHOO_AAA[1:], base=7.0)})
    px = load_prices(["AAA"], s, guard_from_settings(s), truncate=True)
    assert px.loc[px["source"] == "yahoo", "date"].min() == pd.Timestamp("2020-07-06")


def test_apply_return_validity_is_the_single_rule_set(tmp_path):
    from nsa.data.loaders import apply_return_validity
    from nsa.data.prices import daily_returns, sessions_covering

    from .test_loaders import _write_jump_flags

    s = _repo(tmp_path)
    s = s.model_copy(
        update={"prices": s.prices.model_copy(update={"vendor_splice_dates": [date(2020, 6, 30)]})}
    )
    _write_jump_flags(s, [("AAA", "2020-07-01")])
    px = pd.concat(
        [_px("AAA", FNSPID_AAA).assign(source="fnspid"),
         _px("AAA", YAHOO_AAA[1:]).assign(source="yahoo")],
        ignore_index=True,
    )  # fmt: skip
    rets = daily_returns(px, sessions_covering(px)).assign(source=px["source"], ticker="AAA")
    out = apply_return_validity(rets, s).set_index("date")["ret_cc_valid"]
    bad = {"2020-06-26", "2020-06-30", "2020-07-01", "2020-07-06"}  # first, splice, flag, join
    assert {d.date().isoformat() for d in out.index[~out]} == bad
    loaded = load_returns(["AAA"], s, guard_from_settings(s)).set_index("date")["ret_cc_valid"]
    assert loaded.loc[pd.Timestamp("2020-07-01")] == out.loc[pd.Timestamp("2020-07-01")]
