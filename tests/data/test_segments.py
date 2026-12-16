"""Listing segments: a price file split at long gaps; foreign segments of reused tickers."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from nsa.data.calendar import trading_sessions
from nsa.data.loaders import load_returns
from nsa.data.prices import SEGMENT_GAP_SESSIONS, daily_returns
from nsa.data.segments import foreign_rows, listing_segments
from nsa.validation.holdout import guard_from_settings

from .test_loaders import _settings, _write_constituents

SESSIONS = trading_sessions(date(2009, 12, 1), date(2013, 12, 31))


def _prices(stem: str, dates: pd.DatetimeIndex | list) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates).astype("datetime64[ns]")
    px = 10.0 + np.arange(len(dates), dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "ticker_raw": stem,
            "open": px,
            "high": px + 1,
            "low": px - 0.5,
            "close": px,
            "adj_close": px,
            "volume": 100.0,
        }
    )


def _span(start: str, end: str) -> pd.DatetimeIndex:
    s = SESSIONS
    return s[(s >= pd.Timestamp(start)) & (s <= pd.Timestamp(end))]


def _skip(n_missed: int) -> pd.DatetimeIndex:
    """Sessions in 2010 with ``n_missed`` sessions missing after the tenth."""
    s = _span("2010-01-04", "2010-12-31")
    return s[:10].append(s[10 + n_missed :])


def test_segment_threshold_is_twenty():
    assert SEGMENT_GAP_SESSIONS == 20


def test_segment_starts_after_more_than_twenty_missed_sessions():
    r = daily_returns(_prices("AAA", _skip(21)), SESSIONS)
    assert r["segment_id"].tolist() == [0] * 10 + [1] * (len(r) - 10)
    assert not r["ret_cc_valid"].iloc[10]
    assert r["ret_cc_valid"].iloc[11]


def test_gap_of_twenty_sessions_keeps_one_segment():
    r = daily_returns(_prices("AAA", _skip(20)), SESSIONS)
    assert (r["segment_id"] == 0).all()
    assert r["gap_sessions"].max() == 20


def test_segment_id_counts_per_file():
    a = _prices("AAA", _skip(30))
    b = _prices("BBB", _span("2010-01-04", "2010-03-31"))
    r = daily_returns(pd.concat([b, a], ignore_index=True), SESSIONS)
    assert set(r.loc[r["ticker_raw"] == "BBB", "segment_id"]) == {0}
    assert set(r.loc[r["ticker_raw"] == "AAA", "segment_id"]) == {0, 1}


def _rets(frames: list[pd.DataFrame]) -> pd.DataFrame:
    r = daily_returns(pd.concat(frames, ignore_index=True), SESSIONS)
    r.insert(0, "ticker", r["ticker_raw"].str.upper())
    return r


def _membership(ticker: str, start: str, end: str) -> pd.DataFrame:
    s = _span(start, end)
    return pd.DataFrame({"session": s, "ticker": ticker})


def test_earlier_unrelated_listing_is_foreign():
    # BHF-like: a penny stock in 2010, then the member listing from mid-2011.
    old = _prices("bhf", _span("2010-01-04", "2010-12-31"))
    new = _prices("bhf", _span("2011-06-01", "2012-12-31"))
    rets = _rets([old, new])
    seg = listing_segments(rets, _membership("BHF", "2011-08-01", "2012-12-31"))
    assert list(seg.columns) == [
        "ticker",
        "ticker_raw",
        "segment_id",
        "start",
        "end",
        "n_rows",
        "overlaps_membership",
        "foreign",
    ]
    assert seg["overlaps_membership"].tolist() == [False, True]
    assert seg["foreign"].tolist() == [True, False]
    assert seg["n_rows"].tolist() == [len(old), len(new)]
    assert seg["start"].iloc[1] == pd.Timestamp("2011-06-01")
    mask = foreign_rows(rets, seg)
    assert mask.sum() == len(old) and mask.index.equals(rets.index)


def test_non_member_segments_are_never_foreign():
    old = _prices("XYZ", _span("2010-01-04", "2010-12-31"))
    new = _prices("XYZ", _span("2011-06-01", "2012-12-31"))
    seg = listing_segments(_rets([old, new]), _membership("OTHER", "2010-01-04", "2012-12-31"))
    assert not seg["foreign"].any() and not seg["overlaps_membership"].any()


def test_later_non_member_segment_is_not_foreign():
    # Member first, then a later unrelated listing: nothing later overlaps, so not foreign.
    old = _prices("AAA", _span("2010-01-04", "2010-12-31"))
    new = _prices("AAA", _span("2011-06-01", "2012-12-31"))
    seg = listing_segments(_rets([old, new]), _membership("AAA", "2010-01-04", "2010-12-31"))
    assert seg["overlaps_membership"].tolist() == [True, False]
    assert not seg["foreign"].any()


# --------------------------------------------------------------------------- loaders


@pytest.fixture
def settings(tmp_path):
    s = _settings(tmp_path)
    _write_constituents(s, [("2011-08-01", "BHF,AAA")])
    d = s.paths.processed / "prices"
    d.mkdir(parents=True, exist_ok=True)
    old = _prices("BHF", _span("2010-01-04", "2010-12-31"))
    new = _prices("BHF", _span("2011-06-01", "2011-12-30"))
    pd.concat([old, new], ignore_index=True).to_parquet(d / "BHF.parquet", index=False)
    return s


def test_load_returns_drops_foreign_segments_by_default(settings):
    guard = guard_from_settings(settings)
    r = load_returns(["BHF"], settings, guard, truncate=True)
    assert r["date"].min() == pd.Timestamp("2011-06-01")
    assert (r["segment_id"] == 1).all()
    assert not r["ret_cc_valid"].iloc[0]


def test_load_returns_can_keep_foreign_segments(settings):
    guard = guard_from_settings(settings)
    r = load_returns(["BHF"], settings, guard, truncate=True, exclude_foreign_segments=False)
    assert r["date"].min() == pd.Timestamp("2010-01-04")
    assert set(r["segment_id"]) == {0, 1}


# --------------------------------------------------------------------------- CLI


def test_listing_segments_command(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    from .test_loaders import _cli_repo, _coverage_frame

    root = _cli_repo(tmp_path, monkeypatch)
    (root / "results").mkdir()
    _coverage_frame(["AAA"]).to_parquet(root / "results" / "coverage.parquet")
    sp = root / "data" / "raw" / "sp500"
    sp.mkdir(parents=True)
    (sp / "S&P 500 Historical Components & Changes (Updated).csv").write_text(
        'date,tickers\n2021-12-29,"AAA"\n', encoding="utf-8"
    )
    prices = root / "data" / "processed" / "prices"
    old = _prices("AAA", _span("2010-01-04", "2010-12-31"))
    new = pd.read_parquet(prices / "AAA.parquet")
    pd.concat([old, new], ignore_index=True).to_parquet(prices / "AAA.parquet", index=False)
    result = CliRunner().invoke(app, ["data", "listing-segments"])
    assert result.exit_code == 0, result.output
    seg = pd.read_csv(root / "results" / "listing_segments.csv")
    assert seg["ticker"].tolist() == ["AAA", "AAA"]  # BBB is neither a member nor FAANG
    assert seg["foreign"].tolist() == [True, False]
    assert seg["n_rows"].tolist() == [len(old), 4]  # the holdout row is truncated
    assert seg["start"].tolist() == ["2010-01-04", "2021-12-28"]
    assert (root / "results" / "listing_segments.csv.meta.json").is_file()
    assert "foreign_segments=1" in result.output


def test_dev_returns_do_not_change_when_the_holdout_is_unlocked(tmp_path):
    """A file whose member segment starts before the holdout cut but whose membership begins
    in the holdout: the earlier unrelated listing is foreign whether or not the holdout rows
    are loaded, so development returns are the same locked and unlocked."""
    from nsa.config import config_hash

    s = _settings(tmp_path)
    _write_constituents(s, [("2000-01-03", "ZZZZ"), ("2022-03-01", "NEWCO")])
    d = s.paths.processed / "prices"
    d.mkdir(parents=True, exist_ok=True)
    later = trading_sessions(date(2021, 6, 1), date(2022, 6, 30))
    old = _prices("NEWCO", _span("2010-01-04", "2010-12-31"))
    new = _prices("NEWCO", later)
    pd.concat([old, new], ignore_index=True).to_parquet(d / "NEWCO.parquet", index=False)

    locked = load_returns(["NEWCO"], s, guard_from_settings(s), truncate=True)
    guard = guard_from_settings(s)
    guard.unlock("test", config_hash(s))
    unlocked = load_returns(["NEWCO"], s, guard)
    dev = unlocked[unlocked["date"] < pd.Timestamp("2022-01-01")].reset_index(drop=True)
    assert locked["date"].min() == pd.Timestamp("2021-06-01")  # the 2010 listing is foreign
    pd.testing.assert_frame_equal(locked.reset_index(drop=True), dev)


def test_open_ended_segment_counts_membership_after_the_cut():
    rets = _rets(
        [
            _prices("AAA", _span("2010-01-04", "2010-12-31")),
            _prices("AAA", _span("2013-06-03", "2013-12-31")),
        ]
    )
    later = trading_sessions(date(2014, 3, 3), date(2014, 6, 30))  # after the loaded rows
    members = pd.DataFrame({"session": later, "ticker": "AAA"})
    assert not listing_segments(rets, members)["foreign"].any()
    seg = listing_segments(rets, members, open_after=pd.Timestamp("2013-12-31"))
    assert seg["overlaps_membership"].tolist() == [False, True]
    assert seg["foreign"].tolist() == [True, False]
