import json
from datetime import time

import numpy as np
import pandas as pd
import pytest

from nsa.data.calendar import trading_sessions
from nsa.data.prices import daily_returns, sessions_covering
from nsa.data.tz_audit import (
    MOVE_PATTERN,
    SHARES_TRADING_PATTERN,
    date_only_reaction,
    hour_histogram,
    reaction_test,
    time_precision_table,
    wilson_interval,
)

CANDIDATES = ["UTC", "America/New_York"]


def _rets(prices: pd.DataFrame) -> pd.DataFrame:
    return daily_returns(prices, sessions_covering(prices))


def test_time_precision_table_counts_date_only_rows():
    news = pd.DataFrame(
        {
            "ts_source": pd.to_datetime(
                ["2015-01-05", "2015-01-06", "2015-01-06 10:30", "2016-02-01", "2016-02-02 09:00"],
                format="mixed",
            ),
            "source_file": ["a.csv", "a.csv", "a.csv", "a.csv", "b.csv"],
        }
    )
    out = time_precision_table(news).set_index(["source_file", "year"])
    assert out.loc[("a.csv", 2015), "n"] == 3
    assert out.loc[("a.csv", 2015), "n_date_only"] == 2
    assert out.loc[("a.csv", 2015), "frac_date_only"] == pytest.approx(2 / 3)
    assert out.loc[("a.csv", 2016), "frac_date_only"] == 1.0
    assert out.loc[("b.csv", 2016), "frac_date_only"] == 0.0
    assert out["n"].sum() == len(news)


def test_hour_histogram_sums_to_rows_with_time_and_ignores_date_only():
    news = pd.DataFrame(
        {
            "ts_source": pd.to_datetime(
                [
                    "2015-01-05 10:00",
                    "2015-01-05 10:30",
                    "2015-01-06 23:59",
                    "2015-01-06",
                    "2015-01-07",
                ],
                format="mixed",
            ),
            "publisher": ["x", "x", None, "x", None],
        }
    )
    out = hour_histogram(news)
    assert list(out.index) == list(range(24))
    assert out.to_numpy().sum() == 3
    assert out.loc[10, "x"] == 2
    assert out.loc[23, "<null>"] == 1


def _synthetic(true_tz: str, published_naive_hour: int, target_offset: int):
    """News whose naive hour is ``published_naive_hour``; the sign-matching return sits
    ``target_offset`` sessions after the news day, other sessions are random noise."""
    rng = np.random.default_rng(7)
    sessions = trading_sessions(
        pd.Timestamp("2020-01-02").date(), pd.Timestamp("2020-06-30").date()
    )
    n_t = 150
    rows, price_frames = [], []
    for i in range(n_t):
        tk = f"T{i}"
        ret = rng.choice([-0.02, 0.02], size=len(sessions))
        k = int(rng.integers(5, len(sessions) - 5))
        higher = bool(rng.integers(0, 2))
        ret[k + target_offset] = 0.02 if higher else -0.02
        adj = 100 * np.exp(np.cumsum(ret))
        price_frames.append(
            pd.DataFrame(
                {"date": sessions, "ticker_raw": tk, "open": adj, "close": adj, "adj_close": adj}
            )
        )
        day = sessions[k] + pd.Timedelta(hours=published_naive_hour)
        title = f"{tk} shares are trading {'higher' if higher else 'lower'} on news"
        rows.append((day, tk, title))
    news = pd.DataFrame(rows, columns=["ts_source", "ticker_raw", "title"])
    noise = pd.DataFrame(
        {
            "ts_source": pd.to_datetime(["2020-03-03 11:00"]),
            "ticker_raw": ["T0"],
            "title": ["T0 announces dividend"],
        }
    )
    return pd.concat([news, noise], ignore_index=True), pd.concat(price_frames), true_tz


def _hits(result: pd.DataFrame, tz: str, col: str) -> float:
    return float(result.set_index("tz").loc[tz, col])


def test_reaction_test_prefers_new_york_when_stamps_are_really_et():
    # Published 16:00 ET (after the 15:30 cutoff -> next session), stored as naive 16:00.
    news, prices, _ = _synthetic("America/New_York", 16, target_offset=1)
    res = reaction_test(news, _rets(prices), CANDIDATES)
    assert _hits(res, "America/New_York", "hit_rate_same") > 0.95
    assert _hits(res, "UTC", "hit_rate_same") < 0.7
    assert res.set_index("tz").loc["UTC", "n"] == 150


def test_reaction_test_prefers_utc_when_stamps_are_really_utc():
    # Published 15:00 ET = 19:00/20:00 UTC, stored as naive UTC; same-session return matches.
    news, prices, _ = _synthetic("UTC", 19, target_offset=0)
    res = reaction_test(news, _rets(prices), CANDIDATES)
    assert _hits(res, "UTC", "hit_rate_same") > 0.95
    assert _hits(res, "America/New_York", "hit_rate_same") < 0.7
    # the wrong tz pushes the headline one session forward, so the match shows up in prev
    assert _hits(res, "America/New_York", "hit_rate_prev") > 0.95


def test_reaction_test_ignores_date_only_rows():
    news, prices, _ = _synthetic("UTC", 19, target_offset=0)
    news["ts_source"] = news["ts_source"].dt.normalize()
    res = reaction_test(news, _rets(prices), CANDIDATES)
    assert (res["n"] == 0).all()
    assert res["hit_rate_same"].isna().all()


def test_reaction_test_custom_cutoff_accepted():
    news, prices, _ = _synthetic("UTC", 19, target_offset=0)
    res = reaction_test(news, _rets(prices), ["UTC"], cutoff=time(15, 30))
    assert list(res["tz"]) == ["UTC"]


def test_reaction_test_accounting_and_dedup():
    news, prices, _ = _synthetic("UTC", 19, target_offset=0)
    dup = news.iloc[[0]].copy()
    ghost = news.iloc[[1]].copy()
    ghost["ticker_raw"] = "NOPE"
    news = pd.concat([news, dup, ghost], ignore_index=True)
    res = reaction_test(news, _rets(prices), ["UTC"]).iloc[0]
    assert res["n_candidates"] == 152
    assert res["n_tickers_absent"] == 1
    assert res["n_assigned"] == 152
    assert res["n_dedup"] == 152 - 1  # the exact duplicate row collapses
    assert res["n_unmatched"] == 1  # NOPE has no price row
    assert res["n"] == 150
    assert res["n"] + res["n_unmatched"] + res["n_zero_or_nan_ret"] == res["n_dedup"]


def test_hour_histogram_normalizes_publisher_whitespace():
    news = pd.DataFrame(
        {
            "ts_source": pd.to_datetime(["2015-01-05 10:00", "2015-01-05 11:00"]),
            "publisher": ["Seeking  Alpha", " Seeking Alpha "],
        }
    )
    out = hour_histogram(news)
    assert list(out.columns) == ["Seeking Alpha"]
    assert out.to_numpy().sum() == 2


def test_reaction_test_joins_lowercase_price_stems_with_uppercase_news_tickers():
    news, prices, _ = _synthetic("America/New_York", 16, target_offset=1)
    prices = prices.assign(ticker_raw=prices["ticker_raw"].str.lower())  # file stems are lower-case
    res = reaction_test(news, _rets(prices), ["America/New_York"]).iloc[0]
    assert res["n_tickers_absent"] == 0
    assert res["hit_rate_same"] > 0.95


def test_reaction_test_treats_invalid_returns_as_missing():
    news, prices, _ = _synthetic("UTC", 19, target_offset=0)
    rets = _rets(prices)
    full = reaction_test(news, rets, ["UTC"]).iloc[0]
    rets["ret_cc_valid"] = False  # e.g. join days, vendor splices, jump flags
    none = reaction_test(news, rets, ["UTC"]).iloc[0]
    assert full["n"] == 150
    assert none["n"] == 0 and none["n_zero_or_nan_ret"] == full["n_dedup"] - full["n_unmatched"]


def test_tz_audit_command_writes_artifacts_with_meta(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    from .test_loaders import _cli_repo

    root = _cli_repo(tmp_path, monkeypatch)
    sp = root / "data" / "raw" / "sp500"
    sp.mkdir(parents=True)
    (sp / "S&P 500 Historical Components & Changes (Updated).csv").write_text(
        'date,tickers\n2021-12-01,"AAA,BBB"\n', encoding="utf-8"
    )
    (root / "results").mkdir()
    (root / "results" / "jump_flags.csv").write_text("ticker,date\n", encoding="utf-8")
    part = root / "data" / "processed" / "news" / "year=2021"
    part.mkdir(parents=True)
    pd.DataFrame(
        {
            "ts_source": pd.to_datetime(["2021-12-29 15:30:00", "2021-12-30 00:00:00"]),
            "ticker_raw": ["AAA", "BBB"],
            "title": ["t1", "t2"],
            "headline_hash": ["h1", "h2"],
            "publisher": ["Pub", "Pub"],
            "source_file": ["All_external.csv", "All_external.csv"],
        }
    ).to_parquet(part / "p.parquet", index=False)
    result = CliRunner().invoke(app, ["data", "tz-audit"])
    assert result.exit_code == 0, result.output
    out = root / "results" / "tz_audit"
    names = [
        "time_precision",
        "hour_histogram",
        "hour_histogram_by_publisher",
        "reaction_test",
        "date_only_reaction",
    ]
    for name in names:
        meta = json.loads((out / f"{name}.csv.meta.json").read_text(encoding="utf-8"))
        assert {"commit", "config_hash"} <= set(meta)
    hours = pd.read_csv(out / "hour_histogram.csv").set_index("hour")
    assert hours["All_external.csv"].sum() == 1
    by_pub = pd.read_csv(out / "hour_histogram_by_publisher.csv").set_index("hour")
    assert by_pub["Pub"].sum() == 1


def _date_only_synthetic(target_offset: int, word_up: str = "soars", word_down: str = "tumbles"):
    """Date-only headlines dated session k whose sign-matching return sits ``target_offset``
    sessions after k; every other session is random noise."""
    rng = np.random.default_rng(11)
    sessions = trading_sessions(
        pd.Timestamp("2019-06-03").date(), pd.Timestamp("2020-06-30").date()
    )
    rows, price_frames = [], []
    for i in range(200):
        tk = f"T{i}"
        ret = rng.choice([-0.02, 0.02], size=len(sessions))
        k = int(rng.integers(5, len(sessions) - 5))
        higher = bool(rng.integers(0, 2))
        ret[k + target_offset] = 0.02 if higher else -0.02
        adj = 100 * np.exp(np.cumsum(ret))
        price_frames.append(
            pd.DataFrame(
                {"date": sessions, "ticker_raw": tk, "open": adj, "close": adj, "adj_close": adj}
            )
        )
        title = f"{tk} {word_up if higher else word_down} after results"
        rows.append((sessions[k], tk, title, f"h{i}", "nasdaq_exteral_data.csv"))
    cols = ["ts_source", "ticker_raw", "title", "headline_hash", "source_file"]
    return pd.DataFrame(rows, columns=cols), _rets(pd.concat(price_frames)), sessions


def _row(res: pd.DataFrame, period: str = "all") -> pd.Series:
    return res.set_index(["source_file", "period"]).loc[("nasdaq_exteral_data.csv", period)]


def test_date_only_reaction_peaks_at_d_when_date_is_publication_day():
    news, rets, sessions = _date_only_synthetic(target_offset=0)
    r = _row(date_only_reaction(news, rets, sessions, MOVE_PATTERN))
    assert r["n_d"] == 200
    assert r["hit_d"] > 0.95
    assert r["hit_dm1"] < 0.7 and r["hit_dp1"] < 0.7
    assert r["lo_d"] > r["hi_dp1"]  # the D and D+1 intervals are separated


def test_date_only_reaction_peaks_at_d_plus_1_when_date_is_one_day_early():
    news, rets, sessions = _date_only_synthetic(target_offset=1)
    r = _row(date_only_reaction(news, rets, sessions, MOVE_PATTERN))
    assert r["hit_dp1"] > 0.95
    assert r["hit_d"] < 0.7 and r["hit_dm1"] < 0.7


def test_date_only_reaction_shares_trading_pattern_and_timed_rows_ignored():
    news, rets, sessions = _date_only_synthetic(0, "higher", "lower")
    news["title"] = news["title"].str.replace(r"T\d+ ", "X shares are trading ", regex=True)
    timed = news.iloc[:10].assign(ts_source=news["ts_source"].iloc[:10] + pd.Timedelta(hours=10))
    res = date_only_reaction(pd.concat([news, timed]), rets, sessions, SHARES_TRADING_PATTERN)
    r = _row(res)
    assert r["n_candidates"] == 200
    assert r["hit_d"] > 0.95


def test_date_only_reaction_drops_ambiguous_titles_non_sessions_and_duplicates():
    news, rets, sessions = _date_only_synthetic(target_offset=0)
    amb = news.iloc[[0]].assign(title="T0 soars while peers tumble and rival tumbles")
    weekend = news.iloc[[1]].assign(ts_source=pd.Timestamp("2020-02-01"))  # a Saturday
    dup = news.iloc[[2]]
    noise = news.iloc[[3]].assign(title="T3 announces dividend")
    res = date_only_reaction(
        pd.concat([news, amb, weekend, dup, noise]), rets, sessions, MOVE_PATTERN
    )
    r = _row(res)
    assert r["n_candidates"] == 203
    assert r["n_ambiguous"] == 1
    assert r["n_not_session"] == 1
    assert r["n_dedup"] == 200
    assert r["n_d"] == 200


def test_date_only_reaction_splits_periods_and_reports_wilson_ci():
    news, rets, sessions = _date_only_synthetic(target_offset=0)
    res = date_only_reaction(news, rets, sessions, MOVE_PATTERN)
    periods = set(res["period"])
    assert periods == {"2009-2019", "2020", "all"}
    by = res.set_index("period")
    assert by.loc["2009-2019", "n_d"] + by.loc["2020", "n_d"] == by.loc["all", "n_d"]
    r = _row(res)
    assert r["lo_d"] <= r["hit_d"] <= r["hi_d"]
    assert 0 <= r["lo_dm1"] < r["hit_dm1"] < r["hi_dm1"] <= 1


def test_wilson_interval_matches_known_value():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)
    assert all(np.isnan(wilson_interval(0, 0)))


def test_date_only_reaction_treats_invalid_returns_as_missing():
    news, rets, sessions = _date_only_synthetic(target_offset=0)
    rets["ret_cc_valid"] = False
    r = _row(date_only_reaction(news, rets, sessions, MOVE_PATTERN))
    assert r["n_d"] == 0 and np.isnan(r["hit_d"])
