"""Daily sentiment panel (synthetic rows and scores; no processed data, no returns)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nsa.config import load_settings
from nsa.data.calendar import trading_sessions
from nsa.data.universe import TickerMap
from nsa.features import sentiment
from nsa.text.repeats import key_news
from nsa.validation.holdout import HoldoutGuard

ALL_EXT = "All_external.csv"
NASDAQ = "nasdaq_exteral_data.csv"
SESSIONS = trading_sessions(date(2015, 3, 1), date(2015, 3, 31))


@pytest.fixture
def tmap(tmp_path) -> TickerMap:
    path = tmp_path / "map.yaml"
    path.write_text("renames:\n  - {from: FB, to: META, since: 2022-06-09}\n", encoding="utf-8")
    return TickerMap.from_yaml(path)


def _series(values: list[float], ticker: str = "AAA", method: str = "lm") -> pd.DataFrame:
    """One ticker's daily mean_score on consecutive business days."""
    sessions = pd.bdate_range("2015-01-05", periods=len(values))
    return pd.DataFrame(
        {"session": sessions, "ticker": ticker, "method": method, "mean_score": values}
    )


def _rows(records: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """(headline_hash, ticker, session, source_file) rows."""
    df = pd.DataFrame(records, columns=["headline_hash", "ticker", "session", "source_file"])
    df["session"] = pd.to_datetime(df["session"])
    return df


NOBODY = pd.DataFrame(
    {"session": pd.Series(dtype="datetime64[ns]"), "ticker": pd.Series(dtype=str)}
)


def _panel(rows: pd.DataFrame, scores: pd.DataFrame, **kw):
    """daily_panel with no member rows (is_member False everywhere)."""
    return sentiment.daily_panel(rows, scores, members=NOBODY, **kw)


def _scores(mapping: dict[str, float], method: str = "lm") -> pd.DataFrame:
    return pd.DataFrame(
        {"headline_hash": list(mapping), "method": method, "score": list(mapping.values())}
    )


# --------------------------------------------------------------------------------------------
# abn_score
# --------------------------------------------------------------------------------------------


@settings(max_examples=150, deadline=None)
@given(
    values=st.lists(
        st.floats(-1, 1, allow_nan=False, allow_infinity=False), min_size=12, max_size=90
    ),
    data=st.data(),
)
def test_abn_uses_only_past(values, data):
    base = _series(values)
    t = data.draw(st.integers(0, len(values) - 1), label="t")
    new_tail = data.draw(
        st.lists(
            st.floats(-1, 1, allow_nan=False, allow_infinity=False),
            min_size=len(values) - t,
            max_size=len(values) - t,
        ),
        label="new values for sessions >= t",
    )
    drop_after = data.draw(st.booleans(), label="drop some sessions > t")
    perturbed = base.copy()
    perturbed.loc[t:, "mean_score"] = new_tail  # only rows with session >= t change
    if drop_after:
        perturbed = perturbed.drop(index=perturbed.index[t + 1 :: 2])
    a = sentiment.abnormal_score(base)
    b = sentiment.abnormal_score(perturbed)
    t_session = base["session"].iloc[t]

    def at(frame, mask_fn, col):
        return frame.loc[mask_fn(frame["session"]), col].to_numpy()

    # The baseline of session t (and everything before t) uses only sessions < t.
    for col in ("abn_mu", "abn_sd", "abn_n"):
        np.testing.assert_array_equal(
            at(a, lambda s: s <= t_session, col), at(b, lambda s: s <= t_session, col)
        )
    np.testing.assert_array_equal(
        at(a, lambda s: s < t_session, "abn_score"), at(b, lambda s: s < t_session, "abn_score")
    )
    # With session t itself untouched, its abn_score cannot change either.
    keep_t = perturbed.copy()
    keep_t.loc[t, "mean_score"] = base.loc[t, "mean_score"]
    c = sentiment.abnormal_score(keep_t)
    np.testing.assert_array_equal(
        at(a, lambda s: s <= t_session, "abn_score"),
        at(c, lambda s: s <= t_session, "abn_score"),
    )


def test_abn_formula_window_and_ddof():
    rng = np.random.default_rng(0)
    values = rng.normal(size=80).tolist()
    out = sentiment.abnormal_score(_series(values))
    i = 75
    past = np.array(values[i - 60 : i])
    expected = (values[i] - past.mean()) / past.std(ddof=1)
    assert out["abn_score"].iloc[i] == pytest.approx(expected, rel=1e-9)
    assert out["abn_n"].iloc[i] == 60


def test_min_history_nan():
    values = [0.1 * ((-1) ** i) * (i % 4 + 1) for i in range(15)]
    out = sentiment.abnormal_score(_series(values))
    # Session i has i earlier news sessions: NaN below 10, a value from the 11th session on.
    assert out["abn_score"].iloc[:10].isna().all()
    assert out["abn_score"].iloc[10:].notna().all()
    assert out["abn_n"].iloc[10] == 10


def test_abn_std_zero_is_nan():
    out = sentiment.abnormal_score(_series([0.0] * 12 + [1.0, 0.5]))
    assert out["abn_score"].iloc[10:13].isna().all()  # flat history: sd == 0
    assert bool(out["abn_sd_zero"].iloc[12])
    assert np.isfinite(out["abn_score"].iloc[13])  # history now includes the 1.0


def test_abn_is_per_ticker_and_method():
    a = _series([0.1 * i for i in range(20)], "AAA")
    b = _series([5.0] * 20, "BBB")
    c = _series([0.2 * (i % 3) for i in range(20)], "AAA", method="finbert")
    both = sentiment.abnormal_score(pd.concat([b, a, c], ignore_index=True))
    alone = sentiment.abnormal_score(a)
    got = both[(both["ticker"] == "AAA") & (both["method"] == "lm")]
    np.testing.assert_array_equal(got["abn_score"].to_numpy(), alone["abn_score"].to_numpy())


# --------------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------------


def test_tfg_polarity_formula():
    pos = pd.Series([3, 0, 0, 2, 5])
    neg = pd.Series([1, 2, 0, 2, 0])
    out = sentiment.tfg_polarity(pos, neg)
    assert out.iloc[0] == pytest.approx(0.5)
    assert out.iloc[1] == -1.0
    assert np.isnan(out.iloc[2])  # no signed headline: NaN, never 0
    assert out.iloc[3] == 0.0
    assert out.iloc[4] == 1.0


def test_panel_aggregates_and_counts_duplicates_once():
    rows = _rows(
        [
            ("h1", "AAA", "2015-03-02", ALL_EXT),
            ("h1", "AAA", "2015-03-02", NASDAQ),  # same headline from the other source
            ("h1", "AAA", "2015-03-02", ALL_EXT),  # same raw row twice
            ("h2", "AAA", "2015-03-02", NASDAQ),
            ("h3", "AAA", "2015-03-02", ALL_EXT),
            ("h4", "AAA", "2015-03-02", ALL_EXT),
            ("h1", "BBB", "2015-03-02", ALL_EXT),
        ]
    )
    scores = _scores({"h1": 0.5, "h2": -1.0, "h3": 0.0, "h4": 1.0})
    panel, stats = _panel(rows, scores)
    assert stats["duplicates_dropped"] == 2
    # No lm_headline / finbert scores at all: every deduplicated row (5) is missing there.
    assert stats["missing_scores"] == {"lm": 0, "lm_headline": 5, "finbert": 5}
    row = panel.set_index("ticker").loc["AAA"]
    assert row["n_headlines"] == 4
    assert row["sum_score"] == pytest.approx(0.5)
    assert row["mean_score"] == pytest.approx(0.125)
    assert row["frac_pos"] == pytest.approx(0.5)
    assert row["frac_neg"] == pytest.approx(0.25)
    assert row["polarity_tfg"] == pytest.approx((2 - 1) / 3)
    assert list(panel.columns) == sentiment.PANEL_COLUMNS


def test_panel_long_by_method_and_missing_scores():
    rows = _rows([("h1", "AAA", "2015-03-02", ALL_EXT), ("hx", "AAA", "2015-03-02", ALL_EXT)])
    scores = pd.concat([_scores({"h1": 1.0}), _scores({"h1": -0.3}, "finbert")])
    panel, stats = _panel(rows, scores)
    assert sorted(panel["method"]) == ["finbert", "lm"]
    assert stats["missing_scores"] == {"lm": 1, "lm_headline": 2, "finbert": 1}
    assert (panel["n_headlines"] == 1).all()


def test_missing_scores_counted_per_method():
    rows = _rows([("h1", "AAA", "2015-03-02", ALL_EXT), ("h2", "AAA", "2015-03-02", ALL_EXT)])
    # h2 has an LM score but no FinBERT score: visible in the finbert count only.
    scores = pd.concat([_scores({"h1": 1.0, "h2": 0.0}), _scores({"h1": -0.3}, "finbert")])
    panel, stats = _panel(rows, scores)
    assert stats["missing_scores"] == {"lm": 0, "lm_headline": 2, "finbert": 1}
    assert panel.set_index("method")["n_headlines"].to_dict() == {"finbert": 1, "lm": 2}


def test_by_source_panel_keeps_sources_apart():
    rows = _rows(
        [
            ("h1", "AAA", "2015-03-02", ALL_EXT),
            ("h1", "AAA", "2015-03-02", NASDAQ),
            ("h2", "AAA", "2015-03-02", NASDAQ),
        ]
    )
    panel, stats = _panel(rows, _scores({"h1": 1.0, "h2": -1.0}), by_source=True)
    assert stats["duplicates_dropped"] == 0
    got = panel.set_index("source_file")["n_headlines"].to_dict()
    assert got == {ALL_EXT: 1, NASDAQ: 2}
    assert list(panel.columns) == ["source_file", *sentiment.PANEL_COLUMNS]


def test_session_is_next_after_stamp(tmap):
    settings_ = load_settings()
    news = pd.DataFrame(
        {
            # Thursday, Friday (with a time: still date-only), Saturday.
            "ts_source": pd.to_datetime(
                ["2015-03-05", "2015-03-06 10:30", "2015-03-07"], format="ISO8601"
            ),
            "ticker_raw": ["AAA", "AAA", "AAA"],
            "headline_hash": ["h1", "h2", "h3"],
            "source_file": [ALL_EXT, NASDAQ, ALL_EXT],
        }
    )
    keyed = key_news(news, settings_, SESSIONS, tmap)
    panel, _ = _panel(
        keyed[["headline_hash", "ticker", "session", "source_file"]],
        _scores({"h1": 1.0, "h2": 0.0, "h3": -1.0}),
    )
    got = panel.set_index("session")["n_headlines"].to_dict()
    # Thu 03-05 -> Fri 03-06; Fri 03-06 and Sat 03-07 -> Mon 03-09 (strictly after the stamp).
    assert got == {pd.Timestamp("2015-03-06"): 1, pd.Timestamp("2015-03-09"): 2}


def test_shift_nasdaq_dateonly(tmap):
    settings_ = load_settings()
    sessions = trading_sessions(date(2015, 3, 1), date(2020, 3, 31))
    news = pd.DataFrame(
        {
            "ts_source": pd.to_datetime(
                ["2015-03-05", "2015-03-05", "2015-03-05 14:00", "2020-03-05", "2019-12-30"],
                format="ISO8601",
            ),
            "ticker_raw": ["AAA"] * 5,
            "headline_hash": ["n", "a", "timed", "n2020", "nye"],
            "source_file": [NASDAQ, ALL_EXT, NASDAQ, NASDAQ, NASDAQ],
        }
    )
    keyed = key_news(news, settings_, sessions, tmap)
    shifted, n_shifted = sentiment.shift_nasdaq_dateonly(keyed, settings_, sessions, tmap)
    got = dict(zip(shifted["headline_hash"], shifted["session"], strict=True))
    assert got["n"] == pd.Timestamp("2015-03-09")  # Thu + 1 day = Fri -> Mon
    assert got["a"] == pd.Timestamp("2015-03-06")  # All_external untouched
    assert got["timed"] == pd.Timestamp("2015-03-06")  # stamp with a time untouched
    assert got["n2020"] == pd.Timestamp("2020-03-06")  # outside 2009-2019 untouched
    assert got["nye"] == pd.Timestamp("2020-01-02")  # Mon 12-30 + 1 = Tue 12-31 -> Thu 01-02
    assert n_shifted == 2
    assert shifted["ts_source"].equals(keyed["ts_source"])


def _guard(tmp_path, start: date) -> HoldoutGuard:
    return HoldoutGuard(start, tmp_path / "holdout_log.json")


def test_summary_has_no_return_columns(tmp_path):
    rows = _rows(
        [("h1", "AAA", "2015-03-02", ALL_EXT), ("h2", "AAA", "2016-03-02", ALL_EXT)]
        + [("h3", "BBB", "2016-03-02", ALL_EXT)]
    )
    panel, _ = _panel(rows, _scores({"h1": 1.0, "h2": -1.0, "h3": 0.5}))
    summary = sentiment.summary_table(panel, _guard(tmp_path, date(2022, 1, 1)))
    assert list(summary.columns) == [
        "method",
        "year",
        "n_ticker_sessions",
        "mean_headlines",
        "share_abn_nan",
        "mean_of_mean_score",
        "sd_of_mean_score",
    ]
    assert not any("ret" in c for c in summary.columns)
    y2016 = summary.set_index("year").loc[2016]
    assert y2016["n_ticker_sessions"] == 2 and y2016["share_abn_nan"] == 1.0


def test_summary_covers_development_sessions_only(tmp_path):
    rows = _rows(
        [("h1", "AAA", "2015-03-02", ALL_EXT), ("h2", "AAA", "2016-03-02", ALL_EXT)]
        + [("h3", "AAA", "2016-12-30", ALL_EXT)]
    )
    panel, _ = _panel(rows, _scores({"h1": 1.0, "h2": -1.0, "h3": 0.5}))
    summary = sentiment.summary_table(panel, _guard(tmp_path, date(2016, 1, 1)))
    assert summary["year"].tolist() == [2015]
    assert summary["n_ticker_sessions"].tolist() == [1]


def test_build_sentiment_reads_no_prices_or_returns(tmp_path, monkeypatch):
    from nsa.data import loaders

    def forbidden(*args, **kwargs):
        raise AssertionError("build_sentiment must not read prices or returns")

    for name in ("load_prices", "load_returns", "segment_table"):
        monkeypatch.setattr(loaders, name, forbidden)
    rows = _rows([("h1", "AAA", "2015-03-02", ALL_EXT), ("h2", "AAA", "2022-03-02", NASDAQ)])
    segs = _segments([("AAA", 0, "2010-01-04", "2021-12-31", False)])
    s = _build_env(tmp_path, monkeypatch, rows, NOBODY, segs, _scores({"h1": 1.0, "h2": -1.0}))
    report = sentiment.build_sentiment(s, variant_counts=False, log=lambda m: None)
    assert report["canonical"]["n_rows"] == {"lm": 2}
    assert report["canonical"]["missing_scores"] == {"lm": 0, "lm_headline": 2, "finbert": 2}
    assert report["foreign_segments"]["rows_dropped"] == 0
    summary = pd.read_csv(tmp_path / "results" / "sentiment_panel_summary.csv")
    assert summary["year"].tolist() == [2015]  # the 2022 (holdout) session is left out


def test_extra_hashes_for_variant():
    rows = _rows(
        [
            ("h1", "AAA", "2015-03-02", ALL_EXT),
            ("h9", "AAA", "2015-03-02", ALL_EXT),
            ("h9", "BBB", "2015-03-02", ALL_EXT),
            ("h8", "BBB", "2015-03-02", ALL_EXT),
        ]
    )
    out = sentiment.extra_hashes(rows, cached={"h1", "h2"}, rate=50.0)
    assert out == {"n_hashes": 3, "n_extra": 2, "finbert_hours_at_rate": 2 / 50 / 3600}


# --------------------------------------------------------------------------------------------
# Membership flags and foreign listing segments (ticker reuse)
# --------------------------------------------------------------------------------------------


def _members(records: list[tuple[str, str]]) -> pd.DataFrame:
    """(session, ticker) member rows."""
    df = pd.DataFrame(records, columns=["session", "ticker"])
    return df.assign(session=pd.to_datetime(df["session"]).astype("datetime64[ns]"))


def _segments(records: list[tuple[str, int, str, str, bool]]) -> pd.DataFrame:
    """(ticker, segment_id, start, end, foreign) rows of one file per ticker."""
    df = pd.DataFrame(records, columns=["ticker", "segment_id", "start", "end", "foreign"])
    return df.assign(
        ticker_raw=df["ticker"],
        start=pd.to_datetime(df["start"]),
        end=pd.to_datetime(df["end"]),
    )


def test_membership_flags():
    panel = pd.DataFrame(
        {
            "session": pd.to_datetime(["2015-03-02", "2015-03-03", "2015-03-02"]),
            "ticker": ["AAA", "AAA", "META"],
        }
    )
    out = sentiment.add_membership(panel, _members([("2015-03-02", "AAA")]))
    assert out["is_member"].tolist() == [True, False, False]
    assert out["is_faang"].tolist() == [False, False, True]
    assert out["is_member"].dtype == bool and out["is_faang"].dtype == bool


def test_drop_foreign_segments_counts_rows_and_tickers():
    rows = _rows(
        [
            ("h1", "BHF", "2012-05-01", ALL_EXT),  # inside the foreign run
            ("h2", "BHF", "2013-02-01", NASDAQ),  # in a gap between two foreign segments
            ("h3", "BHF", "2017-08-01", ALL_EXT),  # member listing
            ("h4", "AAA", "2012-05-01", ALL_EXT),
        ]
    )
    segs = _segments(
        [
            ("BHF", 0, "2010-01-04", "2012-12-31", True),
            ("BHF", 1, "2013-03-01", "2015-07-28", True),
            ("BHF", 2, "2017-07-17", "2021-12-31", False),
            ("AAA", 0, "2010-01-04", "2021-12-31", False),
        ]
    )
    kept, stats = sentiment.drop_foreign_segments(rows, segs)
    assert kept["headline_hash"].tolist() == ["h3", "h4"]
    assert stats["rows_dropped"] == 2
    assert stats["by_ticker"] == {"BHF": 2}
    assert stats["spans"] == [{"ticker": "BHF", "start": "2010-01-04", "end": "2015-07-28"}]


def _build_env(tmp_path, monkeypatch, rows, members, segments, scores):
    from nsa.data import loaders
    from nsa.text import scoring

    base = load_settings()
    paths = base.paths.model_copy(
        update={
            "root": tmp_path,
            "interim": tmp_path / "data" / "interim",
            "processed": tmp_path / "data" / "processed",
            "results": tmp_path / "results",
        }
    )
    settings_ = base.model_copy(update={"paths": paths})
    (tmp_path / "configs").mkdir(exist_ok=True)
    (tmp_path / "configs" / "ticker_map.yaml").write_text(
        "renames:\n  - {from: FB, to: META, since: 2022-06-09}\n", encoding="utf-8"
    )
    monkeypatch.setattr(scoring, "load_scope_keyed", lambda s: (rows, set()))
    monkeypatch.setattr(scoring, "scope_rows", lambda s, keyed, universe, **kw: rows)
    monkeypatch.setattr(scoring, "load_members", lambda s: members)
    monkeypatch.setattr(loaders, "load_listing_segments", lambda s: segments)
    monkeypatch.setattr(sentiment, "score_table", lambda s: scores)
    monkeypatch.setattr(sentiment, "score_fingerprints", lambda s: {"lm": {"x": 1}})
    return settings_


def test_abn_ignores_rows_in_foreign_segments(tmp_path, monkeypatch):
    from nsa.data import loaders
    from nsa.validation.holdout import guard_from_settings

    days = trading_sessions(date(2014, 1, 2), date(2016, 12, 30))
    foreign_days, member_days = days[days < "2015-08-01"][:40], days[days >= "2016-01-04"][:40]
    rng = np.random.default_rng(3)
    rec, score = [], {}
    for i, d in enumerate(foreign_days.append(member_days)):
        h = f"h{i}"
        rec.append((h, "BHF", str(d.date()), ALL_EXT))
        score[h] = float(rng.normal(5.0 if d < pd.Timestamp("2015-08-01") else 0.0, 1.0))
    rows = _rows(rec)
    segs = _segments(
        [
            ("BHF", 0, "2010-01-04", "2015-07-28", True),
            ("BHF", 1, "2016-01-04", "2021-12-31", False),
        ]
    )
    members = _members([(str(d.date()), "BHF") for d in member_days])
    s = _build_env(tmp_path, monkeypatch, rows, members, segs, _scores(score))
    report = sentiment.build_sentiment(s, variant_counts=False, log=lambda m: None)
    assert report["foreign_segments"]["rows_dropped"] == 40
    assert report["foreign_segments"]["by_ticker"] == {"BHF": 40}

    panel = loaders.load_sentiment(s, guard_from_settings(s), truncate=True)
    clean = rows[rows["session"] >= pd.Timestamp("2016-01-04")]
    expected, _ = sentiment.daily_panel(clean, _scores(score), members=members)
    pd.testing.assert_frame_equal(panel.reset_index(drop=True), expected)
    assert panel["session"].min() == pd.Timestamp("2016-01-04")
    assert panel["abn_score"].iloc[:10].isna().all()  # no baseline from the foreign listing
    assert panel["is_member"].all()


_FLOAT_COLUMNS = ["mean_score", "sum_score", "frac_pos", "frac_neg", "polarity_tfg", "abn_score"]


def test_load_sentiment_contract(tmp_path, monkeypatch):
    from nsa.data import loaders
    from nsa.validation.holdout import guard_from_settings

    rows = _rows(
        [
            ("h1", "AAA", "2015-03-02", ALL_EXT),
            ("h2", "META", "2015-03-02", NASDAQ),
            ("h3", "AAA", "2015-03-03", NASDAQ),
        ]
    ).assign(
        ts_source=lambda d: d["session"] - pd.Timedelta(days=1), ticker_raw=lambda d: d["ticker"]
    )
    members = _members([("2015-03-02", "AAA")])
    segs = _segments([("AAA", 0, "2010-01-04", "2021-12-31", False)])
    s = _build_env(
        tmp_path, monkeypatch, rows, members, segs, _scores({"h1": 1, "h2": -1, "h3": 0})
    )
    report = sentiment.build_sentiment(s, variant_counts=False, log=lambda m: None)
    sentiment.build_sentiment(s, shift_nasdaq=True, variant_counts=False, log=lambda m: None)
    assert report["score_fingerprints"] == {"lm": {"x": 1}}
    guard = guard_from_settings(s)
    for variant, lead in (("daily", []), ("by_source", ["source_file"]), ("shift", [])):
        panel = loaders.load_sentiment(s, guard, variant=variant, truncate=True)
        assert list(panel.columns) == [*lead, *sentiment.PANEL_COLUMNS], variant
        assert panel["session"].dtype == "datetime64[ns]"
        assert panel["n_headlines"].dtype == "int64"
        assert panel["is_member"].dtype == bool and panel["is_faang"].dtype == bool
        for col in _FLOAT_COLUMNS:
            assert panel[col].dtype == "float64", (variant, col)
        for col in ("ticker", "method", *lead):
            assert panel[col].map(type).eq(str).all(), (variant, col)
    daily = loaders.load_sentiment(s, guard, truncate=True).set_index(["ticker", "session"])
    assert bool(daily.loc[("AAA", pd.Timestamp("2015-03-02")), "is_member"])
    assert not bool(daily.loc[("AAA", pd.Timestamp("2015-03-03")), "is_member"])
    assert bool(daily.loc[("META", pd.Timestamp("2015-03-02")), "is_faang"])
