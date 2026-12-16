"""End to end: invalid-return days of load_returns line up with sentiment sessions."""

from datetime import date

import pandas as pd

from nsa.data import loaders
from nsa.data.calendar import trading_sessions
from nsa.data.loaders import load_returns
from nsa.features import sentiment
from nsa.text.repeats import key_news
from nsa.validation.holdout import guard_from_settings

from .test_loaders import _price_frame, _settings, _write_constituents

SPLICE = pd.Timestamp("2015-01-02")  # in configs/default.yaml prices.vendor_splice_dates
SEGMENT_START = pd.Timestamp("2015-03-10")  # first row after 25 missed sessions
JOIN = pd.Timestamp("2015-05-01")  # first Yahoo-extension row


def test_join_splice_and_segment_start_days_are_invalid_on_the_sentiment_session(tmp_path):
    s = _settings(tmp_path)
    assert SPLICE.date() in s.prices.vendor_splice_dates
    _write_constituents(s, [("2010-01-04", "AAA")])  # member throughout: nothing foreign
    days = trading_sessions(date(2014, 11, 3), date(2015, 5, 29))
    fnspid = days[(days <= "2015-01-30") | ((days >= SEGMENT_START) & (days <= "2015-04-30"))]
    ext = days[days >= JOIN]
    for directory, dates, base in (
        (loaders.prices_dir(s), fnspid, 10.0),
        (loaders.prices_ext_dir(s), ext, 50.0),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        frame = _price_frame("AAA", [str(d.date()) for d in dates], base=base)
        frame.to_parquet(directory / "AAA.parquet", index=False)
    rets = load_returns(["AAA"], s, guard_from_settings(s), truncate=True)

    # A headline stamped the calendar day before each special day feeds that day's session.
    special = [SPLICE, SEGMENT_START, JOIN]
    stamps = [d - pd.Timedelta(days=1) for d in special] + [pd.Timestamp("2015-02-02")]
    news = pd.DataFrame(
        {
            "ts_source": stamps,
            "ticker_raw": "AAA",
            "headline_hash": [f"h{i}" for i in range(len(stamps))],
            "source_file": "All_external.csv",
        }
    )
    keyed = key_news(news, s, days, loaders.ticker_map(s))
    members = pd.DataFrame({"session": days, "ticker": "AAA"})
    scores = pd.DataFrame({"headline_hash": keyed["headline_hash"], "method": "lm", "score": 1.0})
    panel, _ = sentiment.daily_panel(
        keyed[["headline_hash", "ticker", "session", "source_file"]], scores, members=members
    )
    assert panel["session"].dtype == rets["date"].dtype == "datetime64[ns]"

    joined = panel.merge(
        rets, left_on=["ticker", "session"], right_on=["ticker", "date"], how="left"
    )
    at = joined.set_index("session")
    for day in special:
        assert day in at.index, day
        assert not at.loc[day, "ret_cc_valid"], day
        assert not at.loc[day, "ret_co_valid"], day
    assert at.loc[SEGMENT_START, "segment_id"] == 1
    assert at.loc[JOIN, "source"] == "yahoo"
    # 2015-02-02 (Monday) feeds 2015-02-03: no price row there, in the gap.
    assert pd.isna(at.loc[pd.Timestamp("2015-02-03"), "date"])
