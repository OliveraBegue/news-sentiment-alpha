from datetime import date, time

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nsa.data.calendar import assign_session, session_closes, trading_sessions

S = trading_sessions(date(2021, 3, 1), date(2021, 12, 31))
CFG = dict(sessions=S, cutoff=time(15, 30), market_tz="America/New_York")


def _assign(stamp: str, source_tz: str = "UTC") -> pd.Timestamp:
    out = assign_session(pd.Series(pd.to_datetime([stamp])), source_tz=source_tz, **CFG)
    return out.iloc[0]


def test_trading_sessions_are_naive_midnight_and_skip_holidays():
    assert S.tz is None
    assert (S == S.normalize()).all()
    assert pd.Timestamp("2021-07-05") not in S
    assert pd.Timestamp("2021-03-13") not in S
    assert pd.Timestamp("2021-03-12") in S


def test_session_closes_early_close():
    closes = session_closes(date(2021, 11, 24), date(2021, 11, 30))
    assert closes[pd.Timestamp("2021-11-26")].strftime("%H:%M") == "13:00"
    assert closes[pd.Timestamp("2021-11-29")].strftime("%H:%M") == "16:00"
    assert str(closes.dt.tz) == "America/New_York"


def test_before_cutoff_same_session():
    assert _assign("2021-03-10 19:29") == pd.Timestamp("2021-03-10")


def test_at_cutoff_goes_next_session():
    assert _assign("2021-03-10 20:30") == pd.Timestamp("2021-03-11")


def test_dst_summer_offset():
    assert _assign("2021-03-15 19:29") == pd.Timestamp("2021-03-15")
    assert _assign("2021-03-15 19:30") == pd.Timestamp("2021-03-16")


def test_weekend_goes_to_monday():
    assert _assign("2021-03-13 15:00") == pd.Timestamp("2021-03-15")


def test_holiday_goes_next_session():
    assert _assign("2021-07-05 14:00") == pd.Timestamp("2021-07-06")


def test_early_close_day():
    assert _assign("2021-11-26 17:20") == pd.Timestamp("2021-11-26")
    assert _assign("2021-11-26 17:40") == pd.Timestamp("2021-11-29")


def test_source_tz_changes_assignment():
    assert _assign("2021-03-10 16:00", "UTC") == pd.Timestamp("2021-03-10")
    assert _assign("2021-03-10 16:00", "America/New_York") == pd.Timestamp("2021-03-11")


def test_after_last_session_is_nat():
    assert pd.isna(_assign("2021-12-31 21:00"))


def test_nat_in_nat_out_and_output_shape():
    ts = pd.Series(pd.to_datetime(["2021-03-10 12:00", None]), index=[7, 9], name="published")
    out = assign_session(ts, source_tz="UTC", **CFG)
    assert out.name == "session"
    assert list(out.index) == [7, 9]
    assert out.dtype == "datetime64[ns]"
    assert out.iloc[0] == pd.Timestamp("2021-03-10")
    assert pd.isna(out.iloc[1])


def test_dst_ambiguous_and_nonexistent_source_times_are_not_dropped():
    # 2021-11-07 01:30 is ambiguous and 2021-03-14 02:30 does not exist in New York.
    ts = pd.Series(pd.to_datetime(["2021-11-07 01:30", "2021-03-14 02:30"]))
    out = assign_session(ts, source_tz="America/New_York", **CFG)
    assert out.notna().all()


@pytest.mark.parametrize(
    "bad",
    [
        pd.DatetimeIndex(["2021-03-15", "2021-03-04", "2021-03-10"]),
        pd.DatetimeIndex(["2021-03-04", "2021-03-04", "2021-03-10"]),
        pd.DatetimeIndex(["2021-03-04 10:00", "2021-03-10"]),
        pd.DatetimeIndex(["2021-03-04", "2021-03-10"], tz="UTC"),
    ],
)
def test_invalid_sessions_raise(bad):
    ts = pd.Series(pd.to_datetime(["2021-03-05 12:00"]))
    with pytest.raises(ValueError):
        assign_session(
            ts, sessions=bad, source_tz="UTC", cutoff=time(15, 30), market_tz="America/New_York"
        )


def test_before_first_session_is_nat_but_first_session_day_works():
    cfg = dict(CFG, sessions=S)
    ts = pd.Series(pd.to_datetime(["2020-06-01 12:00", "2021-02-28 12:00", "2021-03-01 14:00"]))
    out = assign_session(ts, source_tz="UTC", **cfg)
    assert pd.isna(out.iloc[0]) and pd.isna(out.iloc[1])
    assert out.iloc[2] == S[0]


def test_early_close_boundary():
    assert _assign("2021-11-26 17:30") == pd.Timestamp("2021-11-29")


@settings(max_examples=200, deadline=None)
@given(
    st.datetimes(
        min_value=pd.Timestamp("2021-02-20").to_pydatetime(),
        max_value=pd.Timestamp("2021-12-30").to_pydatetime(),
    ),
    st.sampled_from(["UTC", "America/New_York", "Europe/Madrid"]),
)
def test_assigned_session_is_valid_and_not_before_local_day(dt, source_tz):
    out = _assign(dt.isoformat(sep=" "), source_tz)
    local = pd.Timestamp(dt).tz_localize(source_tz, ambiguous=False, nonexistent="shift_forward")
    local_day = local.tz_convert("America/New_York").tz_localize(None).normalize()
    if pd.isna(out):
        assert local_day >= S[-1] or local_day < S[0]
    else:
        assert out in S
        assert out >= local_day
        assert not ((S > local_day) & (S < out)).any()
        if out == local_day:
            local_time = local.tz_convert("America/New_York").tz_localize(None) - local_day
            close = session_closes(date(2021, 3, 1), date(2021, 12, 31))[out]
            close_tod = close.tz_localize(None) - out
            eff = min(pd.Timedelta(hours=15, minutes=30), close_tod - pd.Timedelta(minutes=30))
            assert local_time < eff


# --------------------------------------------------------------------------- news_sessions


def _news_cfg(date_only: bool):
    from nsa.config import NewsCfg

    return NewsCfg(source_tz="UTC", date_only_convention=date_only)


def test_news_sessions_date_only_feeds_next_session_whatever_the_time():
    from nsa.data.calendar import news_sessions

    ts = pd.Series(
        pd.to_datetime(
            ["2021-03-10 00:00", "2021-03-10 09:00", "2021-03-12 23:00", None, "2021-12-31 00:00"]
        ),
        index=[4, 5, 6, 7, 8],
    )
    out = news_sessions(ts, S, _news_cfg(True))
    assert out.name == "session" and out.dtype == "datetime64[ns]"
    assert list(out.index) == [4, 5, 6, 7, 8]
    assert out.iloc[0] == out.iloc[1] == pd.Timestamp("2021-03-11")
    assert out.iloc[2] == pd.Timestamp("2021-03-15")  # Friday -> Monday
    assert pd.isna(out.iloc[3])
    assert pd.isna(out.iloc[4])  # after the last session


def test_news_sessions_timed_convention_uses_source_tz_and_cutoff():
    from nsa.data.calendar import news_sessions

    ts = pd.Series(pd.to_datetime(["2021-03-10 16:00", "2021-03-10 21:00"]))
    out = news_sessions(ts, S, _news_cfg(False))
    # 16:00 UTC is 11:00 in New York (before the cutoff); 21:00 UTC is 16:00 (after it).
    assert out.tolist() == [pd.Timestamp("2021-03-10"), pd.Timestamp("2021-03-11")]


def test_coverage_and_repeats_share_the_session_helper():
    import inspect

    from nsa.data import coverage
    from nsa.text import repeats

    for mod in (coverage, repeats):
        src = inspect.getsource(mod)
        assert "news_sessions(" in src
        assert "assign_session(" not in src
        assert "_END_OF_DAY" not in src
