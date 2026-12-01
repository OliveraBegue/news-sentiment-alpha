import json
from datetime import date

import pandas as pd
import pytest

from nsa.config import load_settings
from nsa.validation.holdout import HoldoutGuard, HoldoutLockedError, guard_from_settings

HOLDOUT = date(2022, 1, 1)


@pytest.fixture
def guard(tmp_path):
    return HoldoutGuard(HOLDOUT, tmp_path / "logs" / "holdout_log.json")


def _df(*dates):
    return pd.DataFrame({"date": pd.to_datetime(list(dates)), "x": range(len(dates))})


def test_check_passes_dev_only(guard):
    df = _df("2020-01-02", "2021-12-31")
    assert guard.check(df) is df


def test_check_passes_empty_frame(guard):
    df = pd.DataFrame({"date": pd.to_datetime([])})
    assert guard.check(df) is df


def test_check_raises_on_holdout_row(guard):
    with pytest.raises(HoldoutLockedError) as exc:
        guard.check(_df("2020-01-02", "2022-01-03"))
    msg = str(exc.value)
    assert "2022-01-01" in msg and "2022-01-03" in msg and "1 row" in msg


def test_boundary_date_is_holdout(guard):
    with pytest.raises(HoldoutLockedError):
        guard.check(_df("2022-01-01"))


def test_error_reports_earliest_date_and_count(guard):
    with pytest.raises(HoldoutLockedError) as exc:
        guard.check(_df("2023-05-01", "2022-02-02", "2021-01-01", "2024-01-01"))
    assert "2022-02-02" in str(exc.value) and "3 rows" in str(exc.value)


def test_truncate_drops_holdout_rows(guard):
    out = guard.truncate(_df("2021-12-31", "2022-01-01", "2023-01-01"))
    assert list(out["date"].dt.date) == [date(2021, 12, 31)]


def test_unlock_logs_and_allows(guard):
    df = _df("2022-06-01")
    guard.unlock("final evaluation", "abc123def456")
    assert guard.check(df) is df
    entries = json.loads(guard.log_path.read_text())
    assert len(entries) == 1
    assert entries[0]["reason"] == "final evaluation"
    assert entries[0]["config_hash"] == "abc123def456"
    assert pd.Timestamp(entries[0]["timestamp"]).tzinfo is not None
    assert guard.n_unlocks() == 1


def test_unlock_count_accumulates_across_instances(tmp_path):
    log = tmp_path / "holdout_log.json"
    HoldoutGuard(HOLDOUT, log).unlock("a", "h1")
    g2 = HoldoutGuard(HOLDOUT, log)
    g2.unlock("b", "h2")
    assert g2.n_unlocks() == 2
    assert HoldoutGuard(HOLDOUT, log).n_unlocks() == 2


def test_new_instance_is_locked_even_after_other_unlock(tmp_path):
    log = tmp_path / "holdout_log.json"
    HoldoutGuard(HOLDOUT, log).unlock("a", "h1")
    with pytest.raises(HoldoutLockedError):
        HoldoutGuard(HOLDOUT, log).check(_df("2022-03-01"))


def test_n_unlocks_zero_when_log_missing(guard):
    assert guard.n_unlocks() == 0


def test_tz_aware_datetimes_supported(guard):
    ny = "America/New_York"
    ok = pd.DataFrame({"date": pd.to_datetime(["2021-12-31 23:00"]).tz_localize(ny)})
    assert str(ok["date"].dtype) == "datetime64[ns, America/New_York]"
    assert guard.check(ok) is ok
    # 2022-01-01 00:30 in New York is still 2021-12-31 in UTC: local date counts.
    bad = pd.DataFrame({"date": pd.to_datetime(["2022-01-01 00:30"]).tz_localize(ny)})
    with pytest.raises(HoldoutLockedError):
        guard.check(bad)
    assert len(guard.truncate(bad)) == 0


def test_python_date_objects_supported(guard):
    df = pd.DataFrame({"date": [date(2021, 1, 1), date(2022, 1, 1)]})
    with pytest.raises(HoldoutLockedError):
        guard.check(df)
    assert len(guard.truncate(df)) == 1


def test_unsupported_dtype_raises_type_error(guard):
    with pytest.raises(TypeError):
        guard.check(pd.DataFrame({"date": ["2022-01-01"]}))
    with pytest.raises(TypeError):
        guard.truncate(pd.DataFrame({"date": [1, 2]}))


def test_custom_date_col(guard):
    df = pd.DataFrame({"when": pd.to_datetime(["2022-02-01"])})
    with pytest.raises(HoldoutLockedError):
        guard.check(df, date_col="when")


def test_guard_from_settings():
    s = load_settings()
    g = guard_from_settings(s)
    assert g.holdout_start == s.dates.holdout_start
    assert g.log_path == s.paths.results / "holdout_log.json"


def _nat_frame(tz):
    col = pd.to_datetime(["2020-01-02", None, "2021-05-05"])
    if tz:
        col = col.tz_localize(tz)
    return pd.DataFrame({"date": col})


@pytest.mark.parametrize("tz", [None, "America/New_York"])
@pytest.mark.parametrize("method", ["check", "truncate"])
@pytest.mark.parametrize("unlocked", [False, True])
def test_null_dates_are_rejected(guard, tz, method, unlocked):
    if unlocked:
        guard.unlock("test", "h")
    with pytest.raises(ValueError, match=r"'date'.*1 null") as exc:
        getattr(guard, method)(_nat_frame(tz))
    assert not isinstance(exc.value, HoldoutLockedError)


def test_null_python_date_is_rejected(guard):
    df = pd.DataFrame({"date": [date(2020, 1, 1), None]})
    with pytest.raises(ValueError, match="1 null"):
        guard.check(df)


@pytest.mark.parametrize("fail_at", ["fsync", "replace"])
def test_unlock_log_write_is_atomic(tmp_path, monkeypatch, fail_at):
    import nsa.validation.holdout as holdout

    log = tmp_path / "holdout_log.json"
    HoldoutGuard(HOLDOUT, log).unlock("first", "h1")
    before = log.read_bytes()

    def boom(*a, **k):
        raise OSError("simulated failure mid-write")

    monkeypatch.setattr(holdout.os, fail_at, boom)
    g = HoldoutGuard(HOLDOUT, log)
    with pytest.raises(OSError, match="simulated"):
        g.unlock("second", "h2")
    assert log.read_bytes() == before  # previous log intact and valid
    assert json.loads(log.read_text())[0]["reason"] == "first"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["holdout_log.json"]  # no temp left
    with pytest.raises(HoldoutLockedError):  # a failed unlock leaves the guard locked
        g.check(_df("2022-03-01"))
