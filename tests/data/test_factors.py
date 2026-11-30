import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nsa.data.factors import FACTOR_COLUMNS, load_ff_daily

FIX = Path(__file__).parent.parent / "fixtures"
FACTORS = FIX / "ff_daily_sample.zip"
MOM = FIX / "ff_mom_sample.zip"


def _zip(path: Path, member: str, text: str) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(member, text)
    return path


def test_values_in_decimals():
    df = load_ff_daily(FACTORS, MOM)
    row = df.loc[pd.Timestamp("2020-01-02")]
    assert row["mkt_rf"] == pytest.approx(0.0123)
    assert row["smb"] == pytest.approx(-0.0023)
    assert row["rf"] == pytest.approx(0.0001)
    assert row["mom"] == pytest.approx(0.0055)
    assert list(df.columns) == FACTOR_COLUMNS == ["mkt_rf", "smb", "hml", "rf", "mom"]


def test_annual_block_excluded():
    df = load_ff_daily(FACTORS, MOM)
    assert len(df) == 4
    assert df.index.max() == pd.Timestamp("2020-01-07")
    assert df.index.min() == pd.Timestamp("2020-01-02")
    assert not (df.index.year < 2020).any()


def test_index_is_unique_sorted():
    df = load_ff_daily(FACTORS, MOM)
    assert df.index.name == "date"
    assert df.index.dtype == "datetime64[ns]" or str(df.index.dtype).startswith("datetime64")
    assert df.index.is_unique
    assert df.index.is_monotonic_increasing


def test_missing_codes_become_nan():
    df = load_ff_daily(FACTORS, MOM)
    assert np.isnan(df.loc[pd.Timestamp("2020-01-06"), "mkt_rf"])  # -99.99
    assert np.isnan(df.loc[pd.Timestamp("2020-01-07"), "mom"])  # -999
    assert df.loc[pd.Timestamp("2020-01-06"), "smb"] == pytest.approx(0.0029)


def test_inner_join_reports_dropped_dates(caplog):
    with caplog.at_level("INFO", logger="nsa.data.factors"):
        df = load_ff_daily(FACTORS, MOM)
    # factors-only: 2020-01-08 ; momentum-only: 2020-01-01, 2020-01-09
    assert df.attrs["dropped_factors_only"] == 1
    assert df.attrs["dropped_mom_only"] == 2
    assert pd.Timestamp("2020-01-08") not in df.index
    assert "dropped 1 factor-only and 2 momentum-only" in caplog.text


def test_unsorted_and_padded_input(tmp_path):
    f = _zip(
        tmp_path / "f.zip",
        "f.csv",
        "junk\n\n,Mkt-RF,SMB,HML,RF\n20200103, 2.0, 0, 0, 0\n20200102, 1.0, 0, 0, 0\n\n",
    )
    m = _zip(tmp_path / "m.zip", "m.csv", "junk\n,Mom \n20200102, 1\n20200103, 2\n")
    df = load_ff_daily(f, m)
    assert df.index.is_monotonic_increasing
    assert df["mkt_rf"].tolist() == pytest.approx([0.01, 0.02])


def test_missing_header_raises(tmp_path):
    f = _zip(tmp_path / "f.zip", "f.csv", "no header here\n20200102, 1, 2, 3, 4\n")
    with pytest.raises(ValueError, match="header"):
        load_ff_daily(f, MOM)


def test_malformed_row_raises(tmp_path):
    f = _zip(
        tmp_path / "f.zip",
        "f.csv",
        ",Mkt-RF,SMB,HML,RF\n20200102, 1.0, 0, 0, 0\n20200103, 1.0, 0, 0\n",
    )
    with pytest.raises(ValueError, match="expected 4"):
        load_ff_daily(f, MOM)


def test_empty_data_raises(tmp_path):
    f = _zip(tmp_path / "f.zip", "f.csv", ",Mkt-RF,SMB,HML,RF\n\n20200102, 1, 0, 0, 0\n")
    with pytest.raises(ValueError, match="no data rows"):
        load_ff_daily(f, MOM)


def test_empty_join_raises(tmp_path):
    f = _zip(tmp_path / "f.zip", "f.csv", ",Mkt-RF,SMB,HML,RF\n20190102, 1, 0, 0, 0\n")
    with pytest.raises(ValueError, match="no common dates"):
        load_ff_daily(f, MOM)


def test_header_column_count_mismatch_raises(tmp_path):
    f = _zip(tmp_path / "f.zip", "f.csv", ",Mkt-RF,SMB,HML\n20200102, 1, 0, 0\n")
    with pytest.raises(ValueError, match="header has 3"):
        load_ff_daily(f, MOM)
    m = _zip(tmp_path / "m.zip", "m.csv", ",Mom,Extra\n20200102, 1, 2\n")
    with pytest.raises(ValueError, match="header has 2"):
        load_ff_daily(FACTORS, m)
