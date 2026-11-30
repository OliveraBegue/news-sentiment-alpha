"""Fama-French daily factors and momentum loader."""

import logging
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FACTOR_COLUMNS = ["mkt_rf", "smb", "hml", "rf", "mom"]
_MISSING_CODES = (-99.99, -999.0)
_DATE_RE = re.compile(r"\d{8}")


def _parse_ff_zip(zip_path: Path, columns: list[str]) -> pd.DataFrame:
    """Parse the single CSV in a Kenneth French daily ZIP into decimal returns.

    Data starts after the header line (first line beginning with a comma) and ends at the
    first blank line. Only rows whose first field is exactly 8 digits (YYYYMMDD) are kept,
    so any annual-style block is excluded.
    """
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected exactly one CSV in {zip_path}, found {names}")
        lines = z.read(names[0]).decode("latin-1").splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(",")), None)
    if start is None:
        raise ValueError(f"no header line (starting with a comma) found in {zip_path}")
    n_header = len(lines[start].split(",")) - 1
    if n_header != len(columns):
        raise ValueError(
            f"{zip_path}: header has {n_header} value columns, expected {len(columns)}"
        )
    rows = []
    for line in lines[start + 1 :]:
        if not line.strip():
            break
        fields = [f.strip() for f in line.split(",")]
        if not _DATE_RE.fullmatch(fields[0]):
            continue
        if len(fields) != len(columns) + 1:
            raise ValueError(
                f"{zip_path}: row {line!r} has {len(fields) - 1} values, expected {len(columns)}"
            )
        rows.append(fields)
    if not rows:
        raise ValueError(f"{zip_path}: no data rows found after the header")
    df = pd.DataFrame(rows, columns=["date", *columns])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    values = df[columns].astype(float)
    values = values.mask(values.isin(_MISSING_CODES), np.nan) / 100.0
    out = values.set_index(pd.DatetimeIndex(df["date"], name="date")).sort_index()
    if not out.index.is_unique:
        raise ValueError(f"duplicate dates in {zip_path}")
    return out


def load_ff_daily(factors_zip: Path, mom_zip: Path) -> pd.DataFrame:
    """Load daily Fama-French 3 factors + momentum as decimal returns.

    Percent values are divided by 100 and the FF missing codes (-99.99, -999) become NaN.
    Factors and momentum are inner-joined on date; the number of dates dropped from each
    side is logged and stored in ``df.attrs`` (``dropped_factors_only``, ``dropped_mom_only``).
    """
    fac = _parse_ff_zip(factors_zip, ["mkt_rf", "smb", "hml", "rf"])
    mom = _parse_ff_zip(mom_zip, ["mom"])
    out = fac.join(mom, how="inner")[FACTOR_COLUMNS]
    if out.empty:
        raise ValueError("inner join of factors and momentum is empty (no common dates)")
    dropped_fac = len(fac) - len(out)
    dropped_mom = len(mom) - len(out)
    logger.info(
        "FF join: dropped %d factor-only and %d momentum-only dates", dropped_fac, dropped_mom
    )
    out.attrs["dropped_factors_only"] = dropped_fac
    out.attrs["dropped_mom_only"] = dropped_mom
    return out
