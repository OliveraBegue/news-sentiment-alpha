"""Holdout guard: blocks reads of data on or after the holdout start until unlocked."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from nsa.config import Settings


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so readers see either the old or the new file, never a partial
    one: write a temp file in the same directory, flush and fsync it, then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class HoldoutLockedError(RuntimeError):
    """Raised when locked code touches rows in the holdout period."""


class HoldoutGuard:
    """Guards a date-indexed DataFrame against holdout access.

    Dates are compared by calendar date (for tz-aware values, the date in their own timezone).
    The unlock log is a JSON list shared across instances; each instance starts locked.
    """

    def __init__(self, holdout_start: date, log_path: Path) -> None:
        self.holdout_start = holdout_start
        self.log_path = Path(log_path)
        self._unlocked = False

    def _dates(self, df: pd.DataFrame, date_col: str) -> pd.Series:
        col = df[date_col]
        if is_datetime64_any_dtype(col.dtype):
            return col.dt.normalize().dt.tz_localize(None)
        if col.dtype == object and all(
            pd.isna(v) or (isinstance(v, date) and not isinstance(v, datetime)) for v in col
        ):
            return pd.to_datetime(col).astype("datetime64[ns]")
        raise TypeError(
            f"column {date_col!r} must be datetime64 or python date objects, got {col.dtype}"
        )

    def _holdout_mask(self, df: pd.DataFrame, date_col: str) -> tuple[pd.Series, pd.Series]:
        days = self._dates(df, date_col)
        n_null = int(days.isna().sum())
        if n_null:
            raise ValueError(
                f"column {date_col!r} has {n_null} null date(s); the holdout guard cannot "
                "classify them, so they are rejected whether or not the guard is unlocked"
            )
        return days >= pd.Timestamp(self.holdout_start), days

    @property
    def unlocked(self) -> bool:
        """Read-only: True once :meth:`unlock` has been called on this guard."""
        return self._unlocked

    def check(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        """Return ``df`` unchanged, or raise if it has holdout rows and the guard is locked.

        Raises ``ValueError`` if ``date_col`` has null dates, locked or not.
        """
        mask, days = self._holdout_mask(df, date_col)
        if self._unlocked or not mask.any():
            return df
        n = int(mask.sum())
        earliest = days[mask].min().date()
        raise HoldoutLockedError(
            f"holdout is locked (holdout_start={self.holdout_start}): earliest offending date "
            f"{earliest}, {n} row{'s' if n != 1 else ''} offend"
        )

    def truncate(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        """Return only the rows before the holdout, without a holdout error.

        Raises ``ValueError`` if ``date_col`` has null dates, locked or not.
        """
        mask, _ = self._holdout_mask(df, date_col)
        return df[~mask]

    def _read_log(self) -> list[dict]:
        if not self.log_path.is_file():
            return []
        return json.loads(self.log_path.read_text(encoding="utf-8"))

    def unlock(self, reason: str, config_hash: str) -> None:
        """Append an entry to the unlock log and unlock this instance.

        The log is rewritten atomically (temp file in the same directory + ``os.replace``): a
        failure mid-write leaves the previous log intact and this instance locked.
        """
        entries = self._read_log()
        entries.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "reason": reason,
                "config_hash": config_hash,
            }
        )
        _atomic_write_text(self.log_path, json.dumps(entries, indent=2))
        self._unlocked = True

    def n_unlocks(self) -> int:
        """Number of unlocks recorded in the log file (0 if it does not exist)."""
        return len(self._read_log())


def guard_from_settings(s: Settings) -> HoldoutGuard:
    return HoldoutGuard(s.dates.holdout_start, s.paths.results / "holdout_log.json")
