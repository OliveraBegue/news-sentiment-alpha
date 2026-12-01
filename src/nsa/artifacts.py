"""Write result artifacts together with provenance metadata (commit, config hash, time)."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from nsa.config import Settings, config_hash

# Outputs rewritten by the very runs that stamp them; changes there do not make code dirty.
_DIRTY_EXCLUDE = (":(top)", ":(top,exclude)results", ":(top,exclude)reports")


def _git_commit(cwd: Path | None = None) -> str:
    """Short HEAD hash, suffixed ``+dirty`` when tracked files have uncommitted changes.

    Changes under ``results/`` and ``reports/`` are ignored: the same run rewrites them.
    """
    cwd = cwd or Path(__file__).resolve().parent
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
        ).stdout.strip()
        if not head:
            return "unknown"
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", *_DIRTY_EXCLUDE],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
        ).stdout.strip()
        return f"{head}+dirty" if status else head
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _meta(settings: Settings) -> dict[str, str]:
    return {
        "commit": _git_commit(),
        "config_hash": config_hash(settings),
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def write_artifact(obj: Any, path: Path, settings: Settings) -> Path:
    """Write ``obj`` to ``path`` (format by extension) with provenance metadata.

    JSON gets a ``_meta`` key (dict objects only); CSV/Parquet get a sibling
    ``<name>.meta.json``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = _meta(settings)
    suffix = path.suffix.lower()
    if suffix == ".json":
        if isinstance(obj, pd.DataFrame):
            obj = {"records": json.loads(obj.to_json(orient="records", date_format="iso"))}
        if not isinstance(obj, dict):
            obj = {"data": obj}
        path.write_text(json.dumps({**obj, "_meta": meta}, indent=2, default=str), encoding="utf-8")
        return path
    if suffix == ".parquet":
        obj.to_parquet(path)
    elif suffix == ".csv":
        obj.to_csv(path, index=False)
    else:
        raise ValueError(f"unsupported artifact extension: {suffix!r}")
    sidecar = path.with_name(path.name + ".meta.json")
    sidecar.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path
