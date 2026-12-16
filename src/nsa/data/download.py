"""Pinned, verifiable downloads of the raw data sources, recorded in MANIFEST.json."""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import requests
from huggingface_hub import hf_hub_download

if TYPE_CHECKING:
    import pandas as pd

FNSPID_REPO = "Zihan1004/FNSPID"
FNSPID_FILES = [
    "Stock_news/All_external.csv",
    "Stock_news/nasdaq_exteral_data.csv",
    "Stock_price/full_history.zip",
]
SP500_REPO = "fja05680/sp500"
SP500_FILENAME = "S&P 500 Historical Components & Changes (Updated).csv"
SP500_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/{commit}/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)
# Company names (ticker -> name) for the repeated-headline rescue (Task 7). Current S&P 500
# constituents CSV of the public datasets/s-and-p-500-companies repo, pinned at several commits
# (config ``sources.sp500_names_commits``) so that past members keep a name.
SP500_NAMES_REPO = "datasets/s-and-p-500-companies"
SP500_NAMES_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/{commit}/data/constituents.csv"
SP500_NAMES_DIR = "sp500_names"
FF_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF_FILES = ["F-F_Research_Data_Factors_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"]
FF_REVISION = "unpinned"
# Loughran-McDonald master dictionary (Task 8; academic use, cite Loughran & McDonald 2011),
# published on Google Drive by the authors' Software Repository for Accounting and Finance. The
# file is not versioned upstream: its sha256 is pinned in config ``text.lm_dictionary_sha256``.
LM_FILENAME = "Loughran-McDonald_MasterDictionary_1993-2025.csv"
LM_GDRIVE_ID = "1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF"
LM_GDRIVE_URL = "https://drive.google.com/uc"
LM_SOURCE = f"{LM_GDRIVE_URL}?export=download&id={LM_GDRIVE_ID}"
LM_REVISION = "1993-2025"

MANIFEST_NAME = "MANIFEST.json"
_CHUNK = 8 * 1024 * 1024
_HEADERS = {"User-Agent": "nsa-research/0.1"}
_TIMEOUT = 60


def sha256_file(path: Path) -> str:
    """Stream the file in 8 MiB chunks (files reach 23 GB)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(raw_dir: Path) -> list[dict]:
    path = raw_dir / MANIFEST_NAME
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(raw_dir: Path, entries: list[dict]) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = raw_dir / (MANIFEST_NAME + ".tmp")
    tmp.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, raw_dir / MANIFEST_NAME)


def write_public_manifest(raw_dir: Path, out_path: Path) -> list[dict]:
    """Copy MANIFEST.json to ``out_path`` keeping only reproducibility fields.

    Fields: file, source, revision, sha256, bytes (no download timestamp), sorted by file, so a
    fresh download can be verified against the committed copy.
    """
    entries = [
        {
            "file": e["file"],
            "source": e["source_url_or_repo"],
            "revision": e["revision"],
            "sha256": e["sha256"],
            "bytes": e["bytes"],
        }
        for e in sorted(load_manifest(raw_dir), key=lambda e: e["file"])
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8", newline="\n")
    return entries


def _rel(raw_dir: Path, path: Path) -> str:
    return path.relative_to(raw_dir).as_posix()


def manifest_entry(raw_dir: Path, path: Path) -> dict | None:
    """Return the manifest entry for ``path`` (or None)."""
    rel = _rel(raw_dir, path)
    return next((e for e in load_manifest(raw_dir) if e["file"] == rel), None)


def _is_current(raw_dir: Path, path: Path, source: str, revision: str) -> bool:
    """True if the file exists and its sha256 matches the matching manifest entry."""
    if not path.is_file():
        return False
    entry = manifest_entry(raw_dir, path)
    if entry is None or entry["source_url_or_repo"] != source or entry["revision"] != revision:
        return False
    return sha256_file(path) == entry["sha256"]


def _record(raw_dir: Path, path: Path, source: str, revision: str) -> None:
    rel = _rel(raw_dir, path)
    entry = {
        "file": rel,
        "source_url_or_repo": source,
        "revision": revision,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    entries = [e for e in load_manifest(raw_dir) if e["file"] != rel]
    entries.append(entry)
    _write_manifest(raw_dir, entries)


def _http_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=_TIMEOUT, headers=_HEADERS) as resp:
        resp.raise_for_status()
        with part.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=_CHUNK):
                fh.write(chunk)
    os.replace(part, dest)


def _is_html(resp) -> bool:
    return "text/html" in resp.headers.get("Content-Type", "").lower()


def _gdrive_confirm(page: str) -> tuple[str, dict[str, str]]:
    """Action URL and hidden fields of a Google Drive download-confirmation form."""
    form = re.search(r'<form[^>]*\saction="([^"]+)"[^>]*>(.*?)</form>', page, re.S)
    if form is None:
        raise RuntimeError(f"Google Drive returned HTML without a download form: {page[:300]!r}")
    fields = dict(
        re.findall(r'<input[^>]*type="hidden"[^>]*name="([^"]+)"[^>]*value="([^"]*)"', form[2])
    )
    return html.unescape(form[1]), {k: html.unescape(v) for k, v in fields.items()}


def _gdrive_download(file_id: str, part: Path) -> None:
    """Download a public Google Drive file to ``part``, following the confirmation form (shown
    for large files) once. Raises RuntimeError if Drive still answers with HTML."""
    kw = {"stream": True, "timeout": _TIMEOUT, "headers": _HEADERS}
    resp = requests.get(LM_GDRIVE_URL, params={"export": "download", "id": file_id}, **kw)
    if _is_html(resp):
        with resp:
            resp.raise_for_status()
            action, fields = _gdrive_confirm(resp.text)
        resp = requests.get(action, params=fields, **kw)
    with resp:
        resp.raise_for_status()
        if _is_html(resp):
            raise RuntimeError(
                f"Google Drive returned HTML after confirmation: {resp.text[:300]!r}"
            )
        part.parent.mkdir(parents=True, exist_ok=True)
        with part.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=_CHUNK):
                fh.write(chunk)


def download_lm(raw_dir: Path, sha256: str | None) -> Path:
    """Download the Loughran-McDonald master dictionary into ``raw_dir/lm``.

    ``sha256`` is the pinned checksum (config ``text.lm_dictionary_sha256``): a current file
    with that checksum is not downloaded again, and a download with another checksum raises
    ValueError and keeps nothing. ``None`` (before pinning) accepts any content.
    """
    path = raw_dir / "lm" / LM_FILENAME
    if _is_current(raw_dir, path, LM_SOURCE, LM_REVISION):
        if sha256 is None or manifest_entry(raw_dir, path)["sha256"] == sha256:
            return path
    part = path.with_name(path.name + ".part")
    try:
        _gdrive_download(LM_GDRIVE_ID, part)
        got = sha256_file(part)
        if sha256 is not None and got != sha256:
            raise ValueError(f"{LM_FILENAME}: sha256 {got} does not match the pinned {sha256}")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, path)
    _record(raw_dir, path, LM_SOURCE, LM_REVISION)
    return path


def download_fnspid(raw_dir: Path, revision: str, files: list[str]) -> list[Path]:
    """Download FNSPID files at a pinned revision into ``raw_dir/fnspid``."""
    local_dir = raw_dir / "fnspid"
    paths = []
    for name in files:
        path = local_dir / name
        if not _is_current(raw_dir, path, FNSPID_REPO, revision):
            hf_hub_download(
                repo_id=FNSPID_REPO,
                repo_type="dataset",
                revision=revision,
                filename=name,
                local_dir=local_dir,
            )
            _record(raw_dir, path, FNSPID_REPO, revision)
        paths.append(path)
    return paths


def download_sp500(raw_dir: Path, commit: str) -> Path:
    """Download the S&P 500 historical constituents CSV at a pinned commit."""
    url = SP500_URL.format(commit=commit)
    path = raw_dir / "sp500" / SP500_FILENAME
    if not _is_current(raw_dir, path, url, commit):
        _http_download(url, path)
        _record(raw_dir, path, url, commit)
    return path


def sp500_names_path(raw_dir: Path, commit: str) -> Path:
    return raw_dir / SP500_NAMES_DIR / f"constituents_{commit}.csv"


def download_sp500_names(raw_dir: Path, commits: list[str]) -> list[Path]:
    """Download the S&P 500 company-name CSV at each pinned commit (one file per commit)."""
    paths = []
    for commit in commits:
        url = SP500_NAMES_URL.format(commit=commit)
        path = sp500_names_path(raw_dir, commit)
        if not _is_current(raw_dir, path, url, commit):
            _http_download(url, path)
            _record(raw_dir, path, url, commit)
        paths.append(path)
    return paths


def download_ff(raw_dir: Path) -> list[Path]:
    """Download the Fama-French daily factor files (not versioned upstream)."""
    paths = []
    for name in FF_FILES:
        url = FF_BASE_URL + name
        path = raw_dir / "ff" / name
        if not _is_current(raw_dir, path, url, FF_REVISION):
            _http_download(url, path)
            _record(raw_dir, path, url, FF_REVISION)
        paths.append(path)
    return paths


# --------------------------------------------------------------------------------------------
# Pinned Yahoo snapshots (data/raw/yahoo/<YYYY-MM-DD>/<SYMBOL>.parquet)
# --------------------------------------------------------------------------------------------

YAHOO_SOURCE = "yahoo"
YAHOO_DIR = "yahoo"


def save_yahoo_snapshot(raw_dir: Path, symbol: str, df: pd.DataFrame, snapshot: date) -> Path:
    """Write ``df`` (Yahoo daily bars of ``symbol``) to ``yahoo/<snapshot>/<symbol>.parquet``
    under ``raw_dir`` and record it in MANIFEST.json (source ``yahoo``, revision = the snapshot
    date). Yahoo data is not versioned upstream: the file and its sha256 ARE the pin."""
    path = raw_dir / YAHOO_DIR / snapshot.isoformat() / f"{symbol}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    df.to_parquet(part, index=False)
    os.replace(part, path)
    _record(raw_dir, path, YAHOO_SOURCE, snapshot.isoformat())
    return path


def load_yahoo_snapshot(raw_dir: Path, symbol: str) -> tuple[pd.DataFrame, date] | None:
    """The latest recorded Yahoo snapshot of ``symbol`` whose file still matches its manifest
    sha256, as ``(frame, snapshot_date)``; ``None`` when there is none (missing, or edited)."""
    import pandas as pd

    prefix = f"{YAHOO_DIR}/"
    suffix = f"/{symbol}.parquet"
    entries = [
        e
        for e in load_manifest(raw_dir)
        if e["source_url_or_repo"] == YAHOO_SOURCE
        and e["file"].startswith(prefix)
        and e["file"].endswith(suffix)
        and e["file"].count("/") == 2
    ]
    for e in sorted(entries, key=lambda e: e["revision"], reverse=True):
        path = raw_dir / e["file"]
        if path.is_file() and sha256_file(path) == e["sha256"]:
            return pd.read_parquet(path), date.fromisoformat(e["revision"])
    return None
