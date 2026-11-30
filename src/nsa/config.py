"""Typed project configuration loaded from YAML."""

from __future__ import annotations

import hashlib
import json
from datetime import date, time
from pathlib import Path

import yaml
from pydantic import BaseModel, model_validator

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class Paths(BaseModel):
    root: Path
    raw: Path
    interim: Path
    processed: Path
    results: Path
    reports: Path


class Dates(BaseModel):
    dev_start: date
    holdout_start: date = date(2022, 1, 1)
    data_end: date

    @model_validator(mode="after")
    def _holdout_after_dev_start(self) -> Dates:
        if self.holdout_start <= self.dev_start:
            raise ValueError("holdout_start must be strictly after dev_start")
        return self


class NewsCfg(BaseModel):
    source_tz: str = "UTC"
    cutoff: time = time(15, 30)
    market_tz: str = "America/New_York"


class Sources(BaseModel):
    fnspid_repo: str
    fnspid_revision: str
    sp500_repo: str
    sp500_commit: str


class Settings(BaseModel):
    paths: Paths
    dates: Dates
    news: NewsCfg
    sources: Sources


def _find_repo_root(config_path: Path) -> Path:
    for parent in config_path.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError(f"no pyproject.toml found in any parent of {config_path}")


def load_settings(path: Path | None = None) -> Settings:
    """Load settings; relative paths resolve against the repo root of the config file."""
    config_path = Path(path or DEFAULT_CONFIG).resolve()
    repo_root = _find_repo_root(config_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["paths"] = {k: (repo_root / v).resolve() for k, v in raw["paths"].items()}
    return Settings.model_validate(raw)


def config_hash(settings: Settings) -> str:
    """Return a 12-char sha256 of the canonical JSON of the settings.

    Filesystem paths are excluded so the hash is identical across machines.
    """
    data = settings.model_dump(mode="json", exclude={"paths"})
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
