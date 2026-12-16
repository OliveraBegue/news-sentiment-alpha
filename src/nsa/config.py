"""Typed project configuration loaded from YAML."""

from __future__ import annotations

import hashlib
import json
from datetime import date, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class _StrictModel(BaseModel):
    """Base for config models: unknown keys (typos) are errors, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


class Paths(_StrictModel):
    root: Path
    raw: Path
    interim: Path
    processed: Path
    results: Path
    reports: Path


class Dates(_StrictModel):
    dev_start: date
    holdout_start: date = date(2022, 1, 1)
    data_end: date

    @model_validator(mode="after")
    def _holdout_after_dev_start(self) -> Dates:
        if self.holdout_start <= self.dev_start:
            raise ValueError("holdout_start must be strictly after dev_start")
        return self


class NewsCfg(_StrictModel):
    source_tz: str = "UTC"
    cutoff: time = time(15, 30)
    market_tz: str = "America/New_York"
    # True: every headline stamped on calendar date D is treated as published at the end of D
    # in market_tz (it feeds the first session strictly after D); source_tz and cutoff are
    # then not used for session assignment.
    date_only_convention: bool = True

    @field_validator("source_tz", "market_tz")
    @classmethod
    def _valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
            raise ValueError(f"unknown IANA time zone: {value!r}") from exc
        return value


class Sources(_StrictModel):
    fnspid_repo: str
    fnspid_revision: str
    sp500_repo: str
    sp500_commit: str
    sp500_names_repo: str
    sp500_names_commits: list[str]


class GateCfg(_StrictModel):
    min_names: int = 100
    min_frac: float = 0.30
    min_holdout_months: int = 18


class TextCfg(_StrictModel):
    finbert_repo: str = "ProsusAI/finbert"
    finbert_revision: str | None = None
    # ONNX model used for scoring. fp32 is canonical; dynamic int8 fails the parity test against
    # PyTorch fp32 (docs/data_notes.md, FinBERT) and is kept only as an option.
    finbert_precision: Literal["fp32", "int8"] = "fp32"
    max_length: int = 64
    # FinBERT batch size of `nsa text score` (best measured throughput, Task 9 benchmark).
    batch_size: int = 128
    lm_dictionary_sha256: str | None = None
    repeated_headline_max_tickers: int = 1
    repeated_headline_rescue_max: int = 3
    repeated_headline_rescue: bool = True


class PricesCfg(_StrictModel):
    # Dates on which FNSPID splices two downloads with different adjustment bases (prices before
    # are adjusted as of an earlier download, prices from this date on as of a later one): the
    # close-to-close and overnight returns of that day are invalid in every file.
    vendor_splice_dates: list[date] = [date(2015, 1, 2), date(2020, 7, 6)]


class Settings(_StrictModel):
    paths: Paths
    dates: Dates
    news: NewsCfg
    sources: Sources
    gate: GateCfg = GateCfg()
    text: TextCfg = TextCfg()
    prices: PricesCfg = PricesCfg()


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
    """Return a 12-char sha256 of the canonical JSON of the settings plus the ticker map.

    Filesystem paths are excluded so the hash is identical across machines. The sha256 of
    ``configs/ticker_map.yaml`` (under ``paths.root``) is included; a missing file hashes as
    ``"missing"``.
    """
    data = settings.model_dump(mode="json", exclude={"paths"})
    ticker_map = settings.paths.root / "configs" / "ticker_map.yaml"
    data["ticker_map_sha256"] = (
        hashlib.sha256(ticker_map.read_bytes()).hexdigest() if ticker_map.is_file() else "missing"
    )
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
