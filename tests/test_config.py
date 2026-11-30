from datetime import date, time
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from nsa.config import Settings, config_hash, load_settings

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path: Path, **dates_override) -> Path:
    """Write a minimal repo (pyproject.toml + configs/x.yaml) and return the yaml path."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    cfg["dates"].update(dates_override)
    path = tmp_path / "configs" / "x.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_defaults_match_spec():
    s = load_settings()
    assert s.dates.holdout_start == date(2022, 1, 1)
    assert s.news.cutoff == time(15, 30)
    assert s.news.market_tz == "America/New_York"
    assert s.news.source_tz == "UTC"
    assert s.sources.fnspid_repo == "Zihan1004/FNSPID"
    assert s.sources.fnspid_revision == "bf9189c41527198897d1af3e17b1a0095279fc45"
    assert s.sources.sp500_repo == "fja05680/sp500"
    assert s.sources.sp500_commit == "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"


def test_paths_resolve_against_repo_root():
    s = load_settings()
    assert s.paths.root == REPO_ROOT
    assert s.paths.raw == REPO_ROOT / "data" / "raw"
    assert s.paths.reports == REPO_ROOT / "reports"
    assert all(p.is_absolute() for p in s.paths.model_dump().values())


def test_paths_resolve_against_nearest_pyproject(tmp_path):
    s = load_settings(_write_config(tmp_path))
    assert s.paths.root == tmp_path
    assert s.paths.interim == tmp_path / "data" / "interim"


def test_missing_pyproject_raises(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text((REPO_ROOT / "configs" / "default.yaml").read_text())
    with pytest.raises(FileNotFoundError):
        load_settings(path)


@pytest.mark.parametrize("holdout", [date(2010, 1, 1), date(2009, 1, 1)])
def test_holdout_after_dev_start_validated(tmp_path, holdout):
    with pytest.raises(ValidationError):
        load_settings(_write_config(tmp_path, holdout_start=holdout))


def test_config_hash_stable_and_sensitive():
    s = load_settings()
    assert config_hash(s) == config_hash(load_settings())
    assert len(config_hash(s)) == 12
    changed = s.model_copy(
        update={"news": s.news.model_copy(update={"source_tz": "America/New_York"})}
    )
    assert config_hash(s) != config_hash(changed)


def test_settings_is_a_pydantic_model():
    assert isinstance(load_settings(), Settings)


def test_config_hash_ignores_machine_specific_paths(tmp_path):
    assert config_hash(load_settings()) == config_hash(load_settings(_write_config(tmp_path)))
