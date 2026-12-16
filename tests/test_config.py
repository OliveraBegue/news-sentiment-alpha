from datetime import date, time
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from nsa.config import NewsCfg, Settings, config_hash, load_settings

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path: Path, **dates_override) -> Path:
    """Write a minimal repo (pyproject.toml + configs/x.yaml) and return the yaml path."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    cfg["dates"].update(dates_override)
    path = tmp_path / "configs" / "x.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(cfg))
    (path.parent / "ticker_map.yaml").write_bytes(
        (REPO_ROOT / "configs" / "ticker_map.yaml").read_bytes()
    )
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
    assert s.sources.sp500_names_repo == "datasets/s-and-p-500-companies"
    assert len(s.sources.sp500_names_commits) == 6
    assert all(len(c) == 40 for c in s.sources.sp500_names_commits)
    assert s.text.repeated_headline_max_tickers == 1
    assert s.text.repeated_headline_rescue_max == 3
    assert s.text.repeated_headline_rescue is True
    assert s.text.finbert_precision == "fp32"
    assert s.text.finbert_revision.startswith("0bc2ac10dda6")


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


def test_typo_key_in_dates_is_rejected(tmp_path):
    path = _write_config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["dates"]["holdout_strat"] = "2022-01-01"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValidationError):
        load_settings(path)


@pytest.mark.parametrize("section", ["paths", "news", "sources", "prices"])
def test_unknown_key_rejected_in_every_section(tmp_path, section):
    path = _write_config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg[section]["bogus"] = "x"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValidationError):
        load_settings(path)


def test_unknown_top_level_key_rejected(tmp_path):
    path = _write_config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["bogus"] = {}
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValidationError):
        load_settings(path)


@pytest.mark.parametrize("field", ["source_tz", "market_tz"])
def test_invalid_timezone_rejected(field):
    with pytest.raises(ValidationError):
        NewsCfg(**{field: "Not/AZone"})


def test_valid_timezones_accepted():
    cfg = NewsCfg(source_tz="Europe/Madrid", market_tz="America/New_York")
    assert cfg.source_tz == "Europe/Madrid"


def test_gate_defaults():
    s = load_settings()
    assert s.gate.min_names == 100
    assert s.gate.min_frac == 0.30
    assert s.gate.min_holdout_months == 18
    assert s.text.finbert_repo == "ProsusAI/finbert"
    assert s.text.max_length == 64
    assert s.text.batch_size == 128  # benchmarked FinBERT batch (Task 9)
    assert s.text.finbert_revision == "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
    assert s.text.lm_dictionary_sha256 == (
        "e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d"
    )
    assert s.text.repeated_headline_max_tickers == 1


def test_config_hash_changes_with_ticker_map(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "default.yaml").write_text((REPO_ROOT / "configs" / "default.yaml").read_text())
    tm = (REPO_ROOT / "configs" / "ticker_map.yaml").read_text()
    (cfg_dir / "ticker_map.yaml").write_text(tm)
    h1 = config_hash(load_settings(cfg_dir / "default.yaml"))
    (cfg_dir / "ticker_map.yaml").write_text(tm + "\n# extra\nZZZ: ZZZZ\n")
    h2 = config_hash(load_settings(cfg_dir / "default.yaml"))
    assert h1 != h2


def test_vendor_splice_dates_configured_and_hashed():
    s = load_settings()
    assert s.prices.vendor_splice_dates == [date(2015, 1, 2), date(2020, 7, 6)]
    changed = s.model_copy(
        update={"prices": s.prices.model_copy(update={"vendor_splice_dates": []})}
    )
    assert config_hash(s) != config_hash(changed)


def test_finbert_precision_rejects_unknown(tmp_path):
    path = _write_config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["text"]["finbert_precision"] = "fp16"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValidationError):
        load_settings(path)


def test_finbert_batch_size_defaults_come_from_config():
    import inspect

    from nsa.cli import text_score
    from nsa.text import scoring

    assert inspect.signature(scoring.build_scorer).parameters["batch_size"].default is None
    assert inspect.signature(text_score).parameters["batch_size"].default is None
