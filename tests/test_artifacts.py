import json
import subprocess

import pandas as pd

from nsa.artifacts import _git_commit, write_artifact
from nsa.config import config_hash, load_settings


def test_write_artifact_json_has_meta(tmp_path):
    s = load_settings()
    out = write_artifact({"a": 1}, tmp_path / "x.json", s)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["a"] == 1
    meta = data["_meta"]
    assert meta["config_hash"] == config_hash(s)
    assert set(meta) == {"commit", "config_hash", "written_at"}
    assert meta["commit"]


def test_write_artifact_parquet_sidecar(tmp_path):
    s = load_settings()
    df = pd.DataFrame({"a": [1, 2]})
    out = write_artifact(df, tmp_path / "x.parquet", s)
    assert pd.read_parquet(out).equals(df)
    meta = json.loads((tmp_path / "x.parquet.meta.json").read_text(encoding="utf-8"))
    assert meta["config_hash"] == config_hash(s)
    assert set(meta) == {"commit", "config_hash", "written_at"}


def test_write_artifact_csv_sidecar(tmp_path):
    s = load_settings()
    out = write_artifact(pd.DataFrame({"a": [1]}), tmp_path / "x.csv", s)
    assert out.exists()
    assert (tmp_path / "x.csv.meta.json").exists()


def test_git_failure_yields_unknown(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", boom)
    assert _git_commit() == "unknown"


def test_dirty_tree_marker(monkeypatch):
    def fake_run(cmd, **k):
        out = "abc1234\n" if "rev-parse" in cmd else " M src/x.py\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert _git_commit() == "abc1234+dirty"


def test_clean_tree_has_no_marker(monkeypatch):
    def fake_run(cmd, **k):
        out = "abc1234\n" if "rev-parse" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert _git_commit() == "abc1234"
