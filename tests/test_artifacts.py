import json
import re
import subprocess
from pathlib import Path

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


def test_dirty_check_excludes_results_and_reports(monkeypatch):
    seen = []

    def fake_run(cmd, **k):
        seen.append(cmd)
        out = "abc1234\n" if "rev-parse" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    _git_commit()
    status = next(c for c in seen if "status" in c)
    assert ":(top,exclude)results" in status and ":(top,exclude)reports" in status


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_dirty_marker_on_real_repo_ignores_results_and_reports(tmp_path):
    repo = tmp_path / "repo"
    for rel in ["src/a.py", "results/r.csv", "reports/x.md"]:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("v1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    sub = repo / "src"  # run from a subdirectory, like the package does
    assert not _git_commit(sub).endswith("+dirty")
    (repo / "results" / "r.csv").write_text("v2\n")
    (repo / "reports" / "x.md").write_text("v2\n")
    assert not _git_commit(sub).endswith("+dirty")
    (repo / "src" / "a.py").write_text("v2\n")
    assert _git_commit(sub).endswith("+dirty")


# Writers in these modules produce results/ artifacts unless the line says otherwise.
_WRITE = re.compile(r"\.to_csv\(|\.to_parquet\(|write_text\(|json\.dump\(")
_NOT_RESULTS = "# not in results/"


def test_results_writers_go_through_write_artifact():
    src = Path(__file__).resolve().parents[1] / "src" / "nsa"
    found = []
    for rel in ("cli.py", "reporting/data_audit.py", "reporting/scoring_report.py"):
        for i, line in enumerate((src / rel).read_text(encoding="utf-8").splitlines(), 1):
            if _WRITE.search(line.split("#", 1)[0]) and _NOT_RESULTS not in line:
                found.append(f"{rel}:{i}: {line.strip()}")
    assert found == []
