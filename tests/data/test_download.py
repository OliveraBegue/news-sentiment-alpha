"""Tests for pinned downloads and the MANIFEST.json (no network)."""

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nsa.data import download as dl

REV = "bf9189c41527198897d1af3e17b1a0095279fc45"


def _fake_hf(calls: list[dict], content: bytes = b"a,b\n1,2\n"):
    def fake(**kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"]) / kwargs["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return str(target)

    return fake


def test_fnspid_uses_pinned_revision(tmp_path, monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(dl, "hf_hub_download", _fake_hf(calls))
    paths = dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    assert len(calls) == 1
    assert calls[0]["revision"] == REV
    assert calls[0]["repo_id"] == "Zihan1004/FNSPID"
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["filename"] == "Stock_news/All_external.csv"
    assert calls[0]["local_dir"] == tmp_path / "fnspid"
    assert paths == [tmp_path / "fnspid" / "Stock_news" / "All_external.csv"]


def test_manifest_written_with_sha256(tmp_path, monkeypatch):
    content = b"a,b\n1,2\n"
    monkeypatch.setattr(dl, "hf_hub_download", _fake_hf([], content))
    dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest) == 1
    entry = manifest[0]
    assert set(entry) == {
        "file",
        "source_url_or_repo",
        "revision",
        "sha256",
        "bytes",
        "downloaded_at",
    }
    assert entry["file"] == "fnspid/Stock_news/All_external.csv"
    assert entry["source_url_or_repo"] == "Zihan1004/FNSPID"
    assert entry["revision"] == REV
    assert entry["sha256"] == hashlib.sha256(content).hexdigest()
    assert entry["bytes"] == len(content)


def test_existing_file_with_matching_sha_skips_download(tmp_path, monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(dl, "hf_hub_download", _fake_hf(calls))
    dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    assert len(calls) == 1
    assert len(json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))) == 1


def test_corrupted_file_is_redownloaded_and_entry_replaced(tmp_path, monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(dl, "hf_hub_download", _fake_hf(calls))
    paths = dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    paths[0].write_bytes(b"corrupted")
    dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    assert len(calls) == 2
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest) == 1
    assert manifest[0]["sha256"] == hashlib.sha256(b"a,b\n1,2\n").hexdigest()


def test_new_revision_triggers_redownload(tmp_path, monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(dl, "hf_hub_download", _fake_hf(calls))
    dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    dl.download_fnspid(tmp_path, "other", ["Stock_news/All_external.csv"])
    assert len(calls) == 2


class _Resp:
    def __init__(self, content: bytes):
        self._content = content

    def raise_for_status(self) -> None:
        pass

    def iter_content(self, chunk_size: int):
        yield self._content

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_sp500_and_ff_use_http_and_manifest(tmp_path, monkeypatch):
    urls: list[str] = []

    def fake_get(url, **kwargs):
        urls.append(url)
        assert kwargs["timeout"] == 60
        assert kwargs["stream"] is True
        assert "nsa-research" in kwargs["headers"]["User-Agent"]
        return _Resp(b"date,tickers\n")

    monkeypatch.setattr(dl.requests, "get", fake_get)
    p = dl.download_sp500(tmp_path, "abc123")
    ff = dl.download_ff(tmp_path)
    assert p.read_bytes() == b"date,tickers\n"
    assert urls[0] == (
        "https://raw.githubusercontent.com/fja05680/sp500/abc123/"
        "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
    )
    assert [x.name for x in ff] == [
        "F-F_Research_Data_Factors_daily_CSV.zip",
        "F-F_Momentum_Factor_daily_CSV.zip",
    ]
    assert not list(tmp_path.rglob("*.part"))
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest) == 3
    assert manifest[0]["revision"] == "abc123"
    # second run: sp500 is skipped; ff is skipped likewise.
    n = len(urls)
    dl.download_sp500(tmp_path, "abc123")
    assert len(urls) == n


def test_cli_only_rejects_unknown(tmp_path):
    from nsa.cli import app

    result = CliRunner().invoke(app, ["data", "download", "--only", "bogus"])
    assert result.exit_code != 0


@pytest.mark.slow
def test_sp500_real_download_header(tmp_path):
    path = dl.download_sp500(tmp_path, "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7")
    assert path.read_text(encoding="utf-8").splitlines()[0].strip() == "date,tickers"
