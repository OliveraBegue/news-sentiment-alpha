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


def _manifest(tmp_path):
    path = tmp_path / "MANIFEST.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def test_raise_for_status_failure_leaves_no_file_or_entry(tmp_path, monkeypatch):
    class Bad(_Resp):
        def raise_for_status(self) -> None:
            raise dl.requests.HTTPError("404")

    monkeypatch.setattr(dl.requests, "get", lambda url, **kw: Bad(b"x"))
    with pytest.raises(dl.requests.HTTPError):
        dl.download_sp500(tmp_path, "abc")
    assert _manifest(tmp_path) == []
    assert not list(tmp_path.rglob("*.csv"))


def test_midstream_error_then_retry_over_stale_part(tmp_path, monkeypatch):
    class Broken(_Resp):
        def iter_content(self, chunk_size: int):
            yield b"date,tick"
            raise dl.requests.ConnectionError("dropped")

    monkeypatch.setattr(dl.requests, "get", lambda url, **kw: Broken(b""))
    with pytest.raises(dl.requests.ConnectionError):
        dl.download_sp500(tmp_path, "abc")
    assert _manifest(tmp_path) == []
    assert not list(tmp_path.rglob("*.csv"))
    assert list(tmp_path.rglob("*.part"))  # stale partial file remains

    monkeypatch.setattr(dl.requests, "get", lambda url, **kw: _Resp(b"date,tickers\n"))
    path = dl.download_sp500(tmp_path, "abc")
    assert path.read_bytes() == b"date,tickers\n"
    assert not list(tmp_path.rglob("*.part"))
    assert len(_manifest(tmp_path)) == 1


def test_hf_failure_records_nothing_and_retry_succeeds(tmp_path, monkeypatch):
    def boom(**kwargs):
        raise OSError("network down")

    monkeypatch.setattr(dl, "hf_hub_download", boom)
    with pytest.raises(OSError):
        dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    assert _manifest(tmp_path) == []
    assert not (tmp_path / "fnspid" / "Stock_news" / "All_external.csv").exists()

    monkeypatch.setattr(dl, "hf_hub_download", _fake_hf([]))
    dl.download_fnspid(tmp_path, REV, ["Stock_news/All_external.csv"])
    assert len(_manifest(tmp_path)) == 1


def test_write_public_manifest_keeps_reproducibility_fields(tmp_path):
    raw = tmp_path / "raw"
    f = raw / "sp500" / "x.csv"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"a\n")
    dl._record(raw, f, "owner/repo", "abc")
    out = tmp_path / "results" / "raw_manifest.json"
    dl.write_public_manifest(raw, out)
    (entry,) = json.loads(out.read_text(encoding="utf-8"))
    assert set(entry) == {"file", "source", "revision", "sha256", "bytes"}
    assert entry["file"] == "sp500/x.csv" and entry["bytes"] == 2
    assert entry["sha256"] == hashlib.sha256(b"a\n").hexdigest()


def test_sp500_names_pinned_per_commit(tmp_path, monkeypatch):
    urls: list[str] = []

    def fake_get(url, **kwargs):
        urls.append(url)
        assert "nsa-research" in kwargs["headers"]["User-Agent"]
        return _Resp(b"Symbol,Name,Sector\nAAPL,Apple Inc.,IT\n")

    monkeypatch.setattr(dl.requests, "get", fake_get)
    paths = dl.download_sp500_names(tmp_path, ["c1", "c2"])
    assert [p.relative_to(tmp_path).as_posix() for p in paths] == [
        "sp500_names/constituents_c1.csv",
        "sp500_names/constituents_c2.csv",
    ]
    assert urls == [
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/c1/data/constituents.csv",
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/c2/data/constituents.csv",
    ]
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert [e["revision"] for e in manifest] == ["c1", "c2"]
    dl.download_sp500_names(tmp_path, ["c1", "c2"])  # pinned and current: no new request
    assert len(urls) == 2


# --------------------------------------------------------------------------------------------
# Loughran-McDonald dictionary (Google Drive)
# --------------------------------------------------------------------------------------------

LM_BYTES = b"Word,Negative,Positive\nGOOD,0,2009\n"
LM_SHA = hashlib.sha256(LM_BYTES).hexdigest()
_CONFIRM_PAGE = (
    '<html><body><form id="download-form" action="https://drive.usercontent.google.com/download"'
    ' method="get"><input type="hidden" name="id" value="FILEID">'
    '<input type="hidden" name="export" value="download">'
    '<input type="hidden" name="confirm" value="t">'
    '<input type="hidden" name="uuid" value="u-123"></form></body></html>'
)


class _GResp(_Resp):
    def __init__(self, content: bytes, content_type: str):
        super().__init__(content)
        self.headers = {"Content-Type": content_type}

    @property
    def text(self) -> str:
        return self._content.decode()


def _fake_gdrive(responses: list[_GResp], calls: list[tuple]):
    def fake_get(url, params=None, **kwargs):
        calls.append((url, params))
        assert kwargs["stream"] is True
        return responses.pop(0)

    return fake_get


def test_lm_direct_download_recorded(tmp_path, monkeypatch):
    calls: list[tuple] = []
    resp = [_GResp(LM_BYTES, "application/octet-stream")]
    monkeypatch.setattr(dl.requests, "get", _fake_gdrive(resp, calls))
    path = dl.download_lm(tmp_path, None)
    assert path == tmp_path / "lm" / "Loughran-McDonald_MasterDictionary_1993-2025.csv"
    assert path.read_bytes() == LM_BYTES
    assert calls == [
        (
            "https://drive.google.com/uc",
            {"export": "download", "id": "1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF"},
        )
    ]
    entry = dl.manifest_entry(tmp_path, path)
    assert entry["sha256"] == LM_SHA
    assert "1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF" in entry["source_url_or_repo"]
    # Second run with the pin: no request.
    dl.download_lm(tmp_path, LM_SHA)
    assert len(calls) == 1


def test_lm_follows_confirmation_form(tmp_path, monkeypatch):
    calls: list[tuple] = []
    resp = [
        _GResp(_CONFIRM_PAGE.encode(), "text/html; charset=utf-8"),
        _GResp(LM_BYTES, "application/octet-stream"),
    ]
    monkeypatch.setattr(dl.requests, "get", _fake_gdrive(resp, calls))
    path = dl.download_lm(tmp_path, LM_SHA)
    assert path.read_bytes() == LM_BYTES
    assert calls[1] == (
        "https://drive.usercontent.google.com/download",
        {"id": "FILEID", "export": "download", "confirm": "t", "uuid": "u-123"},
    )


def test_lm_html_after_confirmation_raises(tmp_path, monkeypatch):
    page = _CONFIRM_PAGE.encode()
    resp = [_GResp(page, "text/html"), _GResp(b"<html>virus scan</html>", "text/html")]
    monkeypatch.setattr(dl.requests, "get", _fake_gdrive(resp, []))
    with pytest.raises(RuntimeError, match="HTML"):
        dl.download_lm(tmp_path, None)
    assert not list(tmp_path.rglob("*.csv*"))
    assert dl.load_manifest(tmp_path) == []


def test_lm_html_without_form_raises(tmp_path, monkeypatch):
    resp = [_GResp(b"<html>quota exceeded</html>", "text/html")]
    monkeypatch.setattr(dl.requests, "get", _fake_gdrive(resp, []))
    with pytest.raises(RuntimeError, match="quota exceeded"):
        dl.download_lm(tmp_path, None)


def test_lm_sha_mismatch_raises_and_keeps_nothing(tmp_path, monkeypatch):
    resp = [_GResp(LM_BYTES, "application/octet-stream")]
    monkeypatch.setattr(dl.requests, "get", _fake_gdrive(resp, []))
    with pytest.raises(ValueError, match="sha256"):
        dl.download_lm(tmp_path, "0" * 64)
    assert not list(tmp_path.rglob("*.csv*"))
    assert dl.load_manifest(tmp_path) == []


def test_lm_changed_pin_redownloads(tmp_path, monkeypatch):
    calls: list[tuple] = []
    resp = [_GResp(b"old", "application/octet-stream"), _GResp(LM_BYTES, "text/csv")]
    monkeypatch.setattr(dl.requests, "get", _fake_gdrive(resp, calls))
    dl.download_lm(tmp_path, None)
    path = dl.download_lm(tmp_path, LM_SHA)
    assert len(calls) == 2
    assert path.read_bytes() == LM_BYTES


@pytest.mark.slow
def test_lm_real_download_header(tmp_path):
    path = dl.download_lm(tmp_path, None)
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("Word,Seq_num,")
