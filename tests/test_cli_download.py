"""CLI source selection for `nsa data download` (all downloads monkeypatched)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from nsa.cli import app
from nsa.data import download as dl

RAW = Path("/raw")


@pytest.fixture
def calls(monkeypatch):
    log: list[tuple] = []
    settings = SimpleNamespace(
        paths=SimpleNamespace(raw=RAW),
        sources=SimpleNamespace(
            fnspid_revision="REV123", sp500_commit="COMMIT456", sp500_names_commits=["N1"]
        ),
        text=SimpleNamespace(lm_dictionary_sha256="PINNEDSHA"),
    )
    monkeypatch.setattr("nsa.config.load_settings", lambda: settings)

    def fnspid(raw, rev, files):
        log.append(("fnspid", raw, rev, list(files)))
        return [raw / f for f in files]

    def sp500(raw, commit):
        log.append(("sp500", raw, commit))
        return raw / "sp500.csv"

    def ff(raw):
        log.append(("ff", raw))
        return [raw / "ff.zip"]

    monkeypatch.setattr(dl, "download_fnspid", fnspid)
    monkeypatch.setattr(dl, "download_sp500", sp500)

    def names(raw, commits):
        log.append(("sp500_names", raw, list(commits)))
        return [raw / f"names_{c}.csv" for c in commits]

    monkeypatch.setattr(dl, "download_ff", ff)
    monkeypatch.setattr(dl, "download_sp500_names", names)

    def lm(raw, sha256):
        log.append(("lm", raw, sha256))
        return raw / "lm.csv"

    monkeypatch.setattr(dl, "download_lm", lm)
    monkeypatch.setattr(
        dl, "manifest_entry", lambda raw, p: {"file": p.name, "bytes": 1, "sha256": "ab" * 32}
    )
    return log


def _run(*args):
    result = CliRunner().invoke(app, ["data", "download", *args])
    assert result.exit_code == 0, result.output
    return result


def test_only_fnspid_news(calls):
    result = _run("--only", "fnspid-news")
    assert calls == [
        (
            "fnspid",
            RAW,
            "REV123",
            ["Stock_news/All_external.csv", "Stock_news/nasdaq_exteral_data.csv"],
        )
    ]
    assert result.output.count("sha256=") == 2


def test_only_fnspid_prices(calls):
    _run("--only", "fnspid-prices")
    assert calls == [("fnspid", RAW, "REV123", ["Stock_price/full_history.zip"])]


def test_only_sp500_and_ff(calls):
    _run("--only", "sp500", "--only", "ff")
    assert calls == [("sp500", RAW, "COMMIT456"), ("ff", RAW)]


def test_no_flag_downloads_everything(calls):
    _run()
    assert [c[0] for c in calls] == ["fnspid", "fnspid", "sp500", "ff", "sp500_names", "lm"]
    fnspid_files = [f for c in calls if c[0] == "fnspid" for f in c[3]]
    assert sorted(fnspid_files) == sorted(dl.FNSPID_FILES)


def test_only_sp500_names(calls):
    _run("--only", "sp500-names")
    assert calls == [("sp500_names", RAW, ["N1"])]


def test_only_lm_passes_pinned_sha(calls):
    _run("--only", "lm")
    assert calls == [("lm", RAW, "PINNEDSHA")]
