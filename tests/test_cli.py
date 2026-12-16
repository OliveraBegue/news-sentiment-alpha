from typer.testing import CliRunner

from nsa.cli import app


def test_version_command():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_text_score_rejects_unknown_method():
    result = CliRunner().invoke(app, ["text", "score", "--method", "vader"])
    assert result.exit_code != 0
    assert "lm, finbert or both" in result.output


def test_text_score_stamps_each_method_entry(tmp_path, monkeypatch):
    import json

    import pandas as pd

    import nsa.artifacts
    import nsa.config
    from nsa.text import scoring

    s = nsa.config.load_settings()
    s = s.model_copy(update={"paths": s.paths.model_copy(update={"results": tmp_path})})
    old = {
        "methods": {
            "finbert": {"method": "finbert", "commit": "abc1234", "written_at": "2026-12-01"}
        }
    }
    (tmp_path / "scoring_report.json").write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.setattr(nsa.config, "load_settings", lambda: s)
    monkeypatch.setattr(nsa.artifacts, "_git_commit", lambda cwd=None: "def5678")
    cands = pd.DataFrame(
        {"headline_hash": ["h"], "title_norm": ["t"], "first_session": [pd.Timestamp("2015-01-05")]}
    )
    monkeypatch.setattr(scoring, "load_scope", lambda settings: cands)
    monkeypatch.setattr(scoring, "build_scorer", lambda *a, **k: None)
    monkeypatch.setattr(
        scoring,
        "score_headlines",
        lambda settings, m, **k: scoring.ScoringReport(m, 1, 0, 1, 0, 0.1),
    )
    result = CliRunner().invoke(app, ["text", "score", "--method", "lm"])
    assert result.exit_code == 0, result.output
    methods = json.loads((tmp_path / "scoring_report.json").read_text(encoding="utf-8"))["methods"]
    assert methods["lm"]["commit"] == "def5678"
    assert methods["lm"]["written_at"].startswith("20")
    assert methods["finbert"] == old["methods"]["finbert"]  # untouched entry keeps its stamp


def test_text_build_sentiment_writes_report(tmp_path, monkeypatch):
    import json

    import nsa.config
    from nsa.features import sentiment

    s = nsa.config.load_settings()
    s = s.model_copy(update={"paths": s.paths.model_copy(update={"results": tmp_path})})
    monkeypatch.setattr(nsa.config, "load_settings", lambda: s)
    calls = []

    def fake_build(settings, *, shift_nasdaq, variant_counts, log):
        calls.append((shift_nasdaq, variant_counts))
        return {"scope_rows": 3}

    monkeypatch.setattr(sentiment, "build_sentiment", fake_build)
    result = CliRunner().invoke(app, ["text", "build-sentiment"])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "sentiment_panel_report.json").read_text(encoding="utf-8"))
    assert report["scope_rows"] == 3 and "_meta" in report
    result = CliRunner().invoke(app, ["text", "build-sentiment", "--shift-nasdaq-dateonly"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "sentiment_panel_shift_report.json").exists()
    assert calls == [(False, True), (True, False)]
