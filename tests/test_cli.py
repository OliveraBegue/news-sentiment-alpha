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
