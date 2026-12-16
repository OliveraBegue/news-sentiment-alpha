"""Scoring audit report (synthetic artifacts; no score cache, no processed data, no returns)."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nsa.reporting import scoring_report as sr
from nsa.validation.holdout import HoldoutGuard

ALL_EXT = "All_external.csv"
NASDAQ = "nasdaq_exteral_data.csv"


def _guard(tmp_path: Path) -> HoldoutGuard:
    return HoldoutGuard(date(2022, 1, 1), tmp_path / "holdout_log.json")


# --------------------------------------------------------------------------------------------
# Pieces
# --------------------------------------------------------------------------------------------


def test_spearman_is_rank_correlation():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert sr.spearman(x, x**3) == pytest.approx(1.0)
    assert sr.spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(sr.spearman(x, pd.Series([1.0] * 5)))  # constant: undefined
    assert np.isnan(sr.spearman(x[:2], x[:2]))  # too few


def test_spearman_ceiling_of_a_tied_variable():
    # 13% negative, 77% zero, 10% positive (n = 100).
    x = pd.Series([-1.0] * 13 + [0.0] * 77 + [1.0] * 10)
    mid = x.rank().to_numpy()
    expected = float(np.std(mid) / np.std(np.arange(1, 101)))
    assert sr.spearman_ceiling(x) == pytest.approx(expected)
    assert 0.70 < sr.spearman_ceiling(x) < 0.76
    # Attained by a continuous score that orders like x (ties broken arbitrarily).
    y = x + np.linspace(0, 1e-6, 100)
    assert sr.spearman(x, y) == pytest.approx(sr.spearman_ceiling(x))
    assert sr.spearman_ceiling(pd.Series(np.arange(10.0))) == pytest.approx(1.0)


def test_finbert_label_is_argmax():
    got = sr.finbert_label(
        pd.Series([0.8, 0.1, 0.2]), pd.Series([0.1, 0.7, 0.2]), pd.Series([0.1, 0.2, 0.6])
    )
    assert got.tolist() == ["positive", "negative", "neutral"]


def _rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "headline_hash": ["a", "a", "b", "c", "d", "h"],
            "ticker": ["X", "Y", "X", "X", "Y", "X"],
            "session": pd.to_datetime(
                [
                    "2015-03-02",
                    "2015-03-02",
                    "2015-03-03",
                    "2016-05-02",
                    "2016-05-02",
                    "2022-03-01",
                ]
            ),
            "source_file": [ALL_EXT, NASDAQ, ALL_EXT, NASDAQ, ALL_EXT, NASDAQ],
        }
    )


def _lm() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "headline_hash": ["a", "b", "c", "d", "h"],
            "lm_score": [1.0, 0.0, -1.0, 0.0, 1.0],
            "lm_score_headline": [1.0, 0.0, -1.0, 1.0, 1.0],
        }
    )


def _fb() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "headline_hash": ["a", "b", "c", "d", "h"],
            "p_pos": [0.9, 0.1, 0.05, 0.2, 0.9],
            "p_neg": [0.05, 0.1, 0.9, 0.1, 0.05],
            "p_neu": [0.05, 0.8, 0.05, 0.7, 0.05],
        }
    )


def test_headline_frame_drops_holdout_and_keeps_both_sources(tmp_path):
    frame = sr.headline_frame(_rows(), _lm(), _fb(), _guard(tmp_path))
    assert "h" not in set(frame["headline_hash"])  # 2022 session: holdout
    # "a" is carried by both sources: counted once in each.
    assert sorted(frame.loc[frame["headline_hash"] == "a", "source_file"]) == [ALL_EXT, NASDAQ]
    assert frame["year"].max() == 2016
    got = frame.set_index(["headline_hash", "source_file"]).loc[("c", NASDAQ), "finbert"]
    assert got == pytest.approx(-0.85)
    assert set(frame["finbert_label"]) <= {"positive", "negative", "neutral"}


def test_distribution_and_sign_matrix(tmp_path):
    frame = sr.headline_frame(_rows(), _lm(), _fb(), _guard(tmp_path))
    dist = sr.distribution_table(frame)
    pooled = dist[(dist["source"] == sr.ALL) & (dist["year"] == 2015)].iloc[0]
    assert pooled["n"] == 2  # a (once, pooled) and b
    assert pooled["lm_share_zero"] == pytest.approx(0.5)
    assert pooled["finbert_share_neutral"] == pytest.approx(0.5)
    nas = dist[(dist["source"] == NASDAQ) & (dist["year"] == 2015)].iloc[0]
    assert nas["n"] == 1
    signs = sr.sign_matrix(frame, None)
    head = signs[signs["level"] == "headline"]
    assert head["n"].sum() == 4  # a, b, c, d once each (pooled, development)
    cell = head[(head["lm"] == "pos") & (head["finbert"] == "pos")]["n"].item()
    assert cell == 1


def _panel(tmp_path) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    sessions = pd.bdate_range("2015-01-05", periods=40)
    recs = []
    for t in ("X", "Y"):
        for s in sessions:
            lm = float(rng.integers(-1, 2))
            recs.append((s, t, "lm", lm))
            recs.append((s, t, "lm_headline", lm))
            recs.append((s, t, "finbert", lm * 0.5 + float(rng.normal(0, 0.1))))
    return pd.DataFrame(recs, columns=["session", "ticker", "method", "mean_score"])


def test_agreement_table_headline_and_panel(tmp_path):
    frame = sr.headline_frame(_rows(), _lm(), _fb(), _guard(tmp_path))
    panel = _panel(tmp_path)
    by_src = pd.concat([panel.assign(source_file=ALL_EXT), panel.assign(source_file=NASDAQ)])
    agree = sr.agreement_table(frame, panel, by_src)
    assert set(agree["level"]) == {"headline", "panel"}
    assert set(agree["pair"]) == {
        "lm_vs_finbert",
        "lm_vs_lm_headline",
        "lm_headline_vs_finbert",
        "lm_vs_finbert_lm_nonzero",
    }
    row = agree[
        (agree["level"] == "panel")
        & (agree["pair"] == "lm_vs_lm_headline")
        & (agree["source"] == sr.ALL)
        & (agree["period"] == sr.DEV)
    ]
    assert row["spearman"].item() == pytest.approx(1.0)
    assert row["n"].item() == 80
    assert not agree["period"].isin(["2022", "2023"]).any()
    assert "ceiling" in agree.columns
    head = agree[
        (agree["level"] == "headline")
        & (agree["pair"] == "lm_vs_finbert")
        & (agree["source"] == sr.ALL)
        & (agree["period"] == sr.DEV)
    ].iloc[0]
    assert head["ceiling"] == pytest.approx(
        sr.spearman_ceiling(frame.drop_duplicates("headline_hash")["lm"])
    )
    nz = agree[
        (agree["pair"] == "lm_vs_finbert_lm_nonzero")
        & (agree["source"] == sr.ALL)
        & (agree["period"] == sr.DEV)
    ].iloc[0]
    assert nz["level"] == "headline" and nz["n"] == 2  # a (+1) and c (-1)


def test_coverage_table(tmp_path):
    panel = _panel(tmp_path)
    by_src = panel.assign(source_file=ALL_EXT)
    cov = sr.coverage_table(panel.assign(n_headlines=2), by_src.assign(n_headlines=1))
    pooled = cov[cov["source"] == sr.ALL].iloc[0]
    assert pooled["year"] == 2015 and pooled["n_ticker_sessions"] == 80
    assert pooled["mean_headlines"] == pytest.approx(2.0)
    assert pooled["last_session"] == "2015-02-27"


def test_abn_summary_per_method():
    panel = pd.DataFrame(
        {
            "session": pd.to_datetime(["2015-01-05"] * 4 + ["2015-01-06"] * 2),
            "ticker": ["A", "B", "C", "D", "A", "B"],
            "method": ["lm", "lm", "lm", "lm", "finbert", "finbert"],
            "abn_score": [np.nan, 1.0, -8.0, 0.5, 2.0, np.nan],
        }
    )
    out = sr.abn_summary(panel).set_index("method")
    assert out.loc["lm", "n"] == 4
    assert out.loc["lm", "share_nan"] == pytest.approx(0.25)
    assert out.loc["lm", "max_abs"] == pytest.approx(8.0)
    assert out.loc["lm", "share_abs_gt_5"] == pytest.approx(1 / 3)  # of valid rows
    assert out.loc["finbert", "share_nan"] == pytest.approx(0.5)


def test_abn_summary_window_age():
    sessions = [*pd.bdate_range("2015-01-05", periods=12), pd.Timestamp("2017-06-01")]
    panel = pd.DataFrame(
        {
            "session": sessions,
            "ticker": "A",
            "method": "lm",
            "abn_score": [np.nan] * 10 + [0.5, -0.5, 1.0],
        }
    )
    out = sr.abn_summary(panel).set_index("method").loc["lm"]
    assert out["n_valid"] == 3
    # The 2017 row: its oldest baseline session (2015-01-05) is > 730 days back, after a
    # gap of more than a year without news.
    assert out["n_baseline_gt_2y"] == 1
    assert out["n_after_gap_gt_1y"] == 1


# --------------------------------------------------------------------------------------------
# Render
# --------------------------------------------------------------------------------------------


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**obj, "_meta": {"commit": "abc1234"}}), encoding="utf-8")


def _fixture_results(tmp_path: Path) -> Path:
    res = tmp_path / "results"
    frame = sr.headline_frame(_rows(), _lm(), _fb(), _guard(tmp_path))
    panel = _panel(tmp_path).assign(n_headlines=1)
    by_src = pd.concat([panel.assign(source_file=ALL_EXT), panel.assign(source_file=NASDAQ)])
    agree = sr.agreement_table(frame, panel, by_src)
    # A holdout-year row must never reach the report, even if an artifact had one.
    agree = pd.concat([agree, agree.head(1).assign(period="2022", spearman=0.123456)])
    _write_csv(res / "scoring_agreement.csv", agree)
    _write_csv(res / "scoring_sign_matrix.csv", sr.sign_matrix(frame, panel))
    _write_csv(res / "scoring_distribution.csv", sr.distribution_table(frame))
    _write_csv(res / "scoring_panel_coverage.csv", sr.coverage_table(panel, by_src))
    abn = panel.assign(abn_score=np.linspace(-9, 71, len(panel)))
    abn.loc[abn.index[-1], "session"] = pd.Timestamp("2018-01-02")  # one aged baseline
    _write_csv(res / "scoring_abn_summary.csv", sr.abn_summary(abn))
    _write_json(res / "finbert_parity.json", sr.PARITY_RECORD)
    fp_lm = {
        "dictionary_sha256": "e2d1" * 16,
        "n_positive": 347,
        "n_negative": 2345,
        "negators": ["no", "not"],
        "negation_window": 3,
        "headline_stopwords": ["despite"],
        "headline_masks": ["\\bbest buy\\b"],
    }
    fp_fb = {
        "repo": "ProsusAI/finbert",
        "revision": "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
        "onnx_sha256": "9129" * 16,
        "quantization": "none",
        "max_length": 64,
        "onnxruntime": "1.32.0",
    }
    _write_json(
        res / "scoring_report.json",
        {
            "scope": {"n_headlines": 703208, "n_development": 600348},
            "methods": {
                "lm": {
                    "n_scored": 703208,
                    "n_failed": 0,
                    "titles_per_s": 62178.4,
                    "fingerprint": fp_lm,
                },
                "finbert": {
                    "n_scored": 79208,
                    "n_failed": 0,
                    "n_cached_after": 703208,
                    "titles_per_s": 61.02,
                    "threads": 8,
                    "batch_size": 128,
                    "fingerprint": fp_fb,
                },
            },
        },
    )
    _write_csv(
        res / "finbert_benchmark.csv",
        pd.DataFrame(
            {
                "precision": ["fp32"] * 2,
                "threads": [8, 8],
                "batch_size": [128, 128],
                "sort_by_length": [True, False],
                "n_titles": [10000, 10000],
                "titles_per_s": [57.6, 17.6],
            }
        ),
    )
    _write_json(
        res / "sentiment_panel_report.json",
        {
            "scope_rows": 779754,
            "scope_hashes": 703208,
            "variants": {
                "max3": {"n_extra": 231062, "finbert_hours_at_rate": 1.28},
                "nofilter": {"n_extra": 381512, "finbert_hours_at_rate": 2.12},
            },
            "canonical": {
                "duplicates_dropped": 195,
                "missing_scores": {"finbert": 0, "lm": 0, "lm_headline": 0},
                "n_tickers": 680,
                "abn_sd_zero": {"finbert": 0, "lm": 658, "lm_headline": 704},
                "share_abn_nan_dev": {"finbert": 0.018, "lm": 0.020, "lm_headline": 0.020},
                "share_member_dev": {"finbert": 0.981, "lm": 0.981, "lm_headline": 0.981},
            },
            "foreign_segments": {
                "rows_dropped": 1234,
                "by_ticker": {"BHF": 1000, "CARR": 234},
                "spans": [],
            },
        },
    )
    _write_json(
        res / "sentiment_panel_shift_report.json",
        {"shift": {"rows_shifted": 146158, "duplicates_dropped": 203}},
    )
    rh = []
    for src, years in ((ALL_EXT, range(2010, 2021)), (NASDAQ, range(2010, 2024))):
        for y in years:
            rh.append(("removed", "joint", src, y, 100, 55, 3))
    rh.append(("coverage", "", "", np.nan, np.nan, np.nan, np.nan))
    rep = pd.DataFrame(
        rh,
        columns=[
            "section",
            "counting",
            "source_file",
            "year",
            "rows_in",
            "rows_removed",
            "rows_rescued",
        ],
    )
    rep["metric"] = np.where(rep["section"] == "coverage", "median_trailing_news_days", "")
    rep["value"] = np.where(rep["section"] == "coverage", 45.0, np.nan)
    _write_csv(res / "repeated_headlines.csv", rep)
    _write_csv(
        res / "tz_audit" / "date_only_reaction.csv",
        pd.DataFrame(
            {
                "pattern": ["moves", "moves"],
                "source_file": [ALL_EXT, NASDAQ],
                "period": ["all", "2009-2019"],
                "n_dedup": [19000, 6300],
                "hit_dm1": [0.587, 0.606],
                "hit_d": [0.612, 0.592],
                "hit_dp1": [0.508, 0.521],
            }
        ),
    )
    _write_csv(
        res / "tz_audit" / "time_precision.csv",
        pd.DataFrame(
            {
                "source_file": [ALL_EXT, NASDAQ, NASDAQ],
                "year": [2015, 2015, 2022],
                "n": [100, 100, 50],
                "n_date_only": [99, 98, 0],
            }
        ),
    )
    _write_json(
        res / "ingest_prices_report.json",
        {
            "rows_read": 1000,
            "rows_rejected_nonpositive": 13,
            "rows_open_set_nan": 7,
            "rows_rejected_nan": 1,
            "rows_written": 986,
        },
    )
    _write_csv(
        res / "price_extension.csv",
        pd.DataFrame(
            {
                "ticker": ["A", "B", "C"],
                "status": ["extended", "missing_on_yahoo", "not_needed"],
                "n_rows_added": [378, 0, 0],
            }
        ),
    )
    _write_csv(res / "jump_flags.csv", pd.DataFrame({"ticker": ["A", "A", "B"], "date": ["d"] * 3}))
    _write_csv(
        res / "jump_reference_mismatch.csv",
        pd.DataFrame(
            {"ticker": ["TT"], "n_compared": [3272], "n_flagged": [888], "flag_rate": [0.27]}
        ),
    )
    _write_csv(res / "jump_check_missing.csv", pd.DataFrame({"ticker": ["ABMD", "AES"]}))
    return res


def _render(tmp_path: Path) -> tuple[str, Path]:
    res = _fixture_results(tmp_path)
    out = tmp_path / "reports" / "scoring_audit.md"
    fig_dir = tmp_path / "reports" / "figures" / "scoring"
    sr.render_scoring_report(res, out, fig_dir, git_commit="abc1234", config_hash="cfg123")
    return out.read_text(encoding="utf-8"), fig_dir


def test_render_has_all_sections_and_figures(tmp_path):
    md, fig_dir = _render(tmp_path)
    headings = re.findall(r"^## (.+)$", md, flags=re.M)
    assert headings == sr.SECTION_TITLES
    for name in sr.FIG_NAMES.values():
        assert (fig_dir / name).is_file()
        assert f"figures/scoring/{name}" in md
    assert "development" in md.lower() and "2022-01-01" in md


def test_render_has_no_holdout_or_return_figures(tmp_path):
    md, _ = _render(tmp_path)
    assert "0.123" not in md  # the planted 2022 agreement row
    assert not re.search(r"\|\s*202[23]\s*\|", md)  # no holdout-year table rows
    # Task 6 hit rates are return-based: only the peak offset (a word) is reported.
    for hit in ("0.587", "0.612", "0.606", "0.592", "0.508", "0.521"):
        assert hit not in md
    assert "ret_" not in md
    assert "658" not in md  # abn_sd_zero of the build report counts holdout rows too


def test_render_reports_key_numbers(tmp_path):
    md, _ = _render(tmp_path)
    for text in ("703,208", "600,348", "779,754", "146,158", "203", "2.4e-06", "0.892"):
        assert text in md
    assert "max |abn_score| 71.0" in md  # from scoring_abn_summary.csv (development)
    assert "ceiling" in md.lower()
    assert "LM is non-zero" in md
    assert "composition" in md
    assert "baseline older than 2 years" in md
    assert "last panel session 2015-02-27" in md  # derived from scoring_panel_coverage.csv
    assert "Largest year-over-year change per source" in md
    assert "1,234 scope rows" in md and "BHF 1,000, CARR 234" in md  # foreign listing segments
    assert "98.1% of development ticker-sessions" in md and "is_member" in md


def test_render_requires_run_keys(tmp_path):
    res = _fixture_results(tmp_path)
    path = res / "scoring_report.json"
    rep = json.loads(path.read_text(encoding="utf-8"))
    del rep["methods"]["finbert"]["threads"]
    path.write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(KeyError, match="threads"):
        sr.render_scoring_report(res, tmp_path / "out.md", tmp_path / "figs")


def test_collect_scoring_inputs_reads_no_prices(tmp_path, monkeypatch):
    import nsa.config
    from nsa.data import loaders
    from nsa.text import scoring

    def forbidden(*a, **k):
        raise AssertionError("collect_scoring_inputs must not read prices or returns")

    for name in ("load_prices", "load_returns", "segment_table"):
        monkeypatch.setattr(loaders, name, forbidden)
    base = nsa.config.load_settings()
    paths = base.paths.model_copy(update={"root": tmp_path, "results": tmp_path / "results"})
    s = base.model_copy(update={"paths": paths})
    panel = _panel(tmp_path).assign(n_headlines=1, abn_score=0.5)
    panel = pd.concat([panel, panel.head(3).assign(session=pd.Timestamp("2022-03-01"))])
    by_src = panel.assign(source_file=ALL_EXT)

    def fake_sentiment(settings, guard, *, variant="daily", truncate=False):
        assert truncate, "the collector must read the development panel only"
        df = by_src if variant == "by_source" else panel
        return guard.truncate(df, "session")

    monkeypatch.setattr(scoring, "load_scope_keyed", lambda settings: (_rows(), set()))
    monkeypatch.setattr(scoring, "scope_rows", lambda settings, keyed, universe, **k: keyed)
    lm, fb = _lm(), _fb()
    monkeypatch.setattr(
        scoring, "load_scores", lambda settings, method, columns=None: lm if method == "lm" else fb
    )
    monkeypatch.setattr(loaders, "load_sentiment", fake_sentiment)
    written = sr.collect_scoring_inputs(s, log=lambda m: None)
    names = sorted(p.name for p in written)
    assert names == sorted(
        [
            "scoring_agreement.csv",
            "scoring_sign_matrix.csv",
            "scoring_distribution.csv",
            "scoring_panel_coverage.csv",
            "scoring_abn_summary.csv",
            "finbert_parity.json",
        ]
    )
    dist = pd.read_csv(tmp_path / "results" / "scoring_distribution.csv")
    assert dist["year"].max() == 2016  # the 2022 headline is dropped
    cov = pd.read_csv(tmp_path / "results" / "scoring_panel_coverage.csv")
    assert cov["year"].max() == 2015  # the 2022 panel rows are dropped


@pytest.mark.parametrize("artifact", sr.REQUIRED_ARTIFACTS)
def test_render_fails_if_an_artifact_is_missing(tmp_path, artifact):
    res = _fixture_results(tmp_path)
    (res / artifact).unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(Path(artifact).name)):
        sr.render_scoring_report(res, tmp_path / "out.md", tmp_path / "figs")


def test_cli_report_scoring_skip_collect_renders_from_results(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import nsa.artifacts
    import nsa.config
    from nsa.cli import app

    res = _fixture_results(tmp_path)
    base = nsa.config.load_settings()
    paths = base.paths.model_copy(
        update={"root": tmp_path, "results": res, "reports": tmp_path / "reports"}
    )
    s = base.model_copy(update={"paths": paths})
    monkeypatch.setattr(nsa.config, "load_settings", lambda: s)
    monkeypatch.setattr(nsa.artifacts, "_git_commit", lambda cwd=None: "def5678")

    def no_collect(*a, **k):
        raise AssertionError("--skip-collect must not read the cache")

    monkeypatch.setattr(sr, "collect_scoring_inputs", no_collect)
    result = CliRunner().invoke(app, ["report", "scoring", "--skip-collect"])
    assert result.exit_code == 0, result.output
    md = (tmp_path / "reports" / "scoring_audit.md").read_text(encoding="utf-8")
    assert "commit `def5678`" in md
    assert (tmp_path / "reports" / "figures" / "scoring" / sr.FIG_NAMES["agreement"]).is_file()
