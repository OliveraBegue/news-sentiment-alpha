import json
import re
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from nsa.config import load_settings
from nsa.reporting.data_audit import SECTION_TITLES, collect_audit_inputs, render_data_audit


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _fixture_results(root: Path) -> tuple[Path, Path, Path]:
    """Build a small synthetic results/ directory plus MANIFEST.json and ticker map."""
    res = root / "results"
    (res / "tz_audit").mkdir(parents=True)
    (res / "ingest_news_report.json").write_text(
        json.dumps(
            {
                "rows_read": 100,
                "rows_rejected": 5,
                "rows_rejected_csv": 1,
                "rows_rejected_bad_format": 3,
                "rows_rejected_date": 1,
                "rows_null_ticker": 35,
                "rows_empty_title": 0,
                "rows_duplicate": 10,
                "rows_written": 50,
                "by_file": {"All_external.csv": 30, "nasdaq_exteral_data.csv": 20},
                "nasdaq_index_max_plus_one": 25,
                "nasdaq_index_n_distinct": 25,
            }
        )
    )
    (res / "ingest_prices_report.json").write_text(
        json.dumps(
            {
                "files_read": 4,
                "files_skipped": 0,
                "members_ignored": 2,
                "skipped_files": [],
                "tickers_empty": ["ZZZW"],
                "rows_read": 1000,
                "rows_rejected_nonpositive": 30,
                "rows_open_set_nan": 7,
                "rows_rejected_duplicate_date": 0,
                "rows_rejected_nan": 1,
                "rows_written": 969,
                "tickers_written": 3,
            }
        )
    )
    _write_csv(
        res / "tz_audit" / "time_precision.csv",
        pd.DataFrame(
            {
                "source_file": ["All_external.csv", "nasdaq_exteral_data.csv"],
                "year": [2015, 2015],
                "n": [100, 50],
                "n_date_only": [98, 50],
                "frac_date_only": [0.98, 1.0],
            }
        ),
    )
    _write_csv(
        res / "tz_audit" / "hour_histogram.csv",
        pd.DataFrame({"hour": range(24), "All_external.csv": [1] * 24}),
    )
    _write_csv(
        res / "tz_audit" / "reaction_test.csv",
        pd.DataFrame(
            {
                "tz": ["UTC", "America/New_York"],
                "n_candidates": [20, 20],
                "n_out_of_price_range": [0, 0],
                "n_tickers_absent": [2, 2],
                "n_assigned": [20, 20],
                "n_dedup": [20, 20],
                "n_unmatched": [3, 3],
                "n_zero_or_nan_ret": [1, 1],
                "n": [14, 14],
                "hit_rate_same": [0.8, 0.8],
                "n_prev": [14, 14],
                "hit_rate_prev": [0.5, 0.5],
            }
        ),
    )
    xcheck = pd.DataFrame(
        {
            "ticker_raw": ["AAA", "BBB"],
            "n_overlap": [100, 90],
            "return_corr": [0.999, 0.95],
            "max_abs_ret_diff": [0.01, 0.2],
            "n_days_abs_diff_gt_1pct": [0, 2],
            "n_sampled": [3, 3],
            "n_missing": [1, 1],
        }
    )
    _write_csv(res / "price_crosscheck.csv", xcheck)
    _write_csv(res / "price_crosscheck_members.csv", xcheck)
    _write_csv(
        res / "unmatched_tickers.csv",
        pd.DataFrame(
            {
                "ticker": ["OLD", "NEWS"],
                "in_constituents": [True, True],
                "in_prices": [False, True],
                "in_news": [True, False],
                "n_news": [12, 0],
                "first_member_date": ["2010-01-01", "2012-01-01"],
                "last_member_date": ["2015-01-01", "2023-12-31"],
                "note": [None, None],
            }
        ),
    )
    _write_csv(
        res / "price_rejects.csv",
        pd.DataFrame(
            {
                "ticker_raw": ["OLD", "XYZ", "NN", "XYZ"],
                "year": [1999, 2012, 2012, 2013],
                "reason": ["nonpositive", "nonpositive", "nan", "open_set_nan"],
                "n_rows": [25, 5, 1, 7],
                "n_open_le0": [25, 4, 0, 7],
            }
        ),
    )
    _write_csv(
        res / "megacap_news_by_source.csv",
        pd.DataFrame(
            {
                "ticker": [t for t in ["MSFT", "AAPL", "AMZN", "META"] for _ in range(2)],
                "source_file": ["All_external.csv", "nasdaq_exteral_data.csv"] * 4,
                "n_rows_dev": [0, 10, 5, 1, 3, 2, 4, 0],
                "n_rows_all": [0, 20, 5, 2, 3, 4, 4, 1],
            }
        ),
    )
    _write_csv(
        res / "vendor_splices.csv",
        pd.DataFrame(
            {
                "splice_date": ["2015-01-02", "2020-07-06"],
                "prev_session": ["2014-12-31", "2020-07-02"],
                "n_returns": [534, 413],
                "n_abs_gt_10pct": [23, 111],
                "prev_n_returns": [534, 518],
                "prev_n_abs_gt_10pct": [0, 3],
                "n_files": [587, 587],
            }
        ),
    )
    _write_csv(
        res / "jump_flags.csv",
        pd.DataFrame({"ticker": ["AAA", "AAA", "BBB"], "date": ["2020-01-02"] * 3}),
    )
    _write_csv(
        res / "jump_reference_mismatch.csv",
        pd.DataFrame(
            {"ticker": ["CZR"], "n_compared": [2000], "n_flagged": [956], "flag_rate": [0.478]}
        ),
    )
    _write_csv(
        res / "jump_check_missing.csv",
        pd.DataFrame(
            {
                "ticker": ["XLNX"],
                "yahoo_symbol": ["XLNX"],
                "reason": ["no_yahoo_data"],
                "detail": ["empty: possibly delisted"],
            }
        ),
    )
    _write_csv(
        res / "price_extension.csv",
        pd.DataFrame(
            {
                "ticker": ["GOOGL", "NFLX", "XLNX", "OLD"],
                "status": ["extended", "extended", "missing_on_yahoo", "not_needed"],
                "fnspid_last_date": ["2020-04-01", "2020-06-19", "2020-07-02", "2020-07-02"],
                "join_date": ["2020-04-02", "2020-06-22", None, None],
                "last_added": ["2021-12-31", "2021-12-31", None, None],
                "n_rows_added": [442, 387, 0, 0],
                "snapshot": ["2026-12-02", "2026-12-02", None, None],
                "close_ratio": [0.05, 0.1, None, None],
            }
        ),
    )
    cov = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC", "DDD"],
            "days_member": [300, 300, 100, 300],
            "days_with_news": [150, 30, 50, 0],
            "frac_days_with_news": [0.5, 0.1, 0.5, 0.0],
            "first_news": pd.to_datetime(["2010-01-04", "2010-01-04", "2012-01-03", None]),
            "last_news": pd.to_datetime(["2021-12-30", "2021-12-30", "2012-06-01", None]),
            "frac_days_with_news_all_external": [0.4, 0.1, 0.5, 0.0],
            "frac_days_with_news_nasdaq": [0.2, 0.0, 0.0, 0.0],
        }
    )
    cov.to_parquet(res / "coverage.parquet", index=False)
    _write_csv(
        res / "coverage_by_year.csv",
        pd.DataFrame(
            {
                "year": [2015, 2022],
                "n_member_names": [4, 4],
                "member_days": [1000, 1000],
                "n_headlines_members": [300, 200],
                "frac_member_days_with_news": [0.3, 0.2],
                "frac_member_days_with_news_all_external": [0.25, 0.0],
                "frac_member_days_with_news_nasdaq": [0.1, 0.2],
                "median_names_with_news_per_session": [2.0, 1.0],
            }
        ),
    )
    _write_csv(
        res / "holdout_coverage.csv",
        pd.DataFrame(
            {
                "month": ["2022-01", "2022-02"],
                "n_headlines": [10, 12],
                "n_tickers_with_news": [3, 2],
                "n_headlines_all_external": [0, 0],
                "n_tickers_with_news_all_external": [0, 0],
                "n_headlines_nasdaq": [10, 12],
                "n_tickers_with_news_nasdaq": [3, 2],
            }
        ),
    )
    (res / "gate.json").write_text(
        json.dumps(
            {
                "passed": True,
                "n_eligible": 2,
                "holdout_months_covered": 2,
                "reasons": [],
                "thresholds": {"min_names": 2, "min_frac": 0.3, "min_holdout_months": 2},
                "config_hash": "abc123def456",
            }
        )
    )
    (res / "build_panel_report.json").write_text(
        json.dumps(
            {
                "rows_in": 50,
                "rows_unassigned": 4,
                "rows_assigned": 45,
                "rows_not_member_on_session": 20,
                "n_tickers": 6,
                "n_sessions": 30,
                "date_only_convention": True,
                "sources": {
                    "all_external": "All_external.csv",
                    "nasdaq": "nasdaq_exteral_data.csv",
                },
                "config_hash": "abc123def456",
            }
        )
    )
    _write_csv(
        res / "news_by_year_source.csv",
        pd.DataFrame(
            {
                "year": [2015, 2015, 2022],
                "source_file": ["All_external.csv", "nasdaq_exteral_data.csv"] * 1
                + ["nasdaq_exteral_data.csv"],
                "n_rows": [30, 10, 10],
                "n_distinct_headlines": [20, 8, 2],
            }
        ),
    )
    _write_csv(
        res / "member_price_availability.csv",
        pd.DataFrame({"ticker": ["AAA", "BBB", "CCC", "DDD"], "has_price_file": [1, 1, 0, 1]}),
    )
    (res / "audit_inputs.json").write_text(
        json.dumps(
            {
                "factors": {
                    "columns": ["mkt_rf", "smb", "hml", "rf", "mom"],
                    "first_date": "1926-11-03",
                    "last_date": "2026-09-30",
                    "n_rows": 10,
                },
                "price_files": {"n_files": 3, "n_lowercase_stems": 1},
                "news_date_range": {
                    "All_external.csv": {"first": "2009-01-02", "last": "2020-06-11"},
                    "nasdaq_exteral_data.csv": {"first": "2009-01-05", "last": "2023-12-29"},
                },
            }
        )
    )
    manifest = root / "MANIFEST.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "file": "fnspid/Stock_news/All_external.csv",
                    "source_url_or_repo": "Zihan1004/FNSPID",
                    "revision": "bf9189c41527198897d1af3e17b1a0095279fc45",
                    "sha256": "5d4c018036bd82ca821da71b7a9c0c7db3289642e0fc6f897ea69f4a0c5135c3",
                    "bytes": 5731397037,
                    "downloaded_at": "2026-11-30T22:07:32+00:00",
                },
                *(
                    {
                        "file": f"yahoo/2026-12-02/{t}.parquet",
                        "source_url_or_repo": "yahoo",
                        "revision": "2026-12-02",
                        "sha256": "ab" * 32,
                        "bytes": 30000,
                        "downloaded_at": "2026-12-02T10:00:00+00:00",
                    }
                    for t in ["GOOGL", "NFLX"]
                ),
            ]
        )
    )
    tmap = root / "ticker_map.yaml"
    tmap.write_text(
        "renames:\n  - {from: FB, to: META, since: 2022-06-09}\n"
        "  - {from: KORS, to: CPRI, since: 2018-09-25}\n"
    )
    return res, manifest, tmap


def _render(tmp_path: Path, name: str) -> tuple[str, Path, Path]:
    res, manifest, tmap = _fixture_results(tmp_path / name)
    out_md = tmp_path / name / "reports" / "data_audit.md"
    fig_dir = tmp_path / name / "reports" / "figures" / "data_audit"
    render_data_audit(
        res,
        out_md,
        fig_dir,
        manifest_path=manifest,
        ticker_map_path=tmap,
        git_commit="1234567",
        report_date=date(2026, 12, 1),
    )
    return out_md.read_text(encoding="utf-8"), out_md, fig_dir


def test_render_on_fixture_results(tmp_path):
    text, out_md, fig_dir = _render(tmp_path, "a")
    for title in SECTION_TITLES:
        assert f"## {title}" in text
    assert len(SECTION_TITLES) >= 8
    figures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert len(figures) == 3
    for rel in figures:
        assert (out_md.parent / rel).is_file(), rel
        assert (out_md.parent / rel).resolve().parent == fig_dir.resolve()
    # Footer carries the config hash, the commit and the date.
    assert "abc123def456" in text and "1234567" in text and "2026-12-01" in text
    # Numbers flow from the artifacts, not from constants.
    assert "PASS" in text
    assert "25.0%" in text  # survivorship: 1 of 4 development members has no price file
    assert "MSFT is absent from `All_external.csv`" in text
    assert "META has `nasdaq_exteral_data.csv` rows only from the holdout onward." in text
    # News rejections: one label for all three reasons, format and range reported separately.
    assert "rejected (malformed CSV, bad timestamp, or date outside 2009-01-01..download date)" in (
        text
    )
    assert "bad timestamp format: 3" in text and "date outside the valid range: 1" in text
    assert (
        "on 2020-07-06, 111 of 413 one-session returns exceed 10% in absolute value, against 3 "
        "of 518 on the session before (2020-07-02)" in text
    )
    assert "must never be used to repair returns" in text
    assert (
        "2 of the 3 truncated files that needed it were extended with Yahoo (829 rows, "
        "snapshot 2026-12-02); 1 remain truncated (not on Yahoo: XLNX)" in text
    )
    assert "on 2020-04-01 GOOGL's Yahoo close is 0.05 times FNSPID's" in text
    assert "flags 3 days in 2 tickers" in text and "CZR (47.8% of 2,000 days)" in text
    assert "1 tickers returned nothing from Yahoo" in text
    # Yahoo snapshot files collapse to one manifest row per snapshot.
    assert "`yahoo/2026-12-02/*.parquet` (2 files)" in text and "GOOGL.parquet" not in text


def test_render_raises_when_an_artifact_is_missing(tmp_path):
    res, manifest, tmap = _fixture_results(tmp_path / "m")
    (res / "price_rejects.csv").unlink()
    with pytest.raises(FileNotFoundError, match="price_rejects.csv"):
        render_data_audit(
            res,
            tmp_path / "m" / "out.md",
            tmp_path / "m" / "figs",
            manifest_path=manifest,
            ticker_map_path=tmap,
            report_date=date(2026, 12, 1),
        )
    assert not (tmp_path / "m" / "out.md").exists()


def test_render_is_deterministic(tmp_path):
    text_a, _, _ = _render(tmp_path, "a")
    text_b, _, _ = _render(tmp_path, "b")
    assert text_a == text_b


def test_collect_audit_inputs(tmp_path):
    news = tmp_path / "news" / "year=2015"
    news.mkdir(parents=True)
    pd.DataFrame(
        {
            "ts_source": pd.to_datetime(["2015-01-02", "2015-01-02", "2015-03-01"]),
            "ticker_raw": ["AAA", "FB", "AAA"],
            "headline_hash": ["h1", "h1", "h2"],
            "source_file": ["nasdaq_exteral_data.csv"] * 3,
        }
    ).to_parquet(news / "part.parquet", index=False)
    prices = tmp_path / "prices"
    prices.mkdir()
    for stem in ["AAA", "bbb", "FB"]:
        pd.DataFrame({"date": [pd.Timestamp("2015-01-02")]}).to_parquet(prices / f"{stem}.parquet")
    factors = tmp_path / "factors_daily.parquet"
    pd.DataFrame(
        {"mkt_rf": [0.01, 0.02]}, index=pd.DatetimeIndex(["2015-01-02", "2015-01-05"], name="date")
    ).to_parquet(factors)
    res = tmp_path / "results"
    res.mkdir()
    pd.DataFrame({"ticker": ["AAA", "BBB", "META", "CCC"]}).to_parquet(res / "coverage.parquet")
    tmap = tmp_path / "ticker_map.yaml"
    tmap.write_text("renames:\n  - {from: FB, to: META, since: 2022-06-09}\n")

    collect_audit_inputs(
        tmp_path / "news", prices, factors, res, settings=load_settings(), ticker_map_path=tmap
    )

    by_year = pd.read_csv(res / "news_by_year_source.csv")
    assert by_year.to_dict("records") == [
        {
            "year": 2015,
            "source_file": "nasdaq_exteral_data.csv",
            "n_rows": 3,
            "n_distinct_headlines": 2,
        }
    ]
    avail = pd.read_csv(res / "member_price_availability.csv").set_index("ticker")
    assert avail["has_price_file"].to_dict() == {"AAA": 1, "BBB": 1, "CCC": 0, "META": 1}
    mega = pd.read_csv(res / "megacap_news_by_source.csv")
    meta = mega[mega["ticker"] == "META"].set_index("source_file")
    assert meta.loc["nasdaq_exteral_data.csv", "n_rows_all"] == 1  # FB row mapped to META
    assert set(mega["ticker"]) == {"MSFT", "AAPL", "AMZN", "META"}
    info = json.loads((res / "audit_inputs.json").read_text())
    assert info["price_files"] == {"n_files": 3, "n_lowercase_stems": 1}
    assert {"commit", "config_hash", "written_at"} <= set(info["_meta"])
    for name in ("news_by_year_source", "megacap_news_by_source", "member_price_availability"):
        assert (res / f"{name}.csv.meta.json").is_file(), name
    assert info["factors"]["first_date"] == "2015-01-02"
    assert info["factors"]["n_rows"] == 2
    assert info["headline_ticker_pairs"] == [
        {
            "year": 2015,
            "source_file": "nasdaq_exteral_data.csv",
            "n_rows": 3,
            "n_distinct_headline_ticker": 3,
            "n_distinct_headlines": 2,
        }
    ]


def test_render_omits_parentheses_when_no_ticker_is_empty(tmp_path):
    res, manifest, tmap = _fixture_results(tmp_path / "e")
    rep_path = res / "ingest_prices_report.json"
    rep = json.loads(rep_path.read_text())
    rep["tickers_empty"] = []
    rep_path.write_text(json.dumps(rep))
    out_md = tmp_path / "e" / "out.md"
    render_data_audit(
        res,
        out_md,
        tmp_path / "e" / "figs",
        manifest_path=manifest,
        ticker_map_path=tmap,
        report_date=date(2026, 12, 1),
    )
    text = out_md.read_text(encoding="utf-8")
    assert "0 tickers had no valid row;" in text and "()" not in text
