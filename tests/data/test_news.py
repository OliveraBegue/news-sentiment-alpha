"""News ingestion: CSV -> year-partitioned Parquet, with full row accounting."""

import hashlib
import json
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from nsa.data.news import (
    IngestReport,
    headline_hash,
    ingest_news,
    manifest_download_date,
    normalize_title,
)
from nsa.data.schemas import NewsSchema

FIX = Path(__file__).resolve().parents[1] / "fixtures"
ALL_EXT = FIX / "fnspid_all_external_sample.csv"
NASDAQ = FIX / "fnspid_nasdaq_sample.csv"

TRICKY = [
    "Fed \u2018hikes\u2019   rates",
    "\u201cQuoted\u201d \u2019s",
    "\tTabs\tand   spaces\t",
    "  LEADING and trailing  ",
    "Caf\u00e9 \u00c9T\u00c9 \u00dcber",
    "already normal",
    "",
]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("news") / "processed"
    rep = ingest_news([ALL_EXT, NASDAQ], out)
    return rep, out


def _read(out: Path) -> pd.DataFrame:
    return pd.read_parquet(out)


def test_normalize_title_cases():
    assert normalize_title("Fed \u2018hikes\u2019   rates") == "fed 'hikes' rates"
    assert normalize_title("\u201cQuoted\u201d") == '"quoted"'
    assert normalize_title("\tA\tB  ") == "a b"
    assert normalize_title("  Caf\u00e9 \u00c9T\u00c9 ") == "caf\u00e9 \u00e9t\u00e9"
    assert normalize_title("   ") == ""


def test_headline_hash_matches_sha1_utf8():
    for t in TRICKY:
        n = normalize_title(t)
        assert headline_hash(n) == hashlib.sha1(n.encode("utf-8")).hexdigest()


def test_sql_hash_and_python_hash_agree_for_non_ascii():
    n = normalize_title("Caf\u00e9 \u00c9T\u00c9 \u00dcber \u2019x\u2019")
    sql = duckdb.sql("SELECT sha1(?)", params=[n]).fetchall()[0][0]
    assert sql == headline_hash(n)


def test_ingest_counts_match(result):
    rep, _ = result
    assert rep.rows_read == 54
    assert rep.rows_rejected_csv == 1  # malformed row (too many columns)
    assert rep.rows_rejected_bad_format == 2  # 'not-a-date' and a date-only value
    assert rep.rows_rejected_date == 0  # no parsed date is outside the valid range
    assert rep.rows_rejected == 3
    assert rep.rows_null_ticker == 1
    assert rep.rows_empty_title == 1
    assert rep.rows_duplicate == 2  # one in-file exact dup + one cross-file dup
    assert rep.rows_written == 47
    assert rep.rows_written == (
        rep.rows_read
        - rep.rows_rejected
        - rep.rows_null_ticker
        - rep.rows_empty_title
        - rep.rows_duplicate
    )


def test_by_file_uses_file_names(result):
    rep, _ = result
    assert rep.by_file == {ALL_EXT.name: 24, NASDAQ.name: 23}


def test_multiline_article_does_not_break_rows(result):
    _, out = result
    df = _read(out)
    nas = df[df.source_file == NASDAQ.name]
    assert len(nas) == 23
    assert nas.ticker_raw.isin({"AAPL", "NVDA", "AMD", "RMS"}).all()
    assert (nas.title_norm != "").all()


def test_same_title_different_ticker_kept(result):
    _, out = result
    df = _read(out)
    shared = df[df.title_norm == "shared headline"]
    assert sorted(shared.ticker_raw) == ["AAPL", "MSFT"]  # AAPL from file 1 only
    same = df[df.title_norm == "same story other ticker"]
    assert sorted(same.ticker_raw) == ["AAPL", "NVDA"]


def test_cross_file_duplicate_counted_once(result):
    _, out = result
    df = _read(out)
    aapl = df[(df.title_norm == "shared headline") & (df.ticker_raw == "AAPL")]
    assert len(aapl) == 1
    assert aapl.source_file.iloc[0] == ALL_EXT.name


def test_output_validates_schema(result):
    _, out = result
    df = _read(out).drop(columns="year")
    NewsSchema.validate(df)
    assert df.publisher.isna().sum() >= 2
    cafe = df[df.title_norm.str.startswith("caf")].iloc[0]
    assert cafe.title_norm == 'caf\u00e9 "ouverture" \u00e9t\u00e9'
    assert cafe.headline_hash == hashlib.sha1(cafe.title_norm.encode()).hexdigest()


def test_partitioned_by_year(result):
    _, out = result
    years = sorted(p.name for p in out.glob("year=*"))
    assert years == ["year=2020", "year=2021", "year=2022", "year=2023"]
    df = _read(out)
    assert (df.ts_source.dt.year.astype(int) == df.year.astype(int)).all()


def test_report_json_roundtrip(result, tmp_path):
    rep, _ = result
    p = tmp_path / "r" / "report.json"
    rep.save(p)
    assert IngestReport(**json.loads(p.read_text())) == rep


def test_rerun_is_idempotent(tmp_path):
    out = tmp_path / "o"
    a = ingest_news([ALL_EXT, NASDAQ], out)
    b = ingest_news([ALL_EXT, NASDAQ], out)
    assert a == b
    assert len(_read(out)) == 47


def test_nasdaq_index_diagnostic(result):
    rep, _ = result
    assert rep.nasdaq_index_max_plus_one == 24
    assert rep.nasdaq_index_n_distinct == 24


def test_index_diagnostic_absent_without_column(tmp_path):
    rep = ingest_news([ALL_EXT], tmp_path / "o")
    assert rep.nasdaq_index_max_plus_one is None
    assert rep.nasdaq_index_n_distinct is None


def test_many_buffer_boundaries_keep_exact_counts(tmp_path):
    """Multiline quoted articles across many tiny scan buffers must not lose or merge rows."""
    header = "Unnamed: 0,Date,Article_title,Stock_symbol,Url,Publisher,Author,Article,Lsa_summary"
    para = 'Paragraph, with comma and ""quotes"" here.\n\nSecond\nthird line, ""q"" end. ' * 25
    n = 400
    lines = [header]
    for i in range(n):
        lines.append(
            f'{i}.0,2023-05-{i % 28 + 1:02d} 10:00:00 UTC,Story {i},T{i % 7},u{i},P,,"{para}",'
        )
    path = tmp_path / "big.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert path.stat().st_size > 400_000
    rep = ingest_news([path], tmp_path / "o", buffer_size=32_768)
    assert (rep.rows_read, rep.rows_rejected, rep.rows_written) == (n, 0, n)
    assert rep.nasdaq_index_max_plus_one == n
    assert rep.nasdaq_index_n_distinct == n
    assert len(pd.read_parquet(tmp_path / "o")) == n


def _csv(path: Path, dates: list[str]) -> Path:
    lines = ["Date,Article_title,Stock_symbol,Url,Publisher"]
    lines += [f"{d},Story {i},AAPL,u{i},P" for i, d in enumerate(dates)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_epoch_date_rejected_at_ingest(tmp_path):
    src = _csv(tmp_path / "a.csv", ["1969-12-31 00:00:00 UTC", "2020-01-02 10:00:00 UTC"])
    rep = ingest_news([src], tmp_path / "o")
    assert rep.rows_rejected_date == 1
    assert rep.rows_written == 1
    assert pd.read_parquet(tmp_path / "o").ts_source.dt.year.tolist() == [2020]


def test_future_date_rejected(tmp_path):
    src = _csv(
        tmp_path / "a.csv",
        ["2020-01-02 10:00:00 UTC", "2024-01-09 10:00:00 UTC", "2024-01-10 00:00:00 UTC"],
    )
    rep = ingest_news([src], tmp_path / "o", valid_to=date(2024, 1, 9))
    assert rep.rows_rejected_date == 1  # 2024-01-10 is after valid_to; 2024-01-09 is kept
    assert rep.rows_written == 2
    rep = ingest_news([src], tmp_path / "o2")  # no upper bound by default
    assert rep.rows_rejected_date == 0 and rep.rows_written == 3


def test_null_ticker_takes_precedence_over_date_range(tmp_path):
    src = tmp_path / "a.csv"
    src.write_text(
        "Date,Article_title,Stock_symbol,Url,Publisher\n"
        "1969-12-31 00:00:00 UTC,Epoch story,,u0,P\n"
        "2020-01-02 10:00:00 UTC,Good story,AAPL,u1,P\n",
        encoding="utf-8",
    )
    rep = ingest_news([src], tmp_path / "o")
    assert rep.rows_null_ticker == 1
    assert rep.rows_rejected_date == 0  # a row without ticker is never a date reject
    assert rep.rows_rejected_bad_format == 0
    assert rep.rows_written == 1


def test_unparseable_timestamp_is_bad_format_not_date(tmp_path):
    src = _csv(tmp_path / "a.csv", ["2020-01-02", "2020-01-02 10:00:00 UTC"])
    rep = ingest_news([src], tmp_path / "o")
    assert (rep.rows_rejected_bad_format, rep.rows_rejected_date) == (1, 0)
    assert rep.rows_rejected == 1 and rep.rows_written == 1


def test_valid_from_boundary(tmp_path):
    src = _csv(tmp_path / "a.csv", ["2008-12-31 23:59:59 UTC", "2009-01-01 00:00:00 UTC"])
    rep = ingest_news([src], tmp_path / "o")
    assert rep.rows_rejected_date == 1
    kept = pd.read_parquet(tmp_path / "o").ts_source.tolist()
    assert kept == [pd.Timestamp("2009-01-01 00:00:00")]


def test_manifest_download_date(tmp_path):
    assert manifest_download_date(tmp_path) is None
    (tmp_path / "MANIFEST.json").write_text(
        json.dumps(
            [
                {
                    "file": "fnspid/Stock_news/All_external.csv",
                    "downloaded_at": "2026-11-30T22:07:32+00:00",
                },
                {
                    "file": "fnspid/Stock_news/nasdaq_exteral_data.csv",
                    "downloaded_at": "2026-12-01T01:00:00+00:00",
                },
                {"file": "sp500/x.csv", "downloaded_at": "2030-01-01T00:00:00+00:00"},
            ]
        ),
        encoding="utf-8",
    )
    assert manifest_download_date(tmp_path) == date(2026, 12, 1)
