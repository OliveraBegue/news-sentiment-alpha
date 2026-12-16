from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from nsa.cli import app
from nsa.data.universe import (
    TickerMap,
    apply_canonical,
    load_constituents,
    members_on,
    members_on_canonical,
    unmatched_tickers,
)

FIXTURE = Path(__file__).parent.parent / "fixtures" / "sp500_sample.csv"
REAL_MAP = Path(__file__).parent.parent.parent / "configs" / "ticker_map.yaml"


@pytest.fixture
def constituents() -> pd.DataFrame:
    return load_constituents(FIXTURE)


@pytest.fixture
def tmap(tmp_path: Path) -> TickerMap:
    path = tmp_path / "map.yaml"
    path.write_text(
        "share_class_separator:\n"
        "  canonical: '.'\n"
        "  variants: ['-', '/', '_']\n"
        "renames:\n"
        "  - {from: FB, to: META, since: 2022-06-09}\n"
        "  - {from: A, to: B, since: 2010-01-01}\n"
        "  - {from: B, to: C, since: 2015-01-01}\n"
        "notes:\n"
        "  BRK.B: no price file\n",
        encoding="utf-8",
    )
    return TickerMap.from_yaml(path)


def test_load_constituents_long_format_and_dedupe(constituents):
    assert list(constituents.columns) == ["date", "ticker_raw"]
    first = constituents[constituents["date"] == pd.Timestamp("2020-01-02")]
    assert sorted(first["ticker_raw"]) == ["AAPL", "BRK.B", "FB", "OLDCO"]  # AAPL once


@pytest.mark.parametrize(
    "body",
    [
        'date,tickers\nnot-a-date,"AAPL"\n',
        "date,tickers\n2020-01-02\n",
        'date,tickers\n2020-01-02,"AAPL",extra\n',
        'date,tickers\n2020-01-02,""\n',
        'date,tickers\n2020-01-02,"AAPL,,MSFT"\n',
        'date,tickers\n2020-01-02,"AAPL"\n2020-01-02,"MSFT"\n',
        'day,tickers\n2020-01-02,"AAPL"\n',
    ],
)
def test_load_constituents_raises_on_malformed(tmp_path, body):
    path = tmp_path / "bad.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        load_constituents(path)


def test_members_on_uses_last_snapshot_before_date(constituents):
    assert members_on(constituents, date(2020, 3, 1)) == {"AAPL", "FB", "BRK.B", "OLDCO"}
    assert members_on(constituents, date(2020, 6, 1)) == {"AAPL", "FB", "BRK.B", "NEWCO"}
    assert members_on(constituents, date(2030, 1, 1)) == {"AAPL", "META", "BRK.B", "NEWCO"}


def test_members_on_before_first_snapshot_raises(constituents):
    with pytest.raises(ValueError, match="before the first snapshot"):
        members_on(constituents, date(2019, 12, 31))


def test_fb_and_meta_map_to_same_canonical(tmap):
    for on in (date(2020, 1, 1), date(2022, 6, 8), date(2022, 6, 9), date(2023, 1, 1)):
        assert tmap.canonical("FB", on) == "META"
        assert tmap.canonical("META", on) == "META"


def test_rename_chain_and_idempotence(tmap):
    on = date(2020, 1, 1)
    assert tmap.canonical("A", on) == "C"
    for t in ("A", "B", "C", "FB", "BRK-B", "XYZ"):
        once = tmap.canonical(t, on)
        assert tmap.canonical(once, on) == once


def test_share_class_normalization(tmap):
    on = date(2020, 1, 1)
    for variant in ("BRK.B", "BRK-B", "BRK/B", "BRK_B"):
        assert tmap.canonical(variant, on) == "BRK.B"
    assert tmap.canonical("GOOGL", on) == "GOOGL"
    assert tmap.canonical("GOOG", on) == "GOOG"


def test_unmapped_ticker_passthrough(tmap):
    assert tmap.canonical("ZZZZ", date(2020, 1, 1)) == "ZZZZ"
    assert tmap.canonical("ABC-WT", date(2020, 1, 1)) == "ABC-WT"  # not a single-letter class


def test_ticker_map_rejects_cycles_and_conflicts(tmp_path):
    for renames in (
        "[{from: A, to: B, since: 2020-01-01}, {from: B, to: A, since: 2021-01-01}]",
        "[{from: A, to: B, since: 2020-01-01}, {from: A, to: C, since: 2021-01-01}]",
        "[{from: A, to: A, since: 2020-01-01}]",
    ):
        path = tmp_path / "m.yaml"
        path.write_text(f"renames: {renames}\n", encoding="utf-8")
        with pytest.raises(ValueError):
            TickerMap.from_yaml(path)


def test_real_ticker_map_loads_and_maps_fb():
    tm = TickerMap.from_yaml(REAL_MAP)
    assert tm.canonical("FB", date(2015, 1, 1)) == "META"
    assert tm.canonical("BRK-B", date(2015, 1, 1)) == "BRK.B"


def test_apply_canonical_adds_ticker_column(tmap):
    df = pd.DataFrame(
        {
            "d": pd.to_datetime(["2020-01-02", "2023-01-02", "2023-01-02"]),
            "ticker_raw": ["FB", "META", "BRK-B"],
        }
    )
    out = apply_canonical(df, "d", ticker_map=tmap)
    assert list(out["ticker"]) == ["META", "META", "BRK.B"]
    assert list(out["ticker_raw"]) == ["FB", "META", "BRK-B"]
    assert "ticker" not in df.columns  # input untouched


def test_unmatched_tickers_columns_and_window(constituents, tmap):
    out = unmatched_tickers(
        constituents,
        price_tickers={"AAPL", "META", "NEWCO"},
        news_counts=pd.DataFrame(
            {
                "ticker_raw": ["AAPL", "FB", "BRK.B", "BRK.B", "OLDCO"],
                "date": pd.to_datetime(
                    ["2021-01-04", "2020-03-02", "2021-01-04", "2019-01-02", "2021-01-04"]
                ),
                "n": [10, 7, 3, 5, 2],
            }
        ),
        ticker_map=tmap,
        start=date(2020, 1, 1),
        end=date(2022, 12, 31),
    )
    assert list(out.columns) == [
        "ticker",
        "in_constituents",
        "in_prices",
        "in_news",
        "n_news",
        "first_member_date",
        "last_member_date",
        "note",
    ]
    by = out.set_index("ticker")
    # FB is canonicalised to META, which is in prices and (via FB) in news: matched, absent.
    assert "FB" not in by.index and "AAPL" not in by.index
    assert not by.loc["BRK.B", "in_prices"]
    assert by.loc["BRK.B", "note"] == "no price file"
    assert by.loc["BRK.B", "in_news"] and by.loc["BRK.B", "n_news"] == 3
    # News outside the membership window (OLDCO 2021, BRK.B 2019) is not coverage.
    assert not by.loc["OLDCO", "in_news"] and by.loc["OLDCO", "n_news"] == 0
    assert by.loc["OLDCO", "first_member_date"] == date(2020, 1, 2)
    assert by.loc["OLDCO", "last_member_date"] == date(2020, 5, 31)
    assert by.loc["NEWCO", "last_member_date"] == date(2022, 12, 31)


def test_unmatched_tickers_cli(tmp_path, monkeypatch):
    from nsa import config as nsa_config
    from nsa.data.download import SP500_FILENAME

    real = nsa_config.load_settings()
    paths = real.paths.model_copy(
        update={
            "raw": tmp_path / "raw",
            "processed": tmp_path / "processed",
            "results": tmp_path / "results",
        }
    )
    settings = real.model_copy(update={"paths": paths})
    monkeypatch.setattr(nsa_config, "load_settings", lambda *a, **k: settings)
    (paths.raw / "sp500").mkdir(parents=True)
    (paths.raw / "sp500" / SP500_FILENAME).write_text(FIXTURE.read_text(encoding="utf-8"))
    (paths.processed / "prices").mkdir(parents=True)
    (paths.processed / "prices" / "AAPL.parquet").write_bytes(b"")  # only the stem is used
    news = paths.processed / "news" / "year=2020"
    news.mkdir(parents=True)
    pd.DataFrame(
        {
            "ticker_raw": ["AAPL", "AAPL", "OLDCO"],
            "ts_source": pd.to_datetime(["2020-02-03", "2020-02-03", "2020-02-03"]),
        }
    ).to_parquet(news / "a.parquet")

    result = CliRunner().invoke(app, ["data", "unmatched-tickers"])
    assert result.exit_code == 0, result.output
    out = pd.read_csv(paths.results / "unmatched_tickers.csv")
    assert list(out.columns)[:2] == ["ticker", "in_constituents"]
    row = out.set_index("ticker").loc["OLDCO"]
    assert row["n_news"] == 1 and not row["in_prices"]
    assert "AAPL" not in set(out["ticker"])
    assert (paths.results / "unmatched_tickers.csv.meta.json").is_file()


def test_canonical_is_case_insensitive(tmap):
    on = date(2020, 1, 1)
    assert tmap.canonical("nvda", on) == "NVDA"
    assert tmap.canonical(" fb ", on) == "META"
    assert tmap.canonical("brk-b", on) == "BRK.B"
    assert tmap.canonical(tmap.canonical("brk-b", on), on) == "BRK.B"


def test_members_on_canonical_collapses_duplicates(tmp_path, tmap):
    path = tmp_path / "dup.csv"
    path.write_text('date,tickers\n2016-01-04,"KORS,CPRI,AAPL"\n', encoding="utf-8")
    cons = load_constituents(path)
    tm = TickerMap(
        renames={"KORS": "CPRI"}, since={}, class_separator=".", class_variants=("-", "/", "_")
    )
    assert members_on(cons, date(2016, 1, 4)) == {"KORS", "CPRI", "AAPL"}
    assert members_on_canonical(cons, date(2016, 1, 4), tm) == {"CPRI", "AAPL"}
    assert members_on_canonical(load_constituents(FIXTURE), date(2020, 3, 1), tmap) == {
        "AAPL",
        "META",
        "BRK.B",
        "OLDCO",
    }
