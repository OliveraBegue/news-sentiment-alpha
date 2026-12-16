import pandas as pd
import pytest

from nsa.text.names import (
    COMMON_WORD_SYMBOLS,
    SINGLE_WORD_NAMES,
    core_name,
    load_name_table,
    name_in_title,
    normalize_tokens,
    symbol_in_comma_list,
    symbol_in_title,
    title_names_company,
)


def test_normalize_tokens_casefold_accents_punctuation():
    assert normalize_tokens("The Estée Lauder Cos., Inc.") == [
        "the",
        "estee",
        "lauder",
        "cos",
        "inc",
    ]
    assert normalize_tokens("Kroger's Q3") == ["kroger", "s", "q3"]


@pytest.mark.parametrize(
    ("name", "core"),
    [
        ("Apple Inc.", ("apple",)),
        ("Coca-Cola Company (The)", ("coca", "cola")),
        ("J.M. Smucker Company (The)", ("j", "m", "smucker")),
        ("Alphabet Inc Class A", ("alphabet",)),
        ("Williams Cos.", ("williams",)),
        ("Bank of America Corp", ("bank", "of", "america")),
        ("NXP Semiconductors N.V.", ("nxp", "semiconductors")),
        ("Salesforce.com", ("salesforce",)),
        ("Brown & Brown, Inc.", ("brown", "brown")),
        ("Berkshire Hathaway Holdings Group", ("berkshire", "hathaway")),
    ],
)
def test_core_name_drops_legal_suffixes(name, core):
    assert core_name(name) == core


def test_name_in_title_whole_tokens_in_order():
    assert name_in_title("Coca-Cola Beats Estimates", [("coca", "cola")])
    assert name_in_title("Why no one is eating Kroger's lunch", [("kroger",)])
    assert not name_in_title("Cola wars: Coca rises", [("coca", "cola")])
    assert not name_in_title("Pineapple prices jump", [("apple",)])
    assert name_in_title("M&T Bank tops estimates", [("m", "t", "bank")])


def test_single_word_name_needs_allow_list():
    assert "apple" in SINGLE_WORD_NAMES
    for word in ("target", "gap", "ball", "visa"):
        assert word not in SINGLE_WORD_NAMES
    assert name_in_title("Apple unveils new iPhone", [("apple",)])
    assert not name_in_title("Retailers miss their target", [("target",)])
    # Multi-word cores are not restricted by the list.
    assert name_in_title("Target Hospitality expands", [("target", "hospitality")])


def test_symbol_whole_token_uppercase():
    assert symbol_in_title("AAPL Rises After Earnings", "AAPL")
    assert symbol_in_title("Why AAPL's rally matters", "AAPL")
    assert not symbol_in_title("Aapl rises", "AAPL")
    assert not symbol_in_title("AAPLX fund", "AAPL")
    assert symbol_in_title("Berkshire (BRK.B) buys", "BRK.B")


@pytest.mark.parametrize(
    "title",
    [
        "AT&T (T) Q2 earnings",
        "Deal for NYSE:T approved",
        "NYSE: T falls",
        "Apple NASDAQ:AAPL and $T",
        "Watch $T today",
    ],
)
def test_short_symbol_only_in_marked_forms(title):
    assert symbol_in_title(title, "T")


@pytest.mark.parametrize(
    ("title", "sym"),
    [
        ("T-Mobile and T rates", "T"),
        ("IT spending rises", "IT"),
        ("WHAT IS NOW THE BEST BUY", "NOW"),
        ("ALL STOCKS FALL", "ALL"),
        ("A Look at Markets", "A"),
    ],
)
def test_short_or_common_symbol_bare_token_rejected(title, sym):
    assert sym in COMMON_WORD_SYMBOLS or len(sym) <= 2
    assert not symbol_in_title(title, sym)


def test_common_word_symbols_listed():
    for sym in ("ALL", "ARE", "KEY", "NOW", "SEE", "CAT", "LOW", "HAS", "PEAK", "FAST"):
        assert sym in COMMON_WORD_SYMBOLS


def test_load_name_table_unions_snapshots(tmp_path):
    old = tmp_path / "a.csv"
    old.write_text("Symbol,Name,Sector\nFB,Facebook Inc.,IT\nBRK-B,Berkshire Hathaway,F\n", "utf-8")
    new = tmp_path / "b.csv"
    new.write_text(
        "Symbol,Security,GICS Sector\nMETA,Meta Platforms,CS\nFB,Facebook,IT\n", encoding="utf-8"
    )
    table = load_name_table([old, new])
    assert table["FB"] == {("facebook",)}
    assert table["META"] == {("meta", "platforms")}
    assert table["BRK.B"] == {("berkshire", "hathaway")}


def test_title_names_company_uses_raw_and_canonical_symbols():
    table = {"META": {("meta", "platforms")}, "FB": {("facebook",)}, "XOM": {("exxon", "mobil")}}
    rows = pd.DataFrame(
        {
            "title": [
                "Facebook (FB) Hits Record",  # raw symbol and name
                "Meta Platforms to cut jobs",  # canonical name
                "Oil majors rally; Chevron leads",  # neither
                "Exxon Mobil beats",  # name
                "Analysts on tech",  # no name in the table, symbol absent
                "IBM shares slide",  # symbol only (no name in the table)
                None,  # missing title
            ],
            "ticker_raw": ["FB", "FB", "XOM", "XOM", "IBM", "IBM", "IBM"],
            "ticker": ["META", "META", "XOM", "XOM", "IBM2", "IBM", "IBM"],
        }
    )
    got = title_names_company(rows, table)
    assert got.tolist() == [True, True, False, True, False, True, False]
    assert got.index.equals(rows.index)


def test_minor_word_list_updates():
    assert "aes" not in SINGLE_WORD_NAMES
    for sym in ("CMS", "PSA", "COO"):
        assert sym in COMMON_WORD_SYMBOLS


@pytest.mark.parametrize(
    ("title", "sym", "listed"),
    [
        ("Daily Dividend Report: CVX, AJG, ADM, BAC, XOM", "XOM", True),
        ("Financial Sector Update for 06/05/2018: FRC,NTRS,MKTX", "MKTX", True),
        ("Construction Stock Q1 Earnings Due on May 3: FLR, PWR & MDC", "PWR", False),
        ("AAPL, MSFT deal talk", "AAPL", False),
        ("CVX, AJG, ADM lead; XOM lags", "XOM", False),  # XOM is not a list member
        ("AAPL, MSFT, Google team up", "AAPL", False),  # "Google" is not a symbol
    ],
)
def test_symbol_in_comma_list(title, sym, listed):
    assert symbol_in_comma_list(title, sym) is listed


def test_comma_list_round_up_not_rescued_by_symbol():
    table = {"XOM": {("exxon", "mobil")}, "AAPL": {("apple",)}}
    rows = pd.DataFrame(
        {
            "title": [
                "Daily Dividend Report: CVX, AJG, ADM, BAC, XOM",
                "AAPL, MSFT deal talk",
                "Exxon Mobil leads: CVX, BP, XOM",  # name rescue is not affected by lists
            ],
            "ticker_raw": ["XOM", "AAPL", "XOM"],
            "ticker": ["XOM", "AAPL", "XOM"],
        }
    )
    assert title_names_company(rows, table).tolist() == [False, True, True]


def test_longer_name_in_table_shadows_shorter_one():
    table = {
        "HPQ": {("hewlett", "packard")},
        "HPE": {("hewlett", "packard", "enterprise")},
    }
    rows = pd.DataFrame(
        {
            "title": ["Hewlett Packard Enterprise cuts jobs", "Hewlett Packard beats"] * 2,
            "ticker_raw": ["HPQ", "HPQ", "HPE", "HPE"],
            "ticker": ["HPQ", "HPQ", "HPE", "HPE"],
        }
    )
    assert title_names_company(rows, table).tolist() == [False, True, True, False]
