"""Does a headline name the company it is attached to?

Used by the repeated-headline rescue (:mod:`nsa.text.repeats`): a headline on 2-3 tickers in a
session is kept for a ticker only if its title names that ticker's company, by symbol or by
company name.

**Symbol rule.** The symbol must appear as a whole token in upper case (``AAPL``, ``AAPL's``).
It also matches in the marked forms ``(SYM)``, ``NYSE:SYM``, ``NASDAQ:SYM`` (optional space after
the colon, exchange in any case) and ``$SYM``. Symbols of one or two characters and the symbols in
:data:`COMMON_WORD_SYMBOLS` (English words or common acronyms in upper case, such as ``NOW``,
``ALL``, ``GPS``) match only in the marked forms.

**Name rule.** Company names come from a public ticker -> name table (pinned snapshots of the
datasets/s-and-p-500-companies constituents CSV; config ``sources.sp500_names_commits``). Names
and titles are normalised alike (:func:`normalize_tokens`: accents stripped, casefold, every run
of non-alphanumerics is a separator); legal suffixes and a leading "the" are dropped from names
(:func:`core_name`). The core name matches when all its tokens appear contiguous and in order as
whole tokens of the title. A one-word core name only counts if it is in
:data:`SINGLE_WORD_NAMES`; other one-word names (Target, Gap, Ball, Visa, ...) need the symbol
rule. One symbol may carry several names (renames, symbol reuse across snapshots): any of them
matches.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import pandas as pd

# Upper-case symbols that are English words or common acronyms: bare tokens are ambiguous
# (all-caps titles, "GPS", "USB", "PEG ratio"), so they match only in marked forms. Chosen by
# reading the development member symbols of 3+ characters; 1-2 character symbols are always
# restricted and need not be listed (the one-letter ones are kept as documentation).
COMMON_WORD_SYMBOLS: frozenset[str] = frozenset(
    """
    A C D F J K L O T V X IT ON
    ADS AES AIR ALL AMP ARE BALL BEN BIG BIO CAR CAT COST DISH DOC DOW EVER FANG FAST FOX GAP
    GAS GIS GPS HAS HOG HOT ICE IEX INFO JAVA JOY KEY KEYS KIM LEG LIFE LOW LUV MAC MAN MAR MAS
    MAT MET MIL MON NEWS NOV NOW ONE PEAK PEG PEP POOL REG RIG SEE SIG SUN TAP TECH TEL TIE TRIP
    USB WAT WELL WIN YUM CMS PSA COO
    """.split()
)

# One-word core names allowed to match on their own (324). Built from every one-word core name
# in the pinned name table (367 words), minus 43 that often mean something else in a financial
# headline: aes (encryption standard) and the ordinary English words, places or surnames ace
# apa apache apollo ball beam block booking ca carnival coach coherent cooper discovery dow
# dover everest flex fossil fox gap harris hartford match mosaic nasdaq news noble pall
# patterson pool progressive rowan southern staples tapestry target tko travelers visa waters
# williams. Those companies match by symbol only.
SINGLE_WORD_NAMES: frozenset[str] = frozenset(
    """
    3m abbott abbvie abiomed accenture adm adobe adp aetna aflac airbnb airgas akamai
    albemarle alcoa allegion allergan allstate alphabet altera altria amazon amcor amd
    ameren amerisourcebergen ametek amgen amphenol andeavor ansys anthem aon apple
    applovin aptiv arconic assurant autodesk autonation autozone bemis berkley biogen
    blackrock blackstone boeing borgwarner broadcom bxp carefusion carmax carvana catalent
    caterpillar cbre cbs cdw celanese celgene cencora centene centurylink ceridian cerner
    chevron chubb ciena cigna cintas cisco citigroup clorox cme cognizant coinbase comcast
    comerica conocophillips coopercompanies copart corning corpay corteva costar costco
    coterra coty covidien crh crowdstrike csra csx cummins danaher datadog davita deere
    dell devry dexcom directv disney doordash dowdupont dupont eaton ebay echostar ecolab
    emc emcor enphase ensco entergy eqt equifax equinix etsy evergy everpure eversource
    exelon expedia expeditors exxonmobil f5 facebook factset fastenal fedex firstenergy
    fis fiserv fleetcor flowserve fluor fmc fortinet fortive gamestop gannett garmin
    gartner generac godaddy google halliburton hanesbrands hasbro hca hcp healthpeak
    hershey hess hollyfrontier hologic honeywell hospira hp hubbell humana ibm idex
    illumina incyte insulet intel intercontinentalexchange interpublic intuit invesco
    iqvia jabil kellogg keycorp keysight kkr kla kroger l3harris labcorp leidos lennar
    linde lkq loews lorillard lsi lumentum lyondellbasell macerich mallinckrodt
    marketaxess masco mastercard mattel mccormick mckesson meadwestvaco medtronic merck
    metlife microsoft moderna molex monsanto msci mylan navient netapp netflix newmont
    nielsen nike nisource nordson nordstrom nortonlifelock nucor nvidia nvr okta omnicom
    oneok oracle organon paccar paychex paycom paypal pentair pepco pepsico perkinelmer
    perrigo pfizer ppl praxair priceline prologis ptc pultegroup pvh qorvo qualcomm
    raytheon reddit regeneron resmed revvity rollins rtx safeway saic salesforce sandisk
    scana schlumberger sears sempra servicenow skydance slm solaredge solventum starbucks
    stericycle steris stryker sunoco supermicro symantec synopsys sysco technipfmc tegna
    teleflex teradata teradyne tesla textron tiffany tjx torchmark transdigm transocean
    trimble tripadvisor truist twilio twitter uber udr unitedhealth unum ventas veralto
    verisign verisk verizon vertiv vf viacom viacomcbs viatris vistra vylor wabtec
    walgreen walmart wellpoint welltower westrock weyerhaeuser whirlpool windstream
    workday xerox xilinx xylem yahoo zimmer zoetis
    """.split()
)

# Trailing legal suffixes dropped from company names (longest first), plus a leading "the".
_SUFFIXES: tuple[tuple[str, ...], ...] = tuple(
    sorted(
        [
            ("incorporated",),
            ("inc",),
            ("corporation",),
            ("corp",),
            ("cp",),
            ("company",),
            ("companies",),
            ("co",),
            ("cos",),
            ("limited",),
            ("ltd",),
            ("plc",),
            ("holdings",),
            ("holding",),
            ("group",),
            ("the",),
            ("lp",),
            ("llc",),
            ("n", "v"),
            ("nv",),
            ("s", "a"),
            ("sa",),
            ("com",),
            ("class", "a"),
            ("class", "b"),
            ("class", "c"),
        ],
        key=len,
        reverse=True,
    )
)
_TOKEN = re.compile(r"[a-z0-9]+")
_ALNUM = "A-Za-z0-9"


def normalize_tokens(text: str) -> list[str]:
    """Accent-free, casefolded alphanumeric tokens of ``text``."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _TOKEN.findall(plain.casefold())


def core_name(name: str) -> tuple[str, ...]:
    """Normalised company name without a leading "the" and trailing legal suffixes."""
    tokens = normalize_tokens(name)
    while tokens and tokens[0] == "the":
        tokens = tokens[1:]
    changed = True
    while changed:
        changed = False
        for suffix in _SUFFIXES:
            n = len(suffix)
            if len(tokens) > n and tuple(tokens[-n:]) == suffix:
                tokens = tokens[:-n]
                changed = True
                break
    return tuple(tokens)


def _contains(longer: tuple[str, ...], shorter: tuple[str, ...]) -> bool:
    n = len(shorter)
    return len(longer) > n and any(longer[i : i + n] == shorter for i in range(len(longer) - n + 1))


def shadowing_cores(
    table: dict[str, set[tuple[str, ...]]],
) -> dict[tuple[str, ...], list[tuple[str, ...]]]:
    """``core -> longer cores of the table that contain it`` (e.g. Hewlett Packard ->
    Hewlett Packard Enterprise). Cores without a longer container are omitted."""
    cores = {c for names in table.values() for c in names}
    out: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    for short in cores:
        longer = [c for c in cores if _contains(c, short)]
        if longer:
            out[short] = longer
    return out


def name_in_title(
    title: str,
    cores: Iterable[tuple[str, ...]],
    shadows: dict[tuple[str, ...], list[tuple[str, ...]]] | None = None,
) -> bool:
    """True if any core name appears as contiguous whole tokens of ``title``.

    One-word cores count only if listed in :data:`SINGLE_WORD_NAMES`. A core is skipped when
    a longer core that contains it (``shadows``, from :func:`shadowing_cores`) also appears in
    the title: "Hewlett Packard Enterprise" names HPE, not HPQ ("Hewlett Packard").
    """
    padded = " " + " ".join(normalize_tokens(title)) + " "

    def found(core: tuple[str, ...]) -> bool:
        return " " + " ".join(core) + " " in padded

    for core in cores:
        if not core or (len(core) == 1 and core[0] not in SINGLE_WORD_NAMES):
            continue
        if found(core) and not any(found(c) for c in (shadows or {}).get(core, ())):
            return True
    return False


# Comma list of 3+ upper-case symbols ("CVX, AJG, ADM, BAC, XOM"): round-up headlines.
_LIST_TOKEN = rf"[A-Z][A-Z.]{{0,5}}(?![{_ALNUM}])"
_COMMA_LIST = re.compile(rf"(?<![{_ALNUM}]){_LIST_TOKEN}(?:\s*,\s*{_LIST_TOKEN}){{2,}}")


def symbol_in_comma_list(title: str, symbol: str) -> bool:
    """True if ``symbol`` is a member of a comma list of 3 or more symbols in ``title``."""
    for match in _COMMA_LIST.finditer(title):
        if symbol in {m.strip() for m in match.group(0).split(",")}:
            return True
    return False


@cache
def _symbol_pattern(symbol: str) -> re.Pattern[str]:
    sym = re.escape(symbol)
    marked = rf"\({sym}\)|(?i:nyse|nasdaq):\s*{sym}(?![{_ALNUM}])|\${sym}(?![{_ALNUM}])"
    if len(symbol) <= 2 or symbol in COMMON_WORD_SYMBOLS:
        return re.compile(marked)
    return re.compile(rf"{marked}|(?<![{_ALNUM}.$]){sym}(?![{_ALNUM}])")


def symbol_in_title(title: str, symbol: str) -> bool:
    """True if ``symbol`` appears in ``title`` (see the module docstring for the forms)."""
    return bool(symbol) and _symbol_pattern(symbol).search(title) is not None


def load_name_table(paths: Iterable[Path]) -> dict[str, set[tuple[str, ...]]]:
    """``symbol -> {core names}`` from constituents CSVs (``Symbol`` + ``Name`` or ``Security``).

    Symbols use ``.`` as share-class separator (``BRK-B`` -> ``BRK.B``, as canonical ids do).
    Every snapshot is merged WITHOUT dates: a symbol keeps all its names whatever the headline
    date. In the pinned table all 116 symbols with more than one name were checked: they are
    renames or mergers of the same company, with no unrelated reuse of a symbol. Keying names by
    snapshot date is deferred (see docs/data_notes.md).
    """
    table: dict[str, set[tuple[str, ...]]] = {}
    for path in paths:
        with Path(path).open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = row.get("Name") or row.get("Security") or ""
                symbol = row["Symbol"].strip().replace("-", ".")
                core = core_name(name)
                if symbol and core:
                    table.setdefault(symbol, set()).add(core)
    return table


def title_names_company(rows: pd.DataFrame, table: dict[str, set[tuple[str, ...]]]) -> pd.Series:
    """Per row: does ``title`` name the company of ``ticker_raw`` / ``ticker`` (canonical)?

    Both symbols are tried with the symbol rule, and the names of both in ``table`` with the
    name rule. A symbol that only appears as a member of a comma list of 3+ symbols
    (:func:`symbol_in_comma_list`, a round-up) does not count; the name rule is not affected.
    Longer names of the table shadow names they contain (:func:`name_in_title`). A missing
    title is False.
    """
    shadows = shadowing_cores(table)
    out = []
    for title, raw, canon in zip(rows["title"], rows["ticker_raw"], rows["ticker"], strict=True):
        if not isinstance(title, str):
            out.append(False)
            continue
        symbols = {s for s in (raw, canon) if isinstance(s, str) and s}
        hit = any(symbol_in_title(title, s) and not symbol_in_comma_list(title, s) for s in symbols)
        if not hit:
            cores = set().union(*(table.get(s, set()) for s in symbols))
            hit = name_in_title(title, cores, shadows)
        out.append(hit)
    return pd.Series(out, index=rows.index, dtype=bool)
