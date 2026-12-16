# Data notes

## FNSPID daily prices (`Stock_price/full_history.zip`)

Inspected remotely at the pinned revision `bf9189c41527198897d1af3e17b1a0095279fc45`.

- Size about 590 MB; 7693 CSVs at `full_history/<TICKER>.csv`, plus a `full_history/` directory
  entry and macOS junk under `__MACOSX/` (both skipped by ingestion and counted in
  `members_ignored`; `files_skipped` counts only real CSVs that could not be used).
- Header: `date,open,high,low,close,adj close,volume` (note the space in `adj close`, renamed to
  `adj_close`).
- Rows are in DESCENDING date order; ingestion sorts ascending. Data ends 2023-12-28; AAPL
  starts 1980-12-12.
- Values are float strings such as `194.13999938964844`; volume is integer-like.
- `FB.csv` and `TWTR.csv` exist, `META.csv` does not. `LEHMQ` and `ENRNQ` do not exist.
  Neither `BRK-B` nor `BRK.B` exists. Tickers are therefore joined through a canonical id
  (Task 9), not by raw file name.

### Ingestion (`nsa data ingest-prices`)

- The ZIP is read member by member with `zipfile`; nothing is extracted to disk.
- Output: one Parquet file per ticker, `data/processed/prices/<TICKER>.parquet`, ascending by
  date, validated with `PriceSchema`.
- Rejections are counted per reason in `PriceIngestReport` (`results/ingest_prices_report.json`),
  each row under one reason in the order the code applies them: duplicate date (detected on
  parsed dates before any NaN filter; ALL rows of an ambiguous duplicated date are dropped),
  then NaN/unparseable value, then non-positive price (or negative volume).
- Price policy (confirmed 2026-12-01): `open <= 0` keeps the day with `open = NaN`
  (`rows_open_set_nan`; `ret_oc`/`ret_co` are then NaN, `ret_cc` is unaffected);
  `close/high/low/adj_close <= 0` drops that ticker-day (`rows_rejected_nonpositive`). Only a
  missing close/high/low/adj_close/volume/date counts as a "NaN" reject: a missing open does not.
  Nothing is interpolated. `nsa data price-rejects` reports the same categories (plus the
  non-rejecting `open_set_nan` rows).

### Returns

`daily_returns` computes per ticker: `ret_cc = log(adj_close_t / adj_close_{t-1})`;
`ret_oc` and `ret_co` use open/close rescaled by `adj_close / close`, so splits do not create
spurious overnight returns. The first row per ticker is NaN. Gaps in dates are not filled:
`ret_cc` after a missing session still spans the gap, but `gap_sessions` (NYSE sessions strictly
between the previous row and this one, per ticker) is > 0 there and `ret_cc_valid` is False.
Weekends and holidays are not gaps. Rows on non-session dates are kept and flagged
(`on_session = False`). `daily_returns(prices, sessions)` raises on duplicate `(ticker, date)`
and keeps the input index. `ret_co_valid` applies the same rules to the overnight return (and is
also False when the open is missing); both flags are False on non-session rows. Per-member gap
counts for the study window: `nsa data price-gaps` (`results/price_gaps_members.csv`).

`segment_id` numbers listing segments: a new segment starts after more than 20 missed sessions,
and returns are invalid on a segment's first row. A segment is foreign when it overlaps no S&P 500
membership of the canonical ticker while a later segment of the same file does (BHF's 2007-2015
penny stock, CARR's 2017-2018 listing); `load_returns` drops foreign segments by default
(`nsa data listing-segments`, `results/listing_segments.csv`). Lookbacks must count sessions and
stop at a segment start. Foreignness does not depend on whether the holdout is unlocked:
membership is judged over a fixed window ending at `dates.data_end`, and when the rows stop at
the holdout cut a segment still running at the cut counts as running on (fix wave 2026-12-16;
development returns from `load_returns` were compared before and after, 27,482,080 rows,
identical).

### Vendor splices (2015-01-02, 2020-07-06)

FNSPID joins downloads made at different times. On a splice date every file switches adjustment
basis: rows before it carry prices as of an earlier download, rows from it on as of a later one
(AAPL closes at 364.11 on 2020-07-02, unadjusted for its August 2020 4:1 split, and at 93.46 on
2020-07-06; GOOG's 2022 20:1 split and MNST's 2023 2:1 split leak back to 2020-07-06 the same way).
`nsa data vendor-splices` (`results/vendor_splices.csv`) counts, over the development members plus
FAANG, one-session returns above 10% in absolute value: 23 of 534 on 2015-01-02 against 0 of 534
on 2014-12-31, and 111 of 413 on 2020-07-06 against 3 of 518 on 2020-07-02.

Rules:

- The dates are configured in `prices.vendor_splice_dates` (part of the config hash).
  `load_returns` marks `ret_cc` and `ret_co` invalid on them for every file, whether or not Yahoo
  flags the day (`loaders.invalidate_vendor_splices`; any other consumer of `daily_returns`
  output must apply it too). Many files have no Yahoo reference at all.
- Price LEVELS (and probably volume) are on different adjustment bases on either side of a
  splice date. Level-based features (price, dollar volume, moving averages of prices, 52-week
  highs) must not span a splice date.
- `likely_split_k` from the jump check is a diagnostic only. A ratio such as MNST's k=2 on
  2020-07-06 is a later split leaking backwards (look-ahead in the vendor data), so it must never
  be used to repair returns or prices.

### Truncated files and the Yahoo extension (`nsa data extend-prices`)

173 of the 587 price files of development members plus FAANG end in mid-2020 (2020-07-02,
2020-06-19 or 2020-04-01) instead of 2021-12-31, including GOOGL (2020-04-01), NFLX (2020-06-19)
and FB/META (2020-07-02). FNSPID stays the primary source; Yahoo fills the rest (decision
2026-12-02).

- `find_truncated` lists the files of development members (S&P 500 member on some NYSE session
  from `dev_start` to 2021-12-31, constituents file) plus FAANG whose last pre-holdout FNSPID row
  is before 2021-12-31; a file needs extending when the membership (always, for FAANG) lasts
  beyond it. Run of 2026-12-02: 173 truncated, 135 to extend (the other 38 had left the index
  before their file ended).
- `extend_prices` fetches Yahoo daily bars (`auto_adjust=False`) from the FNSPID last day to
  2021-12-31 inclusive, never later (rows from the holdout on are dropped before saving and the
  extension passes `guard.check`). Raw bars are pinned as
  `data/raw/yahoo/<snapshot date>/<SYMBOL>.parquet` with sha256, bytes, source `yahoo` and
  revision = snapshot date in `data/raw/MANIFEST.json` and `results/raw_manifest.json`. A later
  run reuses the latest snapshot whose sha256 still matches, with no network, so the extension
  is reproducible; Yahoo itself is not versioned, so a fresh download may differ.
- A pinned snapshot is reused only if it starts no later than the session after the FNSPID last
  day (otherwise it is fetched again). When a re-download's sha256 differs from the symbol's
  latest entry in the committed `results/raw_manifest.json`, `extend-prices` warns and names the
  ticker and the cause: the pinned snapshot started too late (a longer window, so a different
  file is expected), or else Yahoo revised its history (or the alias changed). Either way the
  extension is no longer the committed one. An identical re-download gives no warning. Truncated files that did not need extending are listed as `not_needed`.
  A ticker listed in `results/jump_reference_mismatch.csv` (e.g. AMCR) is still extended, with
  `reference_mismatch: flags rate X%` in `detail`: its Yahoo bars disagreed with FNSPID on many
  jump-check days, so its Yahoo rows deserve a second look.
- The rows strictly after the FNSPID last day go to `data/processed/prices_ext/<stem>.parquet`
  (same `ticker_raw` as the FNSPID file); `data/processed/prices/` is never modified.
  `load_prices` appends them with `source = "yahoo"` (FNSPID rows: `fnspid`); FNSPID wins on any
  overlap (extension rows on or before the file's last pre-holdout date are dropped; an
  extension left empty raises). `include_extensions=False` gives FNSPID only (the crosschecks, jump check and vendor
  splice count use that).
- Run of 2026-12-03 at the committed aliases (figures regenerate in
  `results/price_extension.csv`, the source of truth): 109 of 135 files needing an extension
  were extended (42,643 rows, all to 2021-12-31; pinned snapshot 2026-12-02, reused without
  network), including GOOGL, NFLX and META, so all five FAANG cover 2017-08..2021-12
  completely; ANTM, ABC and MMC are now extended through their aliases. 26 symbols return
  nothing from Yahoo, mostly companies acquired or renamed since (e.g. ATVI, TWTR, XLNX, CERN,
  CTXS, COG, DISCA/DISCK); they stay truncated.
- **Adjustment basis at the join.** Yahoo's bars are adjusted as of the download (2026), FNSPID's
  as of its own download, so price LEVELS are not comparable across the join. On the FNSPID last
  day (same run; the `close_ratio`/`adj_close_ratio` columns of `results/price_extension.csv`)
  the Yahoo/FNSPID close ratio is 1 for 92 of the 109 files, an exact split ratio for 8 (GOOGL
  1/20, NFLX 1/10, ISRG and SHW 1/3, MCHP, MKC and SRE 1/2, AMCR 5: splits after the join
  leaking back), and a spin-off-like ratio for 9 (BDX, FBHS, HON, ILMN, IP, LB, MMM, O, SPGI);
  the adj_close ratio also carries dividends (median 0.89 of the close ratio). Level-based
  features must not span the join.
- **Join day.** `load_returns` marks `ret_cc` and `ret_co` invalid on each file's first Yahoo row
  (`loaders.invalidate_joins`), whatever the gap count says. Vendor splice dates are FNSPID's and
  are not applied to Yahoo rows. Segments and jump flags apply to the merged file as before
  (Yahoo rows have no jump-check reference: they ARE Yahoo).

### Cross-source check (`nsa data crosscheck-prices`, `nsa data crosscheck-members`)

FNSPID daily returns are compared with yfinance (`auto_adjust=False`) on dates before the
holdout, on two random samples (seed 2026): 30 of all ingested tickers
(`results/price_crosscheck.csv`) and 30 eligible S&P 500 members with a price file
(`results/price_crosscheck_members.csv`). Both files store `n_sampled` and `n_missing`
(tickers yfinance did not return).

Result (real run): all-ticker sample, 16 of 30 not found on yfinance, 14 compared, median
correlation 0.981, mean 0.826; the four lowest (LGOV, IBD, DXD, FLQM) are not development-period
S&P 500 members. Eligible-member sample, 2 of 30 not found, 28 compared, median 0.9985, mean
0.989; the weakest (MNST) has one day whose return differs by 0.693 in log terms, consistent with
a 2:1 split recorded in only one source.

Decision rule (current): FNSPID is the primary price source, judged on eligible members by
median correlation. Switching to yfinance would shrink the universe (16 of 30 random FNSPID
tickers missing there). A split/jump consistency check (flag days where the two sources'
returns differ by more than 1%) is required before returns are used (Plan 2). Figures are
regenerated in `reports/data_audit.md`.

Jump check (`nsa data jump-check`, Plan 2 Task 5): development members plus FAANG, from one year
before `dev_start` to the day before the holdout, against Yahoo. Days where the two sources'
returns differ by more than 1% go to `results/jump_flags.csv`; `load_returns` marks them invalid
by default. Tickers Yahoo does not return are listed in `results/jump_check_missing.csv`;
crosscheck-members matches price files by canonical id (the `FB` file serves META).

- **Reference mismatch.** A ticker with more than 5% of its compared days flagged (and at least
  5 flagged days, so one genuine split in a short overlap does not count) is compared against a
  different security: Yahoo reused the symbol or serves the merged company (first full run: CZR
  956, TT 888, AMCR 475 flagged days). Such tickers go to `results/jump_reference_mismatch.csv`
  (n compared, n flagged, rate) and their flags are NOT written to `jump_flags.csv`, so they
  never delete valid data. Their returns then have no Yahoo check.
- **Slow second pass.** yfinance answers throttled requests with an empty frame ("Data doesn't
  exist for startDate"), which looks like a missing symbol (EA, BK, K... in the first run).
  Every symbol still empty after the chunked pass is asked again alone, with a growing wait
  (`--slow-pause`, 8 s then 16 s). `jump_check_missing.csv` and `price_extension.csv` record
  the reason per ticker (`empty: <yfinance text>` or `error: <exception>`).
  Checked by hand on 2026-12-03: the symbols that stay empty after the slow pass are not
  throttled. `Ticker(sym).history(period="max")` returns 0-2 rows for AVB, EA, EQR, K, HOLX,
  AES, DFS, CTRA..., while AAPL returns its full history in the same minute. Yahoo has dropped
  their history (acquired, taken private or renamed by 2026). BK is served as BNY and PEAK as DOC
  (aliases accepted). The Yahoo check therefore covers fewer tickers each year, and the "missing" list
  of a later re-run can differ (AES appeared in the 2026-12-03 run). Prices still come from
  FNSPID; only their Yahoo cross-check is lost.
- **Yahoo aliases.** Companies Yahoo serves under a later symbol (ANTM -> ELV, ...) are looked
  up through `yahoo_aliases:` in `configs/ticker_map.yaml` (canonical id -> Yahoo symbol; part
  of the config hash). `nsa data yahoo-aliases --propose` measures each candidate (a built-in
  list of renames, old symbols of ticker-map renames of tickers missing on Yahoo, and
  `--candidate T=SYM`) on the FNSPID and Yahoo close-to-close returns of common valid
  pre-holdout days, vendor splice dates excluded (`results/yahoo_alias_candidates.csv`). An
  alias is accepted only when all three hold: at least 60 such days (`n_overlap`); at least 95%
  of them with |FNSPID - Yahoo| <= 1% (`share_within_1pct`); and a Pearson correlation above
  0.99 on the days with |diff| <= 10% (`corr_robust`; `n_outliers` counts the days left out).
  The plain correlation on all days (`corr`) is kept for transparency. The robust form matters
  for PEAK -> DOC (the same company): two FNSPID bad prints on 2019-11-05/06 pull the plain
  correlation below 0.99 although the fit without them is 0.99998. Those two days stay
  invalid in the returns through the jump check. An accepted alias is copied into the map by
  hand with its evidence as a YAML comment. A reused symbol (another company) is rejected by the
  robust correlation, not by the share test: a correlated low-volatility peer can have 96% of
  days within 1% (sd 0.8%, rho 0.8) but its correlation stays far below 0.99. Real same-sector
  pairs (KO/PEP, XOM/CVX, JPM/BAC, ...) fail both legs; sibling share classes (FOXA/FOX 0.96-0.99)
  fail, while GOOGL/GOOG (0.996) would pass: the same issuer, accepted on purpose.
- **One validity rule.** Returns used as data come from `load_returns`, or from `daily_returns`
  output passed through `loaders.apply_return_validity` (source joins, jump flags, vendor
  splice dates). The tz-audit reaction test uses `load_returns`, so an invalid return counts as
  missing there. Only diagnostics of the raw files (jump check, crosschecks, splice counts) use
  unvalidated returns.

## FNSPID news timestamps (`nsa data tz-audit`)

- About 99% of FNSPID timestamps are date-only (exactly 00:00:00); only about 56k pre-holdout rows carry a time (`results/tz_audit/time_precision.csv`).
- The time zone of the remaining timed rows is unidentifiable: the reaction test on "shares are trading higher/lower" headlines ties UTC and America/New_York (n=758, hit_rate_same 0.817 vs hit_rate_prev 0.531, after canonicalising tickers). For `All_external.csv` the stamped date is the publication day (the Nasdaq file, the only holdout source, is tested below with date-only headlines); news stamped D feeds the first session after D to avoid look-ahead.
- Therefore all timestamps are treated as date-only: news stamped D feeds the first session strictly after D. `news.source_tz` is a placeholder, not evidence.

### Date-only reaction test per source (`results/tz_audit/date_only_reaction.csv`)

- Question: does a date-only headline stamped D describe the move of session D−1, D or D+1? The headline sign is compared with `ret_cc` (validated returns, pre-holdout) at each offset. Only date-only rows dated on a trading session enter, deduplicated on (ticker, headline_hash, D). Look-ahead (a stamp earlier than publication) would show up as a D+1 peak.
- Patterns (named groups `up`/`down`; titles matching both directions are dropped as ambiguous):
  - `SHARES_TRADING_PATTERN = shares are trading (higher|lower)`: All_external only (0 matches in the Nasdaq file).
  - `MOVE_PATTERN = \b(?:(?P<up>soars|jumps|surges)|(?P<down>plunges|tumbles|sinks))\b` (case-insensitive, on the title), chosen from the Nasdaq titles. Third-person verbs only, because base forms ("could surge", "a jump") are often nouns or forward-looking; "slides" is excluded because of "Earnings Call Slides" titles. Nasdaq date-only matches before the holdout: 6,722 (2009–2019), 1,241 (2020), 957 (2021), 8,920 in total. All_external: 28,135 (2009–2019) and 1,081 (2020).
- Results (hit rate, Wilson 95% CI in the CSV):

  | pattern | source | period | D−1 | D | D+1 |
  |---|---|---|---|---|---|
  | shares trading | All_external | all (n≈10.4k) | 0.508 | **0.900** | 0.546 |
  | moves | All_external | all (n≈19.1k) | 0.587 | **0.612** | 0.508 |
  | moves | Nasdaq | 2009–2019 (n≈6.3k) | **0.606** | 0.592 | 0.521 |
  | moves | Nasdaq | 2020 (n≈1.1k) | 0.561 | **0.665** | 0.475 |
  | moves | Nasdaq | 2021 (n≈0.9k) | 0.553 | **0.602** | 0.504 |
  | moves | Nasdaq | all (n≈8.3k) | 0.594 | **0.603** | 0.513 |

- Reading: no stamp runs ahead of publication. Look-ahead would need an early stamp, which pushes the peak to D+1 or later; D+1 is at the level of the far offsets on the move pattern (Nasdaq 2009–2019: −2 0.540, D+1 0.521, +2 0.514, +3 0.502). On the date-confirmed All_external "shares are trading" pattern D+1 is 0.546 against about 0.50 at ±2: a small bump after D (continuation of the move, or a few stamps one day early). It is still safe here, because news stamped D is first used for the return after session D+1. Nasdaq 2009–2019 peaks at D−1 (0.606 vs 0.592 at D). Restricting to titles that name the row's own ticker as "(TICKER)" gives the cleanest evidence: D−1 0.792 [0.769, 0.813] vs D 0.604 and D+1 0.500 on Nasdaq 2009–2019 (n≈1.3k), and D−1 0.827 [0.812, 0.841] vs D 0.629 and D+1 0.506 on All_external 2009–2019 (n≈2.6k). Both files peak at D−1: next-day "(TICKER) Soars on…" recap headlines. This is the headline genre, not a shifted Nasdaq stamp (review of Task 6, 2026-12-03). In 2020 and 2021, next to the holdout, Nasdaq peaks at D (intraday alert items).
- Caveats: the move pattern is noisy. In a sample of 25 matched Nasdaq rows, 17 were about another company or the market ("S&P 500 Surges" on a CVX row), so MOVE_PATTERN must not be read as the ticker's own move. The Wilson intervals assume independent rows; one headline is attached to several tickers (46.5% of matched Nasdaq rows), and rows on the same day are correlated, so the true intervals are wider. The D vs D+1 gap (about 7 points against a half-width of about 1.2) survives a design effect of 1.5–2. A cluster bootstrap by date is left to later plans.
- Ruling (controller, 2026-12-03): the convention stays, for Nasdaq too (news stamped D → first session strictly after D). At worst, Nasdaq stamps in 2009–2019 run up to one day late. That makes the signal stale, never early, which is the conservative direction.
- Requirement for later plans: report results per news source and per period (2009–2019, 2020, 2021), and run one robustness check that shifts Nasdaq 2009–2019 dates by +1 day.

## Headlines repeated across tickers (`nsa text repeated-headlines`)

- One headline (same `headline_hash`) is often attached to many tickers on the same session: market wraps, sector round-ups, stories about another company. `nsa.text.repeats` counts, per (`headline_hash`, session), the distinct **canonical** tickers (`TickerMap`; FB and META are one company); each (canonical ticker, headline_hash, session) counts once whatever the number of raw rows or source files. Sessions follow the date-only convention (news stamped D → first session strictly after D). `filter_repeated` applies the rule below.
- Only headlines are read; no price or return. The rule was chosen from development-period headlines (sessions before 2022-01-01) only.
- Development distribution of `n_tickers` (`results/repeated_headlines.csv`, section `dev_distribution`; rows = headline rows, headlines = distinct headline-sessions; `n_tickers` counted over both sources):

  | source | n_tickers | rows | share rows | headlines | share headlines |
  |---|---|---|---|---|---|
  | All_external | 1 | 1,276,082 | 39.8% | 1,275,892 | 72.9% |
  | All_external | 2 | 320,685 | 10.0% | 167,097 | 9.5% |
  | All_external | 3 | 328,014 | 10.2% | 118,492 | 6.8% |
  | All_external | 4–5 | 463,024 | 14.5% | 117,270 | 6.7% |
  | All_external | 6–10 | 345,352 | 10.8% | 48,228 | 2.8% |
  | All_external | >10 | 470,119 | 14.7% | 23,357 | 1.3% |
  | Nasdaq | 1 | 414,181 | 37.4% | 414,091 | 58.3% |
  | Nasdaq | 2 | 293,628 | 26.5% | 153,559 | 21.6% |
  | Nasdaq | 3 | 210,734 | 19.0% | 82,389 | 11.6% |
  | Nasdaq | 4–5 | 141,292 | 12.8% | 50,079 | 7.1% |
  | Nasdaq | 6–10 | 33,343 | 3.0% | 8,322 | 1.2% |
  | Nasdaq | >10 | 13,525 | 1.2% | 1,301 | 0.2% |

- **Rule (decision by Víctor, 2026-12-03).** Keep a row if its headline sits on **1** canonical ticker in the session, **or** on 2–3 tickers **and the title names the attached company** (`text.repeated_headline_max_tickers: 1`, `text.repeated_headline_rescue_max: 3`, `text.repeated_headline_rescue: true`). Basis: hand-sampled development rows, precision of "the headline is genuinely about the attached company" per `n_tickers` bucket (Task 7 review, strict, pooled over sources): n=1 77%, n=2 13%, n=3 13%, n=4–5 3%, n>5 0%. A blanket threshold of 3 (the plan's first proposal) keeps buckets whose rows are mostly about another company; n=1 alone loses most of the coverage. The rescue keeps the 2–3-ticker rows whose title points at the company. No return was looked at.
- **Names the company** (`nsa.text.names`):
  - *Symbol*: the attached canonical ticker or its `ticker_raw`, as a whole upper-case token (`AAPL`, `AAPL's`), or in the marked forms `(SYM)`, `NYSE:SYM`, `NASDAQ:SYM`, `$SYM`. Symbols of 1–2 characters and the listed common-word symbols (`COMMON_WORD_SYMBOLS`: ALL, ARE, NOW, KEY, CAT, LOW, PEAK, GPS, USB, ICE, CMS, PSA, COO, …) match only in the marked forms.
  - *Comma-list exclusion* (ruling, fix round 2): a symbol match does not count when the attached symbol is a member of a comma list of 3 or more symbols (`[A-Z][A-Z.]{0,5}` tokens separated by commas, e.g. "Daily Dividend Report: CVX, AJG, ADM, BAC, XOM"): such titles are round-ups. "AAPL, MSFT deal" (2 symbols) still counts. Name matches are not affected (lists are 0.2% of name rescues). With the other fix-round-2 changes (name shadowing, word lists) it removes 72,225 of the 224,106 development rows the round-1 rule rescued (the re-review counted 74,796 flagged with its unbounded regex; tokens here must end at a non-alphanumeric).
  - *Name*: ticker → company name from the public `datasets/s-and-p-500-companies` `data/constituents.csv`, pinned at six commits (late 2012, 2016, 2018, 2020, 2022, 2026-11; `sources.sp500_names_commits`, sha256 in `data/raw/MANIFEST.json` and `results/raw_manifest.json`, downloaded by `nsa data download --only sp500-names`). The project's pinned data held no names (the fja05680 constituents file has tickers only; FNSPID has no name column). One snapshot of current members covers only 56% of development members, hence the union of snapshots. Names and titles are normalised alike (accents stripped, casefold, punctuation = separator); legal suffixes (inc, corp, co, company, companies, cos, ltd, plc, holdings, group, the, class a/b/c, n.v., s.a., lp, llc, .com) are dropped; the core name must appear as contiguous whole tokens in order. A one-word core counts only if it is in `SINGLE_WORD_NAMES` (324 of the 367 one-word cores in the table); the 43 excluded (aes and ordinary words, places or surnames: Target, Gap, Ball, Visa, Southern, Williams, News, Fox, Dow, Nasdaq, …) need the symbol. A name is skipped when a longer name of the table that contains it also matches the title ("Hewlett Packard Enterprise" names HPE, not HPQ).
  - *No dates in the name table*: the snapshots are merged without dates, so a symbol keeps every name it ever had whatever the headline date. All 116 symbols with more than one name were checked: they are renames or mergers of the same company, with no unrelated reuse of a symbol. Keying names by snapshot date is deferred.
  - Coverage: **91.6%** of development member tickers (688 of 751 canonical ids) have a name. Misses are mostly companies that left the index before late 2012 or were short-lived members (e.g. XTO, GENZ, CEPH, NYT); they can still be rescued by symbol.
  - Validation (hand-judged, strict: the headline is mainly about the attached company; round-ups listing several companies count as misses). Before the comma-list exclusion two samples of 30 rescued development rows gave 20/30 (implementer, seed 7) and 15/30 (Task 7 re-review). After it: a new sample of 40 (seed 20261203) gives 27/40, and the 21 rows of the seed-7 sample that the exclusion keeps give 18/21 (all 8 rows it drops there were misses; strictly re-judged). **Pooled precision after the exclusion: 45/61 = 73.8%, Wilson 95% CI [61.6%, 83.2%]**, against 13% for unscreened n=2–3 rows and 77% for n=1. Remaining misses: lists without commas ("CAT ADSK MKC F SKUL KORS", "ALOG, OSIS & VSYM"), name round-ups ("Zacks Analyst Blog Highlights: Boeing, Goldman Sachs, Oracle, …", fund "Buys … Sells …" lists) and market wraps.
  - Rescued development rows (n=2–3, title names the company): All_external 76,927; Nasdaq 74,954 (151,881 in all; 196,051 over all years).
- **n_tickers is counted over both sources jointly**, which is the rule applied. This introduces a structural break for Nasdaq: until All_external ends (2020-06-12), a Nasdaq headline also counts the tickers All_external attached it to, so its `n_tickers` is higher than its own file alone would give; afterwards only Nasdaq contributes. The artifact gives both counts side by side (section `removed`, `counting` = `joint` / `per_source`). Rows removed, canonical rule:

  | year | All_external joint | All_external per-source | Nasdaq joint | Nasdaq per-source |
  |---|---|---|---|---|
  | 2010 | 54.9% | 54.9% | 68.9% | 68.8% |
  | 2011 | 49.1% | 49.0% | 62.3% | 60.5% |
  | 2012 | 45.9% | 44.8% | 63.0% | 47.4% |
  | 2013 | 54.6% | 52.9% | 69.0% | 53.1% |
  | 2014 | 57.1% | 55.3% | 60.2% | 46.7% |
  | 2015 | 57.8% | 56.8% | 55.0% | 45.9% |
  | 2016 | 57.0% | 57.0% | 54.9% | 54.3% |
  | 2017 | 61.1% | 59.6% | 60.9% | 56.5% |
  | 2018 | 63.7% | 62.7% | 59.5% | 54.0% |
  | 2019 | 60.3% | 60.1% | 49.7% | 47.9% |
  | 2020 | 59.5% | 59.5% | 54.7% | 54.7% |
  | 2021 | – | – | 46.9% | 46.9% |
  | 2022 (holdout) | – | – | 51.8% | 51.8% |
  | 2023 (holdout) | – | – | 82.3% | 82.3% |

  Development totals (joint): All_external 1,850,267 of 3,203,276 rows removed (57.8%); Nasdaq 617,568 of 1,106,703 (55.8%); per-source counting: 57.0% and 51.7%. Over all years 3,388,307 of 5,543,344 rows are removed. Holdout Nasdaq 2023 loses 82.3% (the 2023 one-headline-on-many-tickers attachment); 2022 51.8%. Rows with no session are kept and not counted.
- **Coverage cost** (section `coverage`): median, over development member ticker-sessions with a full window, of the number of sessions with at least one kept headline in the 252 sessions strictly before (`trailing_news_days`, joint counting): no filter **87**; n≤3 **64**; n=1 plus rescue (the rule) **45**; n=1 only **39**. The Task 7 review measured 85 / 63 / 45 (n=1 or symbol in title) / 38 on its own definition.
- **Robustness variants** stay computable and never overwrite the canonical artifact: `nsa text repeated-headlines --max-tickers 3 --no-rescue` → `results/repeated_headlines_max3.csv`; `--no-filter` → `results/repeated_headlines_nofilter.csv`; `--max-tickers 1 --no-rescue` → `results/repeated_headlines_max1.csv`. Any non-default rule gets a suffixed file name.
- `filter_repeated` needs `n_tickers` of the full keyed news (both sources, all dates). Called on a subset it must receive `counts=count_tickers(full)` (or `headline_ticker_counts`), otherwise it undercounts.
- Caveat: the rule removes more than half of development rows in both sources and the share drifts by year (All_external 46% in 2012 to 64% in 2018), so per-ticker news volume is not comparable across years without this column. Later plans report results under the variants as robustness checks.

## Loughran-McDonald dictionary (`nsa.text.lexicon`)

- *Source*: `Loughran-McDonald_MasterDictionary_1993-2025.csv` (academic use; Loughran, T. and McDonald, B. (2011), "When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks", *Journal of Finance* 66(1)). Downloaded by `nsa data download --only lm` from Google Drive file `1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF` (direct download, no confirmation page as of 2026-12-04; the downloader follows the confirmation form once if Drive shows one and fails on any other HTML). Not versioned upstream: sha256 `e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d` (9,093,460 bytes, 86,553 words) is pinned in `text.lm_dictionary_sha256`, `data/raw/MANIFEST.json` and `results/raw_manifest.json`; a download with another checksum is refused.
- *Current entries only*: the `Positive` and `Negative` columns hold the year a word was added to the list; 0 = not in the list; a negative year (`-2020`) marks a word removed from the list that year. Only values > 0 are used: 347 positive and 2,345 negative words (7 removed positives such as BENEFIT, EFFECTIVE, GREAT, and 10 removed negatives such as BREAKING, BRIDGE, CLOSED are left out). No word is both positive and negative.
- *Scoring*: lowercase, tokens `[a-z]+` (digits and punctuation split tokens), `lm_score = (n_pos − n_neg) / max(n_pos + n_neg, 1)`. Negation as in Loughran-McDonald (2011), positives only: a positive word with one of their six negators (`no`, `not`, `none`, `neither`, `never`, `nobody`) among the 3 preceding tokens counts as negative. The plan first listed `not/no/never/without`; the controller aligned it with the paper on 2026-12-04 (`without` is not an LM negator), with negligible effect on headlines. McDonald's later documentation describes a window of "four or fewer words"; this project keeps the paper's three. Negators match whole tokens only ("nothing", "know" do not negate). Contractions split at the apostrophe ("don't" → "don", "t"), so they never negate; in a 100k dev sample only 16 positive hits (0.14%) sat behind a contraction or none/neither/nobody.
- *Sanity check* (2026-12-04): 100,000 development-period headlines (2010-01-01 to 2021-12-31, DuckDB reservoir sample, seed 42), before the repeated-headline filter. Headlines are short (mean 9.7 tokens, median 9), so 78% score 0. Coverage (share with at least one LM word): 24.1% in `All_external.csv` (74,479 rows), 18.9% in `nasdaq_exteral_data.csv` (25,521), 22.8% overall. Scores are nearly discrete: −1 for 11.9%, +1 for 9.7%, other non-zero values for 0.2%. Mean score −0.034 in `All_external.csv` and +0.012 in the Nasdaq file (the LM negative list is about 7 times the positive one). Negation flips 84 of 11,870 positive words (83 titles). Scoring takes about 0.3 s per 100k titles.
- *Headline genre* (review of Task 8, 100k dev sample, seed 7). The most frequent hits are strong, gains, best, outperform (positive) and downgrades (9.6% of negative hits), misses, miss, loss (negative). The mean score is negative for three reasons, not only the longer negative list: LM lists "miss/misses" but not "beats", and "downgrade(s)" but not "upgrade(s)", so "X misses by $0.09, beats on revenue" scores −1. These are documented, not patched: "misses" and "downgrades" carry real sentiment. Some hits are genre-neutral or mis-signed in headlines: "Best Buy" (the company), "Strong Buy" (Zacks rank boilerplate), "despite" (concessive), "EXCLUSIVE-" tags, "Alliance" in company names, "No Terms Disclosed" (−1 on deal boilerplate), "Low Volatility" fund names, "jobless claims", and "breaks out/above" (bullish technical headlines scored negative).
- *Headline stoplist variant (deferred to Tasks 10–11 as a robustness score `lm_score_headline`)*: drop despite, exclusive, disclosed, volatility, alliance and mask "best buy", "strong buy", "terms (not) disclosed". On the sample it moves coverage from 22.7% to 21.7%, changes 1,206 titles, and correlates 0.973 with pure LM. Pure LM stays the canonical score.

## FinBERT (`nsa.text.finbert`, `nsa text export-finbert`, `nsa text benchmark`)

- *Model*: `ProsusAI/finbert` at Hugging Face commit `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031` (`text.finbert_revision`; `main` on 2026-12-04), used for every download, export and reference run. Model files live in the HF cache and `data/interim/models/finbert-0bc2ac10dda6-{fp32,int8}.onnx` (418 MiB and 105 MiB), never in git.
- *Input*: the normalized title (`title_norm`), truncated to `max_length = 64` WordPiece tokens (`text.max_length`); no text pair (`token_type_ids` all 0).
- *Labels*: read from the model's `config.id2label`, never assumed. At this revision the order is `{0: positive, 1: negative, 2: neutral}`. `export_onnx` stores the order in the ONNX metadata and `FinBertScorer` reads it from there; a model whose labels are not exactly positive/negative/neutral is rejected. Score = `p_pos − p_neg` (softmax probabilities), in [−1, 1].
- *Export*: `torch.onnx.export` (opset 17, TorchScript exporter, dynamic batch and sequence axes, logits output). The ONNX fp32 model matches PyTorch fp32 to float precision.
- *Parity test* (Review Focus 3; 5,000 distinct development headlines, seed 2026, against PyTorch fp32; thresholds p99 |Δ(p_pos − p_neg)| < 0.02 and Pearson > 0.99, not loosened):

  | ONNX model | p99 \|Δ\| | max \|Δ\| | mean \|Δ\| | Pearson | argmax agreement | result |
  |---|---|---|---|---|---|---|
  | fp32 (canonical) | 2.4e-6 | 7.5e-6 | 2.9e-7 | 1.0000 | 100% | pass |
  | dynamic int8 (`quantize_dynamic`, QInt8 weights) | 0.892 | 1.252 | 0.177 | 0.887 | 85.4% | **fail** |

- *Why int8 fails*: dynamic quantization (int8 weights, activations quantized per batch tensor at run time) changes 15% of FinBERT's labels on headlines. A max |Δ| of 1.25 means some headlines flip from strongly positive to strongly negative. Short headlines give FinBERT confident, near-saturated outputs, so small errors in the logits swing `p_pos − p_neg` widely. Once the export is ruled out (fp32 ONNX is exact), the error comes from quantization itself. The likely cause is a known weak point of BERT int8: a few outlier activation dimensions (residual stream, feed-forward layers) stretch the per-tensor activation scale and wipe out the resolution of every other dimension. The Task 9 diagnostics tried the variants below (scratch scripts from 2026-12-04, rerun on 2026-12-16 to log the numbers) on the first 1,000 (or 400) titles of the same seed-2026 sample, against PyTorch fp32. **Not reproducible from the repo**: the scripts and logs are not committed, so the table below is a record of those runs, not a result the code regenerates (only the default int8 row of the parity table above is, through the slow test `test_onnx_int8_parity`).

  | variant (1,000 headlines unless noted) | p99 \|Δ\| | Pearson | argmax agreement |
  |---|---|---|---|
  | ONNX fp32 (no quantization) | 0.0 | 1.0000 | 100% |
  | default `quantize_dynamic` (QInt8, per-tensor) | 0.845 | 0.886 | 82.8% |
  | per-channel weights | 0.839 | 0.901 | 83.7% |
  | QUInt8 weights | 0.787 | 0.898 | 83.6% |
  | per-channel + `reduce_range` | 0.836 | 0.890 | 82.1% |
  | only weight MatMuls (attention score MatMuls left fp32) | 0.891 | 0.882 | 82.1% |
  | same, per-channel | 0.794 | 0.900 | 83.6% |
  | PyTorch `torch.ao.quantization.quantize_dynamic` (Linear, qint8; 400 headlines) | 0.924 | 0.826 | 78.0% |
  | ONNX, only the 12 query projections quantized (400) | 0.034 | 0.9998 | 99.0% |
  | only the 12 key projections (400) | 0.041 | 0.9997 | 99.0% |
  | only the 12 value projections (400) | 0.126 | 0.9986 | 98.3% |
  | only the 12 feed-forward `intermediate` projections (400) | 0.257 | 0.989 | 95.3% |
  | quantizer run with every MatMul excluded (400; the pooler and classifier `Gemm` layers were still quantized, re-checked 2026-12-16) | 0.007 | 1.0000 | 100% |

  Neither ONNX Runtime nor PyTorch dynamic int8 passes, and no scheme variant helps. Of the four projection families tested alone (query, key, value, feed-forward intermediate; the 24 attention-output and feed-forward-output projections were not tested alone), each one already breaks the 0.02 threshold. The feed-forward and value projections hurt most, and the errors compound across the 12 layers. So the failure belongs to dynamic int8 on this model, not to the export or one tool. Static or calibrated quantization, or mixed precision that keeps the sensitive layers in fp32, might pass, but it was not pursued: fp32 already meets the time budget.

  int8 also makes a title's score depend on its batch mates (the activation scale is per batch), so length-sorted batching would change int8 scores; fp32 scores do not depend on the batch (within 1e-5; padding changes the floating-point summation order, so not bit for bit).
- *Decision (controller, 2026-12-16)*: int8 is rejected. The canonical scorer is **ONNX fp32 with length-sorted batches** (`text.finbert_precision: fp32`). int8 stays available (`text.finbert_precision: int8`, `nsa text benchmark --precision int8`) only for comparison; the slow test `test_onnx_int8_parity` is a strict xfail that records the failure.
- *Length-sorted batching*: titles are tokenized, sorted by token length (stable) and batched, so a batch pads only to its longest title, and scores are written back in input order. Tests check that sorted runs, unsorted runs and one-title batches agree within 1e-5 (a tiny random model, and 300 real development titles on the fp32 model), and that a permuted input comes back permuted the same way (tiny model).
- *Speed* (`nsa text benchmark --precision fp32`, 10,000 development headlines, seed 2026, i7-1185G7 laptop, 4 cores / 8 threads, CPU only, one timed pass per configuration after a one-batch warm-up; `results/finbert_benchmark.csv`), in titles/s:

  | threads | batch | unsorted | length-sorted |
  |---|---|---|---|
  | 4 | 32 | 16.2 | 35.5 |
  | 4 | 64 | 12.7 | 40.2 |
  | 4 | 128 | 14.4 | 42.7 |
  | 8 | 32 | 22.7 | 37.5 |
  | 8 | 64 | 14.7 | 39.7 |
  | 8 | 128 | 17.6 | **57.6** |

  Sorting by length is the main gain (2–3×, because most headlines are far shorter than the longest one in a random batch). Single passes on a laptop are noisy (thermal throttling, background load), so differences under about 10 t/s between sorted configurations are not meaningful. For comparison, the rejected int8 model ran at 35 t/s unsorted and 83 t/s sorted (4 threads, batch 32; scratch log 2026-12-04, not in results/; **not reproducible from the repo**, `nsa text benchmark --precision int8` measures it again). The CSV rows carry `run_idx` (execution order) from the next benchmark run on, so drift across a run can be checked.
- *Workload and time estimate*: Task 10 scores the distinct `headline_hash` values of in-scope rows (S&P 500 members 2010–2023 plus FAANG, after the Task 7 repeated-headline rule) that map to a trading session: **703,208** headlines, 600,348 of them in the development period. At the best measured rate (57.6 t/s) that is about **3.4 h** (development only: 2.9 h); at a conservative 40 t/s it is about 4.9 h. Both are below the 12 h limit, so scoring runs locally (no Kaggle).

## Scoring cache (`nsa.text.scoring`, `nsa text score`)

- *Scope*: distinct `headline_hash` values of headline rows that map to a trading session, sit on an S&P 500 member (any session from `dates.dev_start` to `dates.data_end`) or one of the five FAANG names, and survive the repeated-headline rule (n_tickers = 1, or 2–3 with a named-company rescue). Recomputed in Task 10: **703,208** headlines, **600,348** with a development session, identical to the Task 9 workload count. Holdout-dated headlines are scored too: headlines carry no returns, and news is read through `nsa.data.loaders.load_news` as in Task 7.
- *Key*: `headline_hash` = sha1 of `title_norm` (lowercase, ASCII quotes, collapsed whitespace), and `title_norm` is what is scored. Two raw titles that normalize alike share one score, by design.
- *Layout*: `data/interim/scores/<method>/part-NNNNN.parquet` (not in git), one part per chunk (LM 100k, FinBERT 16k headlines), each written atomically (temporary file, then rename). Re-running skips hashes already cached, so an interrupted run resumes where it stopped. Missing or blank titles are never scored and are counted as `n_failed`.
- *Columns*: `headline_hash, title_norm`, then for LM `n_tokens, n_pos, n_neg, lm_score, lm_score_headline, score (= lm_score), model_revision (dictionary sha256[:12])`; for FinBERT `p_pos, p_neg, p_neu` (in the model's label order, `positive, negative, neutral` for the pinned revision), `score = p_pos − p_neg` and `model_revision`.
- *Fingerprint*: each part's Parquet metadata stores the scorer fingerprint. FinBERT: `model_fingerprint` (ONNX file sha256, repo, revision, quantization, label order, `max_length`, onnxruntime / tokenizers / transformers / torch versions). LM: dictionary sha256, list sizes, negators and window, headline stoplist and masks. A run whose fingerprint differs from any cached part stops with `ScoreCacheMismatchError` and writes nothing; to rescore, move the old folder away.
- *LM headline variant* `lm_score_headline` (robustness only; pure LM is canonical): drops despite, exclusive, disclosed, volatility, alliance and masks "best buy", "strong buy"/"strong-buy" and "terms (not) disclosed". Masked words become placeholder tokens, so token positions and the negation window do not move.
- *Run summary*: `results/scoring_report.json` (counts per method, seconds, titles/s, fingerprint; each method entry has its own `commit` and `written_at`).
- *Safety*: a run holds an exclusive lock file `.lock` in the cache folder (a second run stops with `ScoreCacheLockedError`; delete the lock by hand only if no run is active, since a killed run leaves it behind), never replaces an existing part, and deletes stray temporary files only after the fingerprint check passes. A `headline_hash` present twice in the cache raises `ScoreCacheCorruptError`.

## Daily sentiment panel (`nsa.features.sentiment`, `nsa text build-sentiment`)

- *Inputs*: the headline rows in scoring scope (`nsa.text.scoring.scope_rows`: guarded headline loader, date-only session convention, canonical tickers, the Task 7 repeated-headline rule, S&P 500 members plus FAANG) joined to the Task 10 score cache on `headline_hash`. No prices or returns are read.
- *Methods* (long format, `method` column): `lm` (canonical), `lm_headline` (LM headline stoplist, robustness) and `finbert` (`p_pos − p_neg`).
- *Counting*: a headline counts once per (ticker, session), even when both sources or two raw rows carry it. Only 195 of 779,754 scope rows were such duplicates (9 across sources, 186 within a source). The by-source panel counts once per (source, ticker, session).
- *Columns*: `session, ticker, method, is_member, is_faang, n_headlines, mean_score, sum_score, frac_pos, frac_neg, polarity_tfg, abn_score` (contract tested on what `load_sentiment` returns: `session` datetime64[ns], `is_member`/`is_faang` bool, `n_headlines` int64, the scores float64). `frac_pos`/`frac_neg` are shares of headlines with `score > 0` / `< 0`. `polarity_tfg = (pos − neg) / (pos + neg)`, where pos and neg count headlines with `score > 0` and `< 0` (the TFG formula). It is **NaN, never 0, when pos + neg = 0**, which happens on 70% of LM ticker-sessions (most headlines contain no LM word) and never for FinBERT.
- *Universe flags* (fix wave, 2026-12-16): `is_member` is True when the ticker was an S&P 500 member on that session (point-in-time constituents file, `nsa.text.scoring.load_members`); `is_faang` marks the five FAANG names. The panel keeps every ticker of the scoring universe (members at some session of 2010–2023, plus FAANG), so it also holds sessions before a ticker joined or after it left the index, and reused symbols carry another company's news there: WTW before 2022 is Weight Watchers (490 development LM ticker-sessions, none a member session). Only **82.0%** of development ticker-sessions have `is_member` (299,109 of 364,740 per method; the other 65,631 are on 332 tickers, none of them FAANG). **Plans 3 and 4 must filter on `is_member`** (`is_member | is_faang` for the FAANG study). abn_score baselines are still computed on all of a ticker's news sessions, member or not.
- *Ticker reuse in prices*: headline rows inside a foreign listing segment of the ticker's price file (`results/listing_segments.csv`; a run of consecutive foreign segments counts as one span, gaps included) are dropped before the abn_score baselines and counted per ticker in the build report (`foreign_segments`). The three foreign spans (BHF 2007-09-11 to 2015-12-29, CARR 2007-12-27 to 2018-02-28, HWM 2019-10-03 to 2020-02-27) hold **no** scope rows, so the panel is unchanged by this rule today; it guards later rebuilds. Reused symbols without a foreign price segment (WTW, VAL, CEG) are handled by `is_member` only. `nsa data listing-segments` now covers the whole scoring universe (608 tickers with a price file, 630 segments; 587 files before, the development members plus FAANG; the 21 added files have no foreign segment).
- *Score provenance*: the build refuses a score cache whose parts carry more than one fingerprint or a fingerprint off the config (`text.finbert_repo`/`finbert_revision`/`finbert_precision`, `text.lm_dictionary_sha256`), and copies both fingerprints into `sentiment_panel_report.json` (`score_fingerprints`).
- *abn_score*: z-score of `mean_score` against the previous 60 **news sessions** (sessions with at least one headline) of the same ticker and method. Only sessions strictly before t are used, with at least 10 of them and the sample std (ddof=1). It is NaN with less history, or when that std is 0 (|sd| ≤ 1e-12). The std is 0 on 658 LM and 704 LM-headline rows, and never for FinBERT. A hypothesis property test checks that changing sessions ≥ t leaves the baseline at t unchanged. LM z-scores have heavy tails (max 70) when a nearly flat history has a tiny std; later plans may want to winsorize.
- *Window age*: the 60-news-session window has **no age cap**. A ticker with sparse news can have a baseline that reaches far back: in development, 7.8% of valid LM abn_score rows (27,934 of 357,361) have a baseline whose oldest session is more than 2 years (730 days) before t, and 23 valid rows come right after a gap of more than a year without news for that ticker. Plan 3 may cap the window by age or report the baseline span next to the score.
- *Files* (`data/processed`, read with `nsa.data.loaders.load_sentiment(settings, guard, variant=...)`, guarded on `session`): `sentiment_daily.parquet` (canonical, `variant="daily"`), `sentiment_daily_by_source.parquet` (`by_source`, first column `source_file`, abn_score within the source) and `sentiment_daily_shift.parquet` (`shift`, built with `--shift-nasdaq-dateonly`).
- *Shift robustness*: Nasdaq rows with date-only stamps in 2009–2019 (146,158 rows) are assigned the session they would get if stamped one day later. The repeated-headline filter is decided on the unshifted sessions, so the scored headline set is unchanged. Required by the Task 6 ruling. The shift build drops 203 duplicates against 195 in the canonical build: cross-source duplicates go from 9 to 18 (a Nasdaq date-only row moved one day later now lands on the same session as its All_external copy, which was stamped a day later), and within-source duplicates go from 186 to 185 (one Nasdaq pair with a date-only and a timed copy is split by the shift).
- *Size (canonical)*: 437,275 ticker-sessions per method, 680 tickers, sessions 2010-01-04 to 2023-12-29 (holdout sessions included, behind the guard). Development sessions only (364,740 ticker-sessions per method): share of NaN abn_score 2.0% for LM, 1.8% for FinBERT (39% for LM and 37% for FinBERT in 2010, while histories build up). Per method and development year: `results/sentiment_panel_summary.csv`; the summary table and the shares in the build report cover development sessions only, so no holdout-year statistics are written to results/. The build report counts missing scores per method (`missing_scores`: 0 for each method). Build report: `results/sentiment_panel_report.json` and `results/sentiment_panel_shift_report.json`.
- *Filter variants not built*: n_tickers ≤ 3 without rescue needs 231,062 more FinBERT scores (about 1.3 h at 50 titles/s). No filter needs 381,512 more (about 2.1 h). LM is seconds in both cases. They are not scored yet; this is a controller decision.
- *Plans 3 and 4*: report results per source (by-source file) and per period (2009–2019, 2020, 2021), and rerun on the shift file.
