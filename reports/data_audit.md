# Data audit

This page states what the data layer of `news-sentiment-alpha` contains, how it was checked, and where it is weak. Every number below is read from a file in `results/` (or `data/raw/MANIFEST.json`); the page is regenerated with `uv run nsa report data-audit`. No holdout returns were read to produce it: holdout figures are news counts only.

**Summary**

- Go/no-go gate: **PASS**. 394 of 751 development-period S&P 500 members have news on at least 30% of their member days, and 24 of 24 holdout months are covered.
- About 99% of news timestamps carry a date but no time. News stamped on day D is therefore used only from the first trading session after D. This removes look-ahead but gives up any same-day reaction.
- The news source changes between periods: the development period is mostly `All_external.csv` (ends 2020-06-11); the holdout (2022-2023) comes entirely from `nasdaq_exteral_data.csv`. Results must be checked per source and per period.
- The usable universe is smaller than the gate suggests: 43 eligible names have no price file, and the largest companies (MSFT, AAPL, AMZN, META) have almost no development-period news. The study universe under-represents mega-caps.
- Survivorship: 164 of 751 development-period members (21.8%) have no price file in FNSPID.

## 1. Sources and versions

All raw files are downloaded by `nsa data download` and recorded in `data/raw/MANIFEST.json` with their revision and SHA-256. Raw data is never committed.

| file | source | revision | size | sha256 (first 12) |
|---|---|---|---|---|
| `fnspid/Stock_news/All_external.csv` | Zihan1004/FNSPID | `bf9189c41527` | 5.73 GB | `5d4c018036bd` |
| `fnspid/Stock_news/nasdaq_exteral_data.csv` | Zihan1004/FNSPID | `bf9189c41527` | 23.23 GB | `1a7a3eb8e6b9` |
| `fnspid/Stock_price/full_history.zip` | Zihan1004/FNSPID | `bf9189c41527` | 589.5 MB | `03da4fce7ebe` |
| `sp500/S&P 500 Historical Components & Changes (Updated).csv` | https://raw.githubusercontent.com/fja05680/sp500 | `a2430f2af0c7` | 5.5 MB | `36326709d46d` |
| `ff/F-F_Research_Data_Factors_daily_CSV.zip` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french | unpinned | 178 kB | `96c23b88e651` |
| `ff/F-F_Momentum_Factor_daily_CSV.zip` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french | unpinned | 85 kB | `e56d5bc84554` |
| `sp500_names/constituents_f8d9c4a08f40d4bba54a4dbe25a29503e231aef2.csv` | https://raw.githubusercontent.com/datasets/s-and-p-500-companies/f8d9c4a08f40d4bba54a4dbe25a29503e231aef2/data/constituents.csv | `f8d9c4a08f40` | 18 kB | `0c9727c2abad` |
| `sp500_names/constituents_27bf0673d183f39fde0bfc83d55bd1f18ca25321.csv` | https://raw.githubusercontent.com/datasets/s-and-p-500-companies/27bf0673d183f39fde0bfc83d55bd1f18ca25321/data/constituents.csv | `27bf0673d183` | 18 kB | `3bd357b893dd` |
| `sp500_names/constituents_5dfdfbc3b9f52802f89e72da6e050b5cafdec4a6.csv` | https://raw.githubusercontent.com/datasets/s-and-p-500-companies/5dfdfbc3b9f52802f89e72da6e050b5cafdec4a6/data/constituents.csv | `5dfdfbc3b9f5` | 19 kB | `188659fc8b5d` |
| `sp500_names/constituents_aacdeb1d38dfc572aeadfc1a15980edadfe6a4df.csv` | https://raw.githubusercontent.com/datasets/s-and-p-500-companies/aacdeb1d38dfc572aeadfc1a15980edadfe6a4df/data/constituents.csv | `aacdeb1d38df` | 19 kB | `c5e3c62c6bb6` |
| `sp500_names/constituents_2f8dc5efbfae2019b098e82a27451f56bc235846.csv` | https://raw.githubusercontent.com/datasets/s-and-p-500-companies/2f8dc5efbfae2019b098e82a27451f56bc235846/data/constituents.csv | `2f8dc5efbfae` | 17 kB | `deeca477070f` |
| `sp500_names/constituents_05c998c3e714b8dc9b621239bbdef92bccefc376.csv` | https://raw.githubusercontent.com/datasets/s-and-p-500-companies/05c998c3e714b8dc9b621239bbdef92bccefc376/data/constituents.csv | `05c998c3e714` | 54 kB | `5307d7ebfe86` |
| `lm/Loughran-McDonald_MasterDictionary_1993-2025.csv` | https://drive.google.com/uc?export=download&id=1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF | `1993-2025` | 9.1 MB | `e2d1328682ba` |
| `yahoo/2026-12-02/*.parquet` (109 files) | yahoo | `2026-12-02` | 2.6 MB | per file |

- **News and prices:** FNSPID (Dong, Fan and Peng, 2024, arXiv:2402.06698), Hugging Face dataset `Zihan1004/FNSPID` at a pinned revision. Licence CC BY-NC 4.0.
- **Index membership:** point-in-time S&P 500 constituents from GitHub `fja05680/sp500` (MIT), at a pinned commit.
- **Factors:** Fama-French daily factors plus momentum (Kenneth French data library), parsed to `data/processed/factors_daily.parquet`: 26,237 trading days, 1926-11-03 to 2026-09-30, columns mkt_rf, smb, hml, rf, mom (decimal returns). The library publishes no versions, so this file is the vintage built on the CRSP data available when it was downloaded (it ends in 2026-09); only its SHA-256 pins it.

## 2. News ingestion

`nsa data ingest-news` reads the two FNSPID news CSVs into Parquet, one row per (headline, ticker). Every row read is accounted for:

| step | rows |
|---|---|
| rows read | 28,606,813 |
| rejected (malformed CSV, bad timestamp, or date outside 2009-01-01..download date) | 2 |
| no ticker (general market news, not usable per stock) | 19,609,254 |
| empty title | 0 |
| exact duplicates (same headline, ticker and timestamp) | 3,454,213 |
| **rows written** | **5,543,344** |

The accounting identity (read - rejected - no ticker - empty - duplicates = written) holds. Rows written per file: `All_external.csv` 3,214,522, `nasdaq_exteral_data.csv` 2,328,822.

- The CSVs are scanned **serially**. Article bodies contain quoted line breaks; a parallel scanner can split a file inside such a field and silently mangle rows.
- Rejections by reason: malformed CSV: 0; bad timestamp format: 0 (timestamps must match exactly `YYYY-MM-DD HH:MM:SS`); date outside the valid range: 2 (the timestamp parsed but is dated before 2009-01-01 or after the download date). A row is counted under the first reason that applies (bad timestamp, then no ticker, then empty title, then date range), so rows without a ticker or title are never date rejects.
- Integrity check on the Nasdaq file's own row index: max + 1 = 2,491,785 and distinct values = 2,491,785, so no row went missing in parsing.
- Impossible dates (such as the epoch placeholder 1969-12-31) are rejected at ingestion and counted in the 2 date-range rejections above (when they have a ticker and a title). When the daily panel is built, 12,156 rows cannot be assigned to a trading session of the study calendar (2010-2023); they are counted.

**Repeated headlines.** Rows per distinct headline in the Nasdaq file are 1.5-2.0 in the development years but **4.9 in 2023**: in that year the same headline text appears in many more rows (after exact duplicates were removed), i.e. it is attached to several tickers or dates. Repeated headlines must be identified and filtered before sentiment is scored (their content has not been inspected yet).

Evidence for 2023 (`nasdaq_exteral_data.csv`): 944,176 rows, 886,342 distinct (headline, ticker) pairs and 191,008 distinct headlines. Most repetition is therefore one headline attached to many tickers, not the same pair repeated (`results/audit_inputs.json`, counts only).

<details><summary>Rows and distinct headlines per year and source</summary>

| year | source_file | n_rows | n_distinct_headlines | rows per headline |
|---|---|---|---|---|
| 2009 | `All_external.csv` | 11,354 | 5,824 | 1.95 |
| 2009 | `nasdaq_exteral_data.csv` | 846 | 298 | 2.84 |
| 2010 | `All_external.csv` | 88,531 | 51,464 | 1.72 |
| 2010 | `nasdaq_exteral_data.csv` | 10,133 | 5,054 | 2.00 |
| 2011 | `All_external.csv` | 171,725 | 104,234 | 1.65 |
| 2011 | `nasdaq_exteral_data.csv` | 14,047 | 8,060 | 1.74 |
| 2012 | `All_external.csv` | 223,984 | 138,894 | 1.61 |
| 2012 | `nasdaq_exteral_data.csv` | 25,125 | 16,723 | 1.50 |
| 2013 | `All_external.csv` | 210,178 | 123,514 | 1.70 |
| 2013 | `nasdaq_exteral_data.csv` | 46,207 | 28,692 | 1.61 |
| 2014 | `All_external.csv` | 244,310 | 139,800 | 1.75 |
| 2014 | `nasdaq_exteral_data.csv` | 66,130 | 42,591 | 1.55 |
| 2015 | `All_external.csv` | 411,202 | 219,992 | 1.87 |
| 2015 | `nasdaq_exteral_data.csv` | 83,277 | 55,067 | 1.51 |
| 2016 | `All_external.csv` | 373,731 | 189,438 | 1.97 |
| 2016 | `nasdaq_exteral_data.csv` | 129,077 | 76,919 | 1.68 |
| 2017 | `All_external.csv` | 285,292 | 142,694 | 2.00 |
| 2017 | `nasdaq_exteral_data.csv` | 151,008 | 87,463 | 1.73 |
| 2018 | `All_external.csv` | 478,570 | 218,737 | 2.19 |
| 2018 | `nasdaq_exteral_data.csv` | 144,984 | 85,938 | 1.69 |
| 2019 | `All_external.csv` | 514,945 | 245,239 | 2.10 |
| 2019 | `nasdaq_exteral_data.csv` | 110,288 | 70,507 | 1.56 |
| 2020 | `All_external.csv` | 200,700 | 98,765 | 2.03 |
| 2020 | `nasdaq_exteral_data.csv` | 147,846 | 86,437 | 1.71 |
| 2021 | `nasdaq_exteral_data.csv` | 179,002 | 117,719 | 1.52 |
| 2022 | `nasdaq_exteral_data.csv` | 276,606 | 157,486 | 1.76 |
| 2023 | `nasdaq_exteral_data.csv` | 944,176 | 191,008 | 4.94 |

</details>

## 3. Timestamps and time zone

Before the holdout, 4,266,510 of 4,322,492 news rows (**98.7%**) have a timestamp of exactly 00:00:00, i.e. a date and no time. By source: `All_external.csv` 98.3% date-only, `nasdaq_exteral_data.csv` 100.0% date-only. Only 55,982 rows carry a time of day.

The field is labelled UTC, but that cannot be verified. Two checks on the timed rows:

- **Hour of day.** Times cluster at 03-09h and 12-13h; only 2.6% fall at 14h or later. Neither reading looks like a normal news day: read as UTC, almost nothing would be published after 10:00 New York time; read as New York time, almost nothing after 14:00.
- **Reaction test.** Headlines that say a stock "is trading higher/lower" should agree in sign with that stock's return on the day they were written. Assuming UTC or New York time gives the same session for every usable headline, so the test cannot tell the two zones apart:

| assumed zone | headlines tested | sign agrees, same session | sign agrees, previous session |
|---|---|---|---|
| UTC | 764 | 0.818 | 0.531 |
| America/New_York | 764 | 0.818 | 0.531 |

Of 990 candidate headlines with a clock time, 213 had no price row for the assigned session (138 of the tickers involved have no price file at all) and 13 had a zero or missing return, leaving 764. The same-session hit rate (0.82) is far above the previous-session rate (0.53), so, **for `All_external.csv`, the stamped date is the publication day**. The time zone of the clock times remains unknown.

*Limits of this evidence.* It rests on the timed `All_external.csv` headlines only (the Nasdaq file is 100% date-only and the only source in the holdout, so its stamps are untested). An independent reviewer check, not yet an artifact, used 11,442 date-only `All_external.csv` "shares are trading higher/lower" headlines (2010-2021): sign agreement with the same session 0.90, previous session 0.51, next session 0.55. If the Nasdaq file's stamps were ever earlier than publication, the convention below would leak there; that is not ruled out.

**Decision.** Every timestamp is treated as date-only: news stamped on day D feeds the first trading session strictly after D (as if published at the end of D, New York time). This is independent of the unknown clock time zone, but it assumes the stamped date is not earlier than the publication day (shown for `All_external.csv` only, see above). The cost is that a headline published before the close on D cannot be used for D's return; the signal is measured from the next session onward (config `news.date_only_convention: true`).

## 4. Prices: ingestion and cross-check

`nsa data ingest-prices` reads 7,693 per-ticker CSVs from the FNSPID price ZIP and writes 7,693 tickers, 29,663,761 daily rows (29,677,722 read; 13,704 dropped for a non-positive close, high, low or adjusted close, 257 for missing values, 0 for duplicate dates; a further 1,076,400 rows with a non-positive open were kept with the open set to missing). 0 tickers had no valid row; 0 files were unreadable.

**Price policy for non-positive values.** A row with a non-positive close, high, low or adjusted close is dropped and counted; a row whose only defect is a non-positive open is kept with the open set to missing (its intraday and overnight returns are then missing, its close-to-close return is unaffected). Nothing is interpolated. 13,704 rows were dropped, from 21 tickers (65.2% dated before 2006); 1,076,400 rows were kept with a missing open, from 763 tickers. In the development window (2010-2021) 3,650 rows were dropped (4 tickers) and 16 kept with a missing open (4 tickers); none of the affected tickers was an S&P 500 member in that window. A missing trading day no longer hides inside a return: `daily_returns` counts the NYSE sessions missed between consecutive rows (`gap_sessions`) and marks the close-to-close return invalid when any was missed; per-member counts are in `results/price_gaps_members.csv` (`nsa data price-gaps`). Counts per ticker, year and reason come from `nsa data price-rejects` (`results/price_rejects.csv`), which rescans the price ZIP with the ingestion code.

**Vendor splices.** FNSPID joins downloads made at different times, so prices on either side of a splice date are on different adjustment bases (for example AAPL closes at 364.11 on 2020-07-02 and at 93.46 on 2020-07-06, already adjusted for its August 2020 split). Over the 587 development members and FAANG (`nsa data vendor-splices`, `results/vendor_splices.csv`): on 2015-01-02, 23 of 534 one-session returns exceed 10% in absolute value, against 0 of 534 on the session before (2014-12-31); on 2020-07-06, 111 of 413 one-session returns exceed 10% in absolute value, against 3 of 518 on the session before (2020-07-02). `load_returns` marks the close-to-close and overnight returns of every file invalid on these dates (`prices.vendor_splice_dates` in the config), whether or not Yahoo flags them. Price levels, and probably volume, must not be compared across a splice date, so level-based features must not span one. The jump check's `likely_split_k` is only a diagnostic: a ratio such as MNST's k=2 on 2020-07-06 is its 2023 split leaking backwards, and it must never be used to repair returns.

**Truncated files, extended with Yahoo.** Many FNSPID price files stop in mid-2020 although the company was still listed. 109 of the 135 truncated files that needed it were extended with Yahoo (42,643 rows, snapshot 2026-12-02); 26 remain truncated (not on Yahoo: ABMD, AGN, ALXN, ATVI, CERN, CMA, COG, CTXS, CXO, DISCA, DISCK, DRE, ETFC, FLIR, FRC, INFO, IPG, KSU, MXIM, NBL, PBCT, SBNY, TIF, TWTR, VAR, XLNX). Development members whose membership outlives their file, plus FAANG, are extended to the day before the holdout (`nsa data extend-prices`, `results/price_extension.csv`); the raw Yahoo bars are pinned in `data/raw/yahoo/` with their sha256 in the manifest. FNSPID wins wherever both exist. The two sources are adjusted as of different dates, so price levels are not comparable across the join (on 2020-04-01 GOOGL's Yahoo close is 0.05 times FNSPID's, a later split leaking back), and the close-to-close and overnight returns of each file's first Yahoo day are invalid.

**File names.** 259 of 7,693 price files have lower-case names (e.g. `nvda`). Tickers are upper-cased in the canonical id, so these files are matched normally.

**Cross-check against Yahoo Finance.** Daily close-to-close returns from FNSPID were compared with yfinance (development period only) on two random samples (seed 2026; `nsa data crosscheck-prices` and `nsa data crosscheck-members`):

| sample | sampled | compared | missing on Yahoo | median corr | mean corr | min corr |
|---|---|---|---|---|---|---|
| any of the 7,693 tickers | 30 | 14 | 16 | 0.9812 | 0.826 | 0.206 |
| eligible S&P 500 members | 30 | 28 | 2 | 0.9985 | 0.989 | 0.843 |

On the all-ticker sample the mean is pulled down by a few tickers (LGOV, IBD, DXD, FLQM; none of which was a development-period S&P 500 member). On eligible members agreement is high; the weakest are MNST (corr 0.84; its largest one-day difference is 0.693 in log return, consistent with a 2:1 split recorded in only one source) and SUN (0.93).

**Decision.** FNSPID stays the primary price source. 16 of 30 randomly sampled FNSPID tickers were not found on Yahoo, so switching would shrink the universe and could add survivorship bias; on eligible members the two sources agree closely. Because single days can disagree, Plan 2 adds a split/jump check (flag days where the two sources' returns differ by more than 1%) before any return is used.

**Jump check.** `nsa data jump-check` flags 655 days in 314 tickers where FNSPID and Yahoo close-to-close returns differ by more than 1% (`results/jump_flags.csv`); `load_returns` marks them invalid. 3 tickers are reference mismatches, more than 5% of compared days flagged, i.e. Yahoo serves another or a merged company under the symbol: AMCR (23.3% of 2,037 days), CZR (52.2% of 1,833 days), TT (27.1% of 3,272 days). Their flags are not applied (`results/jump_reference_mismatch.csv`). 77 tickers returned nothing from Yahoo even after a slow one-symbol second pass (`results/jump_check_missing.csv`, with yfinance's reason); their returns have no Yahoo check. Accepted Yahoo symbol aliases (renamed companies) need at least 60 common days, at least 95% of them with returns within 1% of FNSPID, and a correlation above 0.99 once days differing by more than 10% are left out (`nsa data yahoo-aliases`).

## 5. Ticker mapping and universe

The universe on each day is the S&P 500 as it was on that day (point-in-time), from the pinned `fja05680/sp500` file. News, prices and membership are joined on a canonical id: the company's most recent symbol, with share-class separators normalised (BRK-B, BRK/B -> BRK.B) and case ignored.

- **12 renames**, each backed by evidence in the data itself (a headline announcing the change, old and new news abutting, or price history carried by the new symbol): FB->META, BBT->TFC, HCP->PEAK, JEC->J, SYMC->NLOK, HRS->LHX, TMK->GL, MHFI->SPGI, CBG->CBRE, CCE->CCEP, KORS->CPRI, DDR->SITC. Ambiguous cases (symbol reused by another company) are deliberately not mapped and are documented in `configs/ticker_map.yaml`.
- **Source duplicates collapsed.** The constituents file lists both CCE and CCEP, and both KORS and CPRI, for some months in 2016-2018; each pair is one company and is counted once.
- **236 member tickers (2009-2023) are not fully matched** (`results/unmatched_tickers.csv`): 191 have no price file (95 of them do have news) and 45 have prices but no news during their membership. A few are listed only because the check runs per raw symbol (e.g. META, whose news is filed under FB); coverage below is computed per canonical id and is not affected.

Members with the most news but no price file:

| ticker | n_news | first_member_date | last_member_date |
|---|---|---|---|
| TWX | 3,956 | 2009-01-01 | 2018-06-14 |
| WFM | 3,276 | 2009-01-01 | 2017-08-27 |
| VZ | 2,968 | 2009-01-01 | 2023-12-31 |
| AET | 2,746 | 2009-01-01 | 2018-11-28 |
| WMB | 2,696 | 2009-01-01 | 2023-12-31 |
| TWC | 2,669 | 2009-03-30 | 2016-05-17 |
| ESRX | 2,641 | 2009-01-01 | 2018-12-20 |
| MON | 2,616 | 2009-01-01 | 2018-06-06 |
| APC | 2,595 | 2009-01-01 | 2019-08-08 |
| BRCM | 2,473 | 2009-01-01 | 2016-01-31 |

## 6. News coverage

![News rows per year by source](figures/data_audit/news_rows_by_year_source.png)

`All_external.csv` (which has a publisher field) ends on 2020-06-11. From then on, including the whole holdout, all news comes from `nasdaq_exteral_data.csv`, which has no publisher field. A signal tuned on the development period is therefore tested on a different news source.

| year | members | member-days with news | from All_external | from Nasdaq | median members with news per session |
|---|---|---|---|---|---|
| 2010 | 513 | 15.2% | 13.6% | 2.2% | 70 |
| 2011 | 515 | 24.2% | 22.0% | 3.4% | 119 |
| 2012 | 514 | 29.8% | 25.1% | 6.7% | 149 |
| 2013 | 515 | 29.2% | 22.6% | 9.0% | 144 |
| 2014 | 513 | 30.7% | 22.2% | 11.7% | 151 |
| 2015 | 529 | 39.7% | 29.6% | 14.6% | 200 |
| 2016 | 531 | 42.4% | 29.7% | 19.9% | 213 |
| 2017 | 532 | 43.5% | 28.3% | 22.3% | 218 |
| 2018 | 528 | 51.4% | 38.1% | 22.1% | 259 |
| 2019 | 527 | 51.5% | 41.1% | 18.5% | 260 |
| 2020 | 525 | 36.4% | 20.8% | 20.8% | 128 |
| 2021 | 526 | 23.2% | 0.0% | 23.2% | 118 |
| 2022 | 526 | 33.4% | 0.0% | 33.4% | 166 |
| 2023 | 522 | 39.4% | 0.0% | 39.4% | 200 |

Coverage peaks in 2019 and is thin at both ends of the development period: 2010 (15.2%) and 2021 (23.2%), the first year with no `All_external.csv` news on any member-day. Shares are of member-days (a member on a trading session) that have at least one headline.

![Distribution of news coverage across development members](figures/data_audit/frac_days_with_news_dev_members.png)

![Holdout monthly coverage](figures/data_audit/holdout_monthly_coverage.png)

Holdout months have 321-376 member tickers with news. Only these counts were computed for the holdout; its returns stay locked.

## 7. Go/no-go gate

The cross-sectional design needs enough stocks with regular news. The gate, set in the plan before coverage was computed:

- at least 100 development-period members with news on at least 30% of their member days -> **394**;
- at least 18 holdout months in which at least 50 member tickers have news -> **24 of 24**.

Result: **PASS**. The project proceeds to sentiment scoring (Plan 2) and, later, the backtest (Plan 3).

The pass is weaker than the headline number:

- 43 of the 394 eligible names have no price file, leaving **351 eligible and priced**; 8 eligible names were members for fewer than 250 sessions. Requiring both price data and at least 250 member days leaves **343** names.
- The largest companies are barely covered in the development period: MSFT 0.0%, AAPL 2.0%, AMZN 0.9%, META 3.7% of member days with news. 88 members with at least 250 member days have no development-period news at all. The eligible set therefore leans away from the largest caps, and results cannot be read as "the S&P 500".
- Cause not investigated beyond source counts. News rows per source, before the holdout / in all years (`results/megacap_news_by_source.csv`): MSFT `All_external.csv` 0 / 0, `nasdaq_exteral_data.csv` 0 / 8,515; AAPL `All_external.csv` 472 / 472, `nasdaq_exteral_data.csv` 0 / 8,669; AMZN `All_external.csv` 277 / 277, `nasdaq_exteral_data.csv` 0 / 4,670; META `All_external.csv` 432 / 432, `nasdaq_exteral_data.csv` 0 / 0. MSFT is absent from `All_external.csv`. MSFT, AAPL, AMZN have `nasdaq_exteral_data.csv` rows only from the holdout onward.

## 8. Known limitations

- **Survivorship.** 164 of 751 companies that were S&P 500 members at some point in 2010-2021 (21.8%; 13.9% of member-days) have no FNSPID price file. 132 of them left the index before 2022, so the priced universe under-represents companies that exited the index; 23 were still members at the end of 2023 (e.g. VZ, WMB, SPG). Yahoo Finance is not a proven fix: 16 of 30 randomly sampled FNSPID tickers were not found there.
- **Date-only timestamps.** About 99% of news has no time of day, and the zone of the rest is unknown. The conservative convention (use from the next session) means no same-day effect can be measured.
- **Source shift.** Development news is mostly `All_external.csv`; holdout news is 100% `nasdaq_exteral_data.csv`, which has no publisher field and, in 2023, many headlines attached to many tickers at once.
- **Mega-caps under-represented** (MSFT, AAPL, AMZN, META have almost no development-period news).
- **Price gaps and split days.** Rows with a non-positive price were dropped, so some returns span several days; a few split days disagree with Yahoo.
- **Sectors are current, not point-in-time.** Any sector label attached later comes from today's classification, not the one in force on each date.
- **Size is approximated.** FNSPID has no shares outstanding or market capitalisation, so size controls must use proxies (e.g. dollar volume, price), not true market cap.
- **Factors vintage.** The Fama-French file is the vintage ending 2026-09 built on CRSP data at download time. The library revises history between vintages and does not version its files.
- **Unknown completeness.** FNSPID is a scraped dataset; there is no ground truth for how many headlines were missed in any year.

## 9. What this means for Plan 2

- Define tradable membership **point in time**: a name is tradable on day t only if it is an index member on t, has a price on t, and has trailing news coverage (e.g. over 252 sessions) computed only from data before t. The 'eligible' set above uses coverage over the whole development period: fine for the go/no-go gate, but it must NOT be used as a fixed tradable universe (forward-looking selection). For scale only: requiring a price file and 250 member days leaves 343 names.
- **Filter multi-ticker headlines** (the same headline on many tickers) before scoring sentiment.
- Run a **split/jump consistency check** against Yahoo on study names before using returns.
- Change price ingestion so a **non-positive open becomes missing** instead of dropping the whole row.
- **Report every result per news source and per period**, because development and holdout news come from different files.
- Consider the **open-execution variant** (trade at the next open) alongside close-to-close, since news is only usable from the session after its date.

---

Generated by `nsa report data-audit` | config_hash `bcfc41854dfd` | commit `62fdf7f` | 2026-12-16
