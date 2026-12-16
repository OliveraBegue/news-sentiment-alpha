# Scoring audit (Plan 2)

Generated 2026-12-16 from `results/` (commit `4f14ea2`, config hash `bcfc41854dfd`) by `nsa report scoring`.

**Every figure and table covers development sessions only (sessions before 2022-01-01).** Holdout headlines are scored and sit in the cache and the panel behind the holdout guard, but no holdout-year statistic is shown here. The only figures that include holdout years are bookkeeping counts of what was processed (headlines scored, scope rows, duplicates, price rows), each marked *all years*. The report reads no prices or returns and contains no future-return figure.

## Scope and filters

- Scoring scope (Task 10): **600,348** distinct headlines (`headline_hash`) with a development session, on S&P 500 members plus FAANG, mapped to a trading session and kept by the Task 7 repeated-headline rule (703,208 scored in total, *all years*).
- Scope rows (headline x ticker x session, *all years*): 779,754; the panel drops 195 duplicate rows (same headline, ticker and session; *all years*).
- Ticker reuse: 0 scope rows (*all years*) fell inside a foreign listing segment of the ticker's price file (an unrelated earlier company on the same symbol) and were dropped before the abn_score baselines.
- 82.0% of development ticker-sessions are on a ticker that was an S&P 500 member that session (`is_member`); the rest are tickers before they joined or after they left the index, including reused symbols (WTW before 2022 is Weight Watchers), or FAANG names outside it (`is_faang`). The panel keeps them; Plans 3 and 4 filter on `is_member`.
- Repeated-headline rule (Víctor, 2026-12-03): keep a row when its headline sits on one canonical ticker in the session, or on 2-3 tickers and the title names the attached company. Development rows removed, joint counting over both sources:

| source | rows in | removed | share removed | rescued (n=2-3, names company) |
|---|---|---|---|---|
| All_external | 3,203,276 | 1,850,267 | 57.8% | 76,927 |
| Nasdaq | 1,106,703 | 617,568 | 55.8% | 74,954 |

- Coverage cost: median 45 sessions with a kept headline in the 252 sessions before a development member ticker-session (Task 7 artifact).
- Filter variants not scored by FinBERT yet (*all years*): n<=3 without rescue needs 231,062 more headlines (1.3 h at 50 titles/s); no filter needs 381,512 (2.1 h).

![Panel coverage](figures/scoring/panel_coverage_by_year.png)

Pooled panel (one row per ticker and session with at least one headline):

| year | ticker-sessions | tickers | mean headlines |
|---|---|---|---|
| 2010 | 12,650 | 527 | 1.38 |
| 2011 | 22,262 | 560 | 1.62 |
| 2012 | 28,937 | 569 | 1.72 |
| 2013 | 24,015 | 587 | 1.61 |
| 2014 | 25,517 | 600 | 1.64 |
| 2015 | 33,915 | 617 | 1.79 |
| 2016 | 38,280 | 619 | 1.86 |
| 2017 | 36,493 | 608 | 1.71 |
| 2018 | 42,652 | 609 | 1.85 |
| 2019 | 46,058 | 614 | 2.00 |
| 2020 | 32,187 | 601 | 1.91 |
| 2021 | 21,774 | 397 | 1.60 |

## Lexicon

- Loughran-McDonald master dictionary 1993-2025 (Loughran and McDonald 2011, academic use), sha256 `e2d1328682ba...`: 347 positive and 2,345 negative words (current entries only).
- `lm_score = (n_pos - n_neg) / max(n_pos + n_neg, 1)`; a positive word preceded within 3 tokens by a negator (neither, never, no, nobody, none, not) counts as negative.
- Scored 703,208 headlines at 62,178 titles/s (0 failed).
- Share of development headlines (pooled, headline-year units) with LM score 0: **77.2%**; with the headline stoplist (`lm_headline`: drops alliance, despite, disclosed, exclusive, volatility; masks 4 phrases): 78.3%. Headlines are short, so most carry no LM word.

## FinBERT

- Model `ProsusAI/finbert` revision `0bc2ac10dda6`, exported to ONNX (sha256 `9129a024e707...`, quantization `none`), `max_length` 64, onnxruntime 1.32.0. Score = `p_pos - p_neg`.
- Parity against PyTorch fp32 on 5,000 development headlines (thresholds: p99 |diff| < 0.02, Pearson > 0.99):

| ONNX | p99 abs diff | max abs diff | Pearson | argmax agreement |
|---|---|---|---|---|
| fp32 (canonical) | 2.4e-06 | 7.5e-06 | 1.000000 | 100.0% |
| dynamic int8 (rejected) | 0.892 | 1.252 | 0.887 | 85.4% |

- Every int8 variant tried fails (p99 0.79-0.92). Quantizing one projection group at a time: query projections only 0.034; key projections only 0.041; value projections only 0.126; FFN intermediate only 0.257. These variant numbers come from scratch diagnostics and are not reproducible from the repo (only the default int8 row above is, through the slow parity test). See `docs/learning/quantization.md`.
- Benchmark (fp32, titles/s, `results/finbert_benchmark.csv`):

| threads | batch | length-sorted | unsorted |
|---|---|---|---|
| 4 | 32 | 35.5 | 16.2 |
| 4 | 64 | 40.2 | 12.7 |
| 4 | 128 | 42.7 | 14.4 |
| 8 | 32 | 37.5 | 22.7 |
| 8 | 64 | 39.7 | 14.7 |
| 8 | 128 | 57.6 | 17.6 |

- Real scoring (Task 10, 8 threads, batch 128, length-sorted chunks): the final run scored 79,208 headlines at **61.0 titles/s**; the cache holds 703,208 with 0 failures. The cache resumed across every interruption without scoring a headline twice:

| run | scored | titles/s (cumulative) | ended |
|---|---|---|---|
| 1 | 32,000 | 62.8 -> 60.0 | interrupted |
| 2 | 112,000 | 61.5 -> 45.0 | session died |
| 3 | 480,000 | 54.0 -> 55.7 | session died |
| 4 | 0 | - | launch blocked (SAC) |
| 5 | 79,208 | 59.7 -> 61.0 | completed |

## Agreement

- Headline level, pooled development: Spearman LM vs FinBERT **0.413** (n = 600,348 headlines).
- **Ceiling.** LM is heavily tied (about 13% negative, 77% zero and 10% positive), so its average ranks take a handful of values. The highest Spearman any untied score can reach against it is `sd(LM mid-ranks) / sd(1..n)` = **0.734** on these headlines (reached by a score that orders like LM). The observed 0.413 is 56% of that ceiling.
- Headlines where LM is non-zero (LM takes a side): Spearman LM vs FinBERT pooled **0.653** (n = 137,375); All_external **0.660** (n = 99,822); Nasdaq **0.628** (n = 37,701). Most of the gap to 1 comes from the headlines LM scores 0.
- Ticker-session level (`mean_score`), pooled development: **0.411** (n = 364,740; ceiling 0.800); by source (by-source panel): All_external 0.451 (n = 251,222); Nasdaq 0.345 (n = 141,453).
- LM vs `lm_headline` (headline level): 0.968; the stoplist changes few headlines.

Spearman LM vs FinBERT by session year (All_external 2020 is a partial year):

| year | headline pooled | headline All_external | headline Nasdaq | ticker-session pooled | headline ceiling |
|---|---|---|---|---|---|
| 2010 | 0.409 | 0.417 | 0.361 | 0.419 | 0.695 |
| 2011 | 0.368 | 0.364 | 0.414 | 0.366 | 0.640 |
| 2012 | 0.382 | 0.375 | 0.449 | 0.368 | 0.674 |
| 2013 | 0.456 | 0.471 | 0.368 | 0.468 | 0.737 |
| 2014 | 0.447 | 0.480 | 0.342 | 0.452 | 0.735 |
| 2015 | 0.446 | 0.474 | 0.364 | 0.461 | 0.747 |
| 2016 | 0.437 | 0.452 | 0.408 | 0.476 | 0.757 |
| 2017 | 0.396 | 0.434 | 0.347 | 0.413 | 0.729 |
| 2018 | 0.375 | 0.415 | 0.296 | 0.365 | 0.742 |
| 2019 | 0.428 | 0.455 | 0.351 | 0.407 | 0.770 |
| 2020 | 0.405 | 0.432 | 0.381 | 0.383 | 0.748 |
| 2021 | 0.345 |  | 0.345 | 0.331 | 0.669 |

![Agreement by year](figures/scoring/agreement_by_year.png)

Headlines (pooled, development; FinBERT argmax label, neutral = zero):

| LM \ FinBERT | neg | zero | pos |
|---|---|---|---|
| neg | 46,420 (7.7%) | 22,871 (3.8%) | 8,741 (1.5%) |
| zero | 54,277 (9.0%) | 288,262 (48.0%) | 120,434 (20.1%) |
| pos | 4,970 (0.8%) | 17,633 (2.9%) | 36,740 (6.1%) |

Same non-zero sign: 13.9%; opposite signs: 2.3%; both zero: 48.0%. Among items where both are non-zero, the signs agree on 85.8%.

Ticker-sessions (pooled, development; sign of `mean_score`):

| LM \ FinBERT | neg | zero | pos |
|---|---|---|---|
| neg | 39,956 (11.0%) | 0 (0.0%) | 16,522 (4.5%) |
| zero | 77,928 (21.4%) | 0 (0.0%) | 181,228 (49.7%) |
| pos | 6,261 (1.7%) | 0 (0.0%) | 42,845 (11.7%) |

Same non-zero sign: 22.7%; opposite signs: 6.2%; both zero: 0.0%. Among items where both are non-zero, the signs agree on 78.4%. FinBERT means are never exactly zero, so its zero column is empty.

## Distribution

Headline scores per session year and source (a headline counts once per year within a source; pooled counts it once per year). All_external ends mid-2020 (last panel session 2020-06-12), so its 2020 row is a partial year and the pooled series is Nasdaq only after that.

| source | year | n | LM mean | LM sd | LM zero | FinBERT mean | FinBERT sd | pos | neg | neutral |
|---|---|---|---|---|---|---|---|---|---|---|
| All_external | 2010 | 15,369 | -0.008 | 0.432 | 81.3% | 0.082 | 0.469 | 21.4% | 13.9% | 64.6% |
| All_external | 2011 | 31,967 | -0.028 | 0.389 | 84.8% | 0.105 | 0.490 | 27.4% | 17.1% | 55.4% |
| All_external | 2012 | 41,768 | -0.045 | 0.419 | 82.1% | 0.131 | 0.534 | 32.6% | 19.9% | 47.6% |
| All_external | 2013 | 31,889 | -0.060 | 0.487 | 75.8% | 0.130 | 0.551 | 35.4% | 20.3% | 44.3% |
| All_external | 2014 | 30,552 | -0.051 | 0.494 | 75.2% | 0.137 | 0.538 | 34.0% | 18.8% | 47.3% |
| All_external | 2015 | 42,964 | -0.073 | 0.504 | 73.9% | 0.089 | 0.532 | 27.6% | 19.5% | 52.9% |
| All_external | 2016 | 42,800 | -0.088 | 0.508 | 73.1% | 0.054 | 0.546 | 26.6% | 22.6% | 50.8% |
| All_external | 2017 | 33,360 | -0.071 | 0.495 | 74.7% | 0.080 | 0.538 | 27.7% | 21.7% | 50.6% |
| All_external | 2018 | 50,864 | -0.023 | 0.506 | 74.1% | 0.153 | 0.530 | 33.0% | 16.2% | 50.8% |
| All_external | 2019 | 63,306 | -0.028 | 0.534 | 71.1% | 0.144 | 0.560 | 34.0% | 17.5% | 48.5% |
| All_external | 2020 | 30,558 | -0.006 | 0.522 | 72.4% | 0.162 | 0.559 | 36.2% | 17.9% | 45.9% |
| pooled | 2010 | 16,906 | -0.008 | 0.444 | 80.2% | 0.077 | 0.475 | 21.6% | 14.6% | 63.8% |
| pooled | 2011 | 34,641 | -0.027 | 0.401 | 83.8% | 0.100 | 0.494 | 27.2% | 17.4% | 55.4% |
| pooled | 2012 | 46,529 | -0.045 | 0.425 | 81.6% | 0.118 | 0.529 | 31.0% | 19.6% | 49.4% |
| pooled | 2013 | 37,412 | -0.052 | 0.477 | 76.8% | 0.116 | 0.537 | 32.7% | 19.3% | 48.0% |
| pooled | 2014 | 40,642 | -0.038 | 0.476 | 77.0% | 0.119 | 0.516 | 30.2% | 17.3% | 52.5% |
| pooled | 2015 | 58,117 | -0.058 | 0.485 | 75.9% | 0.077 | 0.511 | 24.8% | 17.9% | 57.3% |
| pooled | 2016 | 67,134 | -0.058 | 0.494 | 75.1% | 0.059 | 0.522 | 24.4% | 19.5% | 56.1% |
| pooled | 2017 | 59,084 | -0.031 | 0.471 | 77.5% | 0.078 | 0.510 | 24.6% | 18.1% | 57.3% |
| pooled | 2018 | 74,796 | -0.004 | 0.483 | 76.5% | 0.129 | 0.517 | 29.5% | 15.5% | 55.1% |
| pooled | 2019 | 87,136 | -0.023 | 0.508 | 73.9% | 0.118 | 0.542 | 30.3% | 17.0% | 52.7% |
| pooled | 2020 | 58,906 | -0.013 | 0.488 | 75.9% | 0.105 | 0.539 | 29.4% | 17.9% | 52.7% |
| pooled | 2021 | 33,585 | 0.009 | 0.422 | 82.0% | 0.081 | 0.476 | 22.6% | 13.8% | 63.6% |
| Nasdaq | 2010 | 1,542 | -0.008 | 0.552 | 69.3% | 0.025 | 0.524 | 23.1% | 21.5% | 55.4% |
| Nasdaq | 2011 | 2,706 | -0.013 | 0.521 | 72.7% | 0.045 | 0.533 | 23.9% | 20.4% | 55.7% |
| Nasdaq | 2012 | 4,868 | -0.043 | 0.468 | 77.7% | 0.008 | 0.462 | 16.5% | 17.0% | 66.5% |
| Nasdaq | 2013 | 5,544 | -0.004 | 0.417 | 82.4% | 0.037 | 0.437 | 17.2% | 13.4% | 69.4% |
| Nasdaq | 2014 | 10,106 | 0.002 | 0.416 | 82.5% | 0.065 | 0.441 | 19.0% | 12.6% | 68.4% |
| Nasdaq | 2015 | 15,268 | -0.016 | 0.426 | 81.6% | 0.042 | 0.442 | 17.0% | 13.2% | 69.8% |
| Nasdaq | 2016 | 24,387 | -0.006 | 0.463 | 78.5% | 0.067 | 0.476 | 20.5% | 14.0% | 65.4% |
| Nasdaq | 2017 | 25,867 | 0.020 | 0.433 | 81.1% | 0.076 | 0.470 | 20.7% | 13.2% | 66.1% |
| Nasdaq | 2018 | 24,176 | 0.038 | 0.428 | 81.4% | 0.077 | 0.483 | 21.9% | 13.8% | 64.3% |
| Nasdaq | 2019 | 23,938 | -0.011 | 0.432 | 81.2% | 0.050 | 0.482 | 20.4% | 15.6% | 64.0% |
| Nasdaq | 2020 | 28,349 | -0.021 | 0.449 | 79.7% | 0.044 | 0.510 | 22.1% | 17.9% | 60.0% |
| Nasdaq | 2021 | 33,585 | 0.009 | 0.422 | 82.0% | 0.081 | 0.476 | 22.6% | 13.8% | 63.6% |

![Distribution by year and source](figures/scoring/distribution_by_year.png)

- Jump rule: a year-over-year change larger than 3 times the median absolute change of that series and larger than 0.02.
- **Flagged jumps:** LM share of zeros, All_external: 2012 0.821 -> 2013 0.758; FinBERT neutral share, pooled: 2010 0.638 -> 2011 0.554 (Nasdaq alone 0.554 -> 0.557); FinBERT neutral share, pooled: 2020 0.527 -> 2021 0.636 (Nasdaq alone 0.600 -> 0.636) [composition change: All_external ends mid-2020 (last panel session 2020-06-12)]; FinBERT neutral share, All_external: 2010 0.646 -> 2011 0.554; FinBERT neutral share, Nasdaq: 2011 0.557 -> 2012 0.665.
- Largest year-over-year change per source and score: LM mean, All_external 2017->2018 +0.048 (not flagged); LM mean, Nasdaq 2018->2019 -0.050 (not flagged); LM mean, pooled 2017->2018 +0.028 (not flagged); FinBERT mean, All_external 2017->2018 +0.073 (not flagged); FinBERT mean, Nasdaq 2020->2021 +0.038 (not flagged); FinBERT mean, pooled 2017->2018 +0.050 (not flagged).
- File boundary: over 2010-2019, when both files are complete, All_external minus Nasdaq averages -0.043 for the LM mean, +0.061 for the FinBERT mean, -2.2 points for the LM share of zeros and -13.2 points for the FinBERT neutral share. The two files carry different headline mixes, so a pooled series changes level when All_external stops even if neither source moves.
- Around 2020: from 2020 to 2021 the pooled series loses All_external (All_external ends mid-2020 (last panel session 2020-06-12)). Pooled moves, flagged or not: LM mean pooled +0.022 (not flagged; Nasdaq alone +0.030); LM share of zeros pooled +6.1 points (not flagged; Nasdaq alone +2.3 points); FinBERT mean pooled -0.024 (not flagged; Nasdaq alone +0.038); FinBERT neutral share pooled +10.9 points (flagged; Nasdaq alone +3.6 points). Where the pooled move is larger than Nasdaq's own, the difference is composition, not a change in tone.
- Consequence: any time-series use of the pooled signal must standardise within source (or per period, as the per-ticker abn_score already does over its own history) and report results per source and per period.

## Date-stamp test

- 98.7% of development-period headlines are date-only (no time of day; `results/tz_audit/time_precision.csv`), so the time zone of the rest cannot be identified and every stamp is treated as a date: news stamped D feeds the first session strictly after D.
- Task 6 compared the sign of date-only headlines that describe a price move with the move at offsets D-1, D and D+1, pre-holdout only. It is a timestamp diagnostic, not a signal test; its hit rates are in `docs/data_notes.md` and are not repeated here. Offset with the highest hit rate:

| pattern | source | period | rows | peak offset |
|---|---|---|---|---|
| shares_trading | All_external | 2009-2019 | 8,068 | D |
| shares_trading | All_external | 2020 | 3,373 | D |
| shares_trading | All_external | all | 11,441 | D |
| moves | All_external | 2009-2019 | 27,628 | D |
| moves | All_external | 2020 | 1,030 | D |
| moves | All_external | all | 28,658 | D |
| moves | Nasdaq | 2009-2019 | 6,551 | D-1 |
| moves | Nasdaq | 2020 | 1,196 | D |
| moves | Nasdaq | 2021 | 925 | D |
| moves | Nasdaq | all | 8,672 | D |

- Reading (ruling 2026-12-03): no source stamps news before publication (that would peak at D+1). Nasdaq 2009-2019 may run up to one day late, which only makes the signal stale. The convention stays for both sources.
- Robustness file `sentiment_daily_shift.parquet`: 146,158 Nasdaq date-only rows of 2009-2019 are assigned the session they would get one day later (203 duplicates dropped against 195 in the canonical build, *all years*). A -1 day shift is not built: it could move news before its publication.

## Price fixes

- Ingestion (Task 4, *all years*): 29,677,722 price rows read, 13,704 ticker-days dropped for a non-positive close/high/low/adj_close, 1,076,400 non-positive opens set to NaN (day kept), 257 rows dropped for missing values; 29,663,761 written. No interpolation.
- Truncated FNSPID files (Task 5): 109 extended from Yahoo to 2021-12-31 (42,643 rows), 26 not on Yahoo (stay truncated), 38 had left the index before the file ended. Returns on each file's first Yahoo row are invalid (adjustment basis changes).
- Vendor splices: returns on 2015-01-02, 2020-07-06 are invalid for every file (FNSPID switches adjustment basis on those dates).
- Jump check against Yahoo: 655 flagged ticker-days on 314 tickers; 77 tickers have no Yahoo reference. Reference mismatch (Yahoo disagrees with FNSPID on a large share of the compared days, so the Yahoo series may follow another instrument in some period): AMCR (23.3% of days flagged), CZR (52.2% of days flagged), TT (27.1% of days flagged).
- None of this touches the scores: the scoring step reads headlines only. It matters for Plan 3, which joins the panel to returns.

## What this means for Plan 3/4

- **abn_score tails.** LM ticker-session means are nearly discrete, so a nearly flat history gives a tiny std and very large z-scores (a std of exactly 0 gives NaN). Development panel: lm: NaN 2.0%, max |abn_score| 70.3, p99 3.37, |abn_score| > 5 on 0.10% of valid rows; lm_headline: NaN 2.0%, max |abn_score| 70.3, p99 3.45, |abn_score| > 5 on 0.12% of valid rows; finbert: NaN 1.8%, max |abn_score| 42.7, p99 2.79, |abn_score| > 5 on 0.01% of valid rows. Plan 3 should winsorize abn_score or floor the std.
- **Window age.** The 60-news-session baseline has no age cap; for sparse tickers it reaches back years. Development, LM: 7.8% of valid rows (27,934 of 357,361) have a baseline older than 2 years (oldest baseline session more than 730 days before t), and 23 follow a gap of more than a year without news. Cap the window by age or report the baseline span.
- **Per-source and per-period reporting.** The sources differ in level and mix (see Distribution); report results per source (by-source panel) and per period (2009-2019, 2020, 2021).
- **+1 day shift robustness.** Rerun on `sentiment_daily_shift.parquet`. Never a -1 day shift in tradable results: it can leak information.
- **Filter variants.** n<=3 without rescue and no filter need about 1.3 h and 2.1 h of FinBERT; LM is seconds.
- **lm_headline** as a robustness check next to pure LM (canonical).
- **Reference mismatch per period** (TT and the other mismatch tickers): check which instrument the price file follows in each period before using its returns.
- **Cluster bootstrap** by date for the reaction-test intervals (one headline sits on several tickers and same-day rows are correlated).
- **LM vs FinBERT.** The two scores agree only moderately (see Agreement); Plan 3 should test them separately rather than averaging them.
