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
and keeps the input index. `ret_co` (overnight) also spans a gap; only `ret_cc_valid` is
provided. Per-member gap counts for the study window: `nsa data price-gaps`
(`results/price_gaps_members.csv`).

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

## FNSPID news timestamps (`nsa data tz-audit`)

- About 99% of FNSPID timestamps are date-only (exactly 00:00:00); only about 56k pre-holdout rows carry a time (`results/tz_audit/time_precision.csv`).
- The time zone of the remaining timed rows is unidentifiable: the reaction test on "shares are trading higher/lower" headlines ties UTC and America/New_York (n=758, hit_rate_same 0.817 vs hit_rate_prev 0.531, after canonicalising tickers). For `All_external.csv` the stamped date is the publication day (the Nasdaq file, the only holdout source, is untested); news stamped D feeds the first session after D to avoid look-ahead.
- Therefore all timestamps are treated as date-only: news stamped D feeds the first session strictly after D. `news.source_tz` is a placeholder, not evidence.
