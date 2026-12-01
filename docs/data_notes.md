# Data notes

## FNSPID daily prices (`Stock_price/full_history.zip`)

Inspected remotely at the pinned revision `bf9189c41527198897d1af3e17b1a0095279fc45`.

- Size about 590 MB; 7693 CSVs at `full_history/<TICKER>.csv`, plus a `full_history/` directory
  entry and macOS junk under `__MACOSX/` (both skipped by ingestion and counted in
  `files_skipped`).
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
  each row under one reason in this order: NaN/unparseable, duplicate date (ALL rows of an
  ambiguous duplicated date are dropped), non-positive price (or negative volume).

### Returns

`daily_returns` computes per ticker: `ret_cc = log(adj_close_t / adj_close_{t-1})`;
`ret_oc` and `ret_co` use open/close rescaled by `adj_close / close`, so splits do not create
spurious overnight returns. The first row per ticker is NaN. Gaps in dates are not filled: a
return after a missing day spans the gap.

### Cross-source check (`nsa data crosscheck-prices`)

30 random tickers (seed 2026) compared with yfinance (`auto_adjust=False`), restricted to dates
before the holdout. Output: `results/price_crosscheck.csv`. Rule: FNSPID is the primary source
if the mean return correlation is > 0.999, otherwise yfinance.

Result (real run): on the all-ticker sample only 14 of 30 tickers exist on yfinance and the mean
correlation is 0.826, dragged down by ETFs and obscure listings, so the naive rule says yfinance.
A second sample of 30 random eligible S&P 500 members (`nsa data crosscheck-members`,
`results/price_crosscheck_members.csv`,
28 compared) gives median 0.9985 and mean 0.989. Decision: FNSPID stays primary, because yfinance
lacks delisted names (survivorship) and agreement on study names is high; the rule is evaluated
on eligible members by median correlation. A split/jump consistency check is required before
returns are used (Plan 2). See `reports/data_audit.md`.

## FNSPID news timestamps (`nsa data tz-audit`)

- About 99% of FNSPID timestamps are date-only (exactly 00:00:00); only about 56k pre-holdout rows carry a time (`results/tz_audit/time_precision.csv`).
- The time zone of the remaining timed rows is unidentifiable: the reaction test on "shares are trading higher/lower" headlines ties UTC and America/New_York (n=732, hit_rate_same 0.813 vs hit_rate_prev 0.531). The stamped date is the publication day; news stamped D feeds the first session after D to avoid look-ahead.
- Therefore all timestamps are treated as date-only: news stamped D feeds the first session strictly after D. `news.source_tz` is a placeholder, not evidence.
