# Plan 2 backlog (carried over from Plan 1 reviews)

Items found while building and reviewing the data layer (Plan 1) that must be handled before or during Plan 2 (headline scoring + Phase 1 audit of the thesis). Ordered by priority.

## Before any return is used
1. **Guarded loaders.** Add `load_prices`, `load_returns`, `load_news_daily` (guarded on `session`) and `load_factors` built on `HoldoutGuard`, plus a CLI `--unlock-holdout` flag that logs to `results/holdout_log.json`. No raw `read_parquet` of processed data outside these loaders. `daily_returns` is currently unguarded.
2. **Price gaps.** Rows with `open <= 0` are dropped today, so the next `ret_cc` can silently span 2+ days. Change to `open = NaN` (keep close / adj_close); add a duplicate and gap guard to `daily_returns`; keep its index stable.
3. **Split/jump consistency check.** Flag days where FNSPID and Yahoo `ret_cc` differ by > 1% for eligible members (e.g. MNST: one ln 2 jump) before returns are used.
4. **Point-in-time tradable universe.** Member of the S&P 500 on t, price available on t, trailing news coverage (e.g. 252 sessions) computed only from data before t. The whole-period "eligible" set from the gate must not be used as a fixed universe.
5. **Nasdaq date-stamp test.** The "stamped date = publication day" evidence covers All_external.csv only. Run a same-day vs next-day sign test on nasdaq development rows (2020–2021) before relying on the holdout.

## Data quality
6. **Repeated headlines.** In 2023 one headline is attached to many tickers (944,176 rows; 191,008 distinct headlines). Filter multi-ticker repeated headlines before scoring sentiment; aggregate on (canonical id, headline_hash, session).
7. **Mega-cap gap.** MSFT is absent from All_external.csv; AAPL, AMZN and META have very few development-period headlines. Results must be read as "S&P 500 ex. the largest names" unless another source fills the gap.
8. **Source shift.** Development is dominated by All_external.csv (ends 2020-06-11); the holdout is 100% nasdaq. Report every result per source and per period.
9. **crosscheck-members** should match price files by canonical id (FB → META), not upper-cased stem.

## Reproducibility and config
10. `config_hash` must cover `configs/ticker_map.yaml` and the gate thresholds (currently hard-coded in the CLI) before the spec freeze.
11. A `write_artifact` helper that stores commit, config_hash and date in every results file.
12. Split `cli.py` (business logic and SQL into modules; data vs report commands); one SQL-path escaping helper.
13. Atomic write for the holdout unlock log (temp file + `os.replace`) — required before Plan 4.

## Research design
14. Consider the open-execution variant (signal from news stamped D, executed at the open of D+1) as a main specification: with date-only stamps the close-of-next-session rule gives up the D+1 intraday reaction.
