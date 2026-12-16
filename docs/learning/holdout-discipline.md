# Holdout discipline

## What it is

A holdout is a final slice of data, here 2022-01-01 onward, that is set aside before research
starts and looked at once, at the end, to test the finished model. All design choices
(features, thresholds, models) are made on the development period only.

## Why it matters

Every time a researcher looks at results and adjusts something, the data is used a little to
choose the model. After enough rounds the model fits the noise of that data (**overfitting by
research process**, or data snooping), and its backtest overstates what it will earn. A holdout
that was never touched is the only clean estimate left. Once it has been peeked at, it is just
more development data, and there is no way to "un-see" it.

## How this repo does it

- `HoldoutGuard` (`src/nsa/validation/holdout.py`) offers `truncate` and `check`: `check`
  raises an error if a frame contains any row dated on or after the holdout start (unless an
  unlock with a reason is recorded in a log file), and `truncate` cuts a frame to pre-holdout
  dates.
- Prices and returns are read through guarded loaders (`nsa.data.loaders`); each takes the
  guard and either raises on holdout rows or, with an explicit `truncate=True`, cuts them.
- `nsa --unlock-holdout REASON <command>` unlocks the guard and appends the reason and config
  hash to `results/holdout_log.json`, but only for a command whose load runs untruncated. Every
  current command reads with `truncate=True`, so the flag is an error for all of them ("this
  command does not read holdout data; --unlock-holdout has no effect") and nothing is logged.
- The coverage gate needed to know whether the holdout has enough news. `holdout_coverage`
  takes no prices and outputs only counts; a test checks its signature has no price or return
  input. The data audit shows these counts and no holdout returns.

## Reference

Bailey, D. H., Borwein, J. M., López de Prado, M. and Zhu, Q. J. (2014). Pseudo-mathematics
and financial charlatanism: The effects of backtest overfitting on out-of-sample performance.
*Notices of the AMS*, 61(5), 458-471.
