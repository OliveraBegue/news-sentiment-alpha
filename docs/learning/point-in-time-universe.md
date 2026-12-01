# Point-in-time universe

## What it is

A point-in-time universe is the set of stocks you could actually have traded on each date,
using only what was known on that date. For "S&P 500 stocks" this means the index members on
that day, not today's members.

## Why it matters

If you backtest on today's S&P 500 list, every stock in the sample is by construction a
company that survived and grew enough to be in the index today. Companies that went bankrupt,
were acquired or shrank out of the index are missing. This is **survivorship bias**: it
inflates past returns and can make a signal look better than it was. A second trap is
**ticker changes**: FB became META, BB&T became Truist (TFC). If news, prices and membership
are joined on raw symbols, the same company is split into two, or two companies are merged
under one reused symbol.

## How this repo does it

- Membership comes from the pinned `fja05680/sp500` file, which lists the members on every
  change date; `members_on(d)` answers "who was in the index on d" (`src/nsa/data/universe.py`).
- Every symbol is mapped to a **canonical id**, the company's most recent symbol, through
  `configs/ticker_map.yaml`. Each rename is backed by evidence in the data (a headline
  announcing it, old and new news abutting, or price history carried by the new symbol).
  Symbols reused by different companies are deliberately not mapped.
- Case and share-class separators are normalised (`nvda` -> NVDA, BRK-B -> BRK.B).
- The data audit measures what is still missing: 21.8% of development-period members have no
  price file, mostly companies that left the index. That residual survivorship bias is stated,
  not hidden.

## Reference

Elton, E. J., Gruber, M. J. and Blake, C. R. (1996). Survivorship bias and mutual fund
performance. *Review of Financial Studies*, 9(4), 1097-1120.
