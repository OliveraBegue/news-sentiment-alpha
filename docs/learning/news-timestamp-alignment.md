# News timestamp alignment

## What it is

Aligning news with returns means deciding, for each headline, which trading session's return
it may be used to predict. A headline can only predict returns that happen after it was
published, and after you could have read it and traded.

## Why it matters

Get this wrong by even one day and the study has **look-ahead bias**: a headline such as
"shares are trading higher" is matched with the same day's return it describes, and the
"signal" looks spectacular. This is one of the most common reasons news-sentiment results fail
to replicate. Two details make it hard: the time zone of a timestamp (a 21:00 UTC headline is
16:00 in New York in winter and 17:00 in summer, after the close either way) and daylight saving
(15:30 New York is 19:30 UTC in summer, 20:30 UTC in winter).

## How this repo does it

- `assign_session` (`src/nsa/data/calendar.py`) maps a timestamp to a session with a cutoff:
  news counts for session t only if it arrives strictly before 15:30 New York time on t
  (earlier on half days). Time zones are converted with the IANA database, so daylight saving
  is handled.
- The audit (`nsa data tz-audit`) found that about 99% of FNSPID timestamps are date-only and
  that the time zone of the rest cannot be identified. A reaction test showed that, for
  `All_external.csv`, the stamped date is the publication day (732+ timed headlines, and an
  independent check on 11,442 date-only ones). The Nasdaq file, 100% date-only and the only
  source in the holdout, is untested: if its stamps were ever earlier than publication, the
  convention below would leak there.
- So the repo uses one conservative rule (`news.date_only_convention: true`): news stamped on
  day D feeds the first session strictly after D. It does not depend on the unknown clock time zone, and does not use a headline too early provided the stamped date is not earlier than publication; the
  price paid is losing any same-day reaction.

## Reference

Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock
market. *Journal of Finance*, 62(3), 1139-1168.
