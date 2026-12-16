# news-sentiment-alpha

> Status: Plan 1 (data layer) and Plan 2 (cleaning and headline scoring) done. Next: Plan 3,
> a Phase 1 audit of the original thesis.

**Research question:** Does daily news sentiment contain information about future stock returns
that is not already in prices, once all look-ahead is removed — and does it survive as a tradable
signal after costs?

This repository is a rigorous, look-ahead-free rebuild of my original bachelor thesis:
[Sentiment-Analysis-Using-LSTM-GRU](https://github.com/OliveraBegue/Sentiment-Analysis-Using-LSTM-GRU).

Author: Víctor Olivera Begué. Python package: `nsa` (CLI: `uv run python -m nsa version`).

## Resumen (español)

Este proyecto reconstruye mi TFG con una metodología sin sesgo de anticipación (look-ahead).
Se pregunta si el sentimiento diario de las noticias aporta información sobre los retornos
futuros que no esté ya en los precios.
También evalúa si esa señal sigue siendo rentable tras descontar los costes de transacción.

## Data

News and prices come from FNSPID (CC BY-NC 4.0): Dong, Z., Fan, X., Peng, Z. (2024).
*FNSPID: A Comprehensive Financial News Dataset in Time Series*. arXiv:2402.06698.
Index membership comes from a point-in-time S&P 500 constituents file, and factors from the
Fama-French data library, and the Loughran-McDonald master dictionary (academic use) from
Loughran, T. and McDonald, B. (2011). *When Is a Liability Not a Liability? Textual Analysis,
Dictionaries, and 10-Ks*. Journal of Finance 66(1). Data is never committed to this repository.

The [data audit](reports/data_audit.md) states how each source was checked and where it is
weak: about 99% of news timestamps are date-only, the news source changes between the
development period and the holdout, and the largest companies have little news. Regenerate it
with `uv run python -m nsa report data-audit`.

## Reproduce

Needs about 28 GB of free disk for the raw data (FNSPID news is 5.7 GB and 23 GB; prices
590 MB) plus about 2 GB of processed Parquet, and network access for the downloads. A fresh
rebuild runs these commands in this order from the repository root; each step reads the
outputs of the steps above it (for example `tz-audit` needs the Yahoo jump flags and price
extensions, and `build-sentiment` needs `results/listing_segments.csv`):

```
uv sync
uv run python -m nsa data download            # pinned FNSPID, S&P 500 constituents, Fama-French, LM dictionary
uv run python -m nsa data manifest            # results/raw_manifest.json from data/raw/MANIFEST.json
uv run python -m nsa data ingest-news
uv run python -m nsa data ingest-prices
uv run python -m nsa data ingest-factors
uv run python -m nsa data unmatched-tickers
uv run python -m nsa data build-panel         # news panel, member coverage, go/no-go gate
uv run python -m nsa data crosscheck-prices   # needs network (Yahoo Finance)
uv run python -m nsa data crosscheck-members  # needs network (Yahoo Finance)
uv run python -m nsa data price-rejects
uv run python -m nsa data vendor-splices
uv run python -m nsa data yahoo-aliases       # list accepted Yahoo aliases (--propose: measure new ones)
uv run python -m nsa data jump-check          # needs network (Yahoo Finance)
uv run python -m nsa data extend-prices       # needs network the first time (pinned snapshot after)
uv run python -m nsa data listing-segments
uv run python -m nsa data price-gaps
uv run python -m nsa data tz-audit
uv run python -m nsa report data-audit
uv run python -m nsa text repeated-headlines
uv run python -m nsa text export-finbert      # pinned ProsusAI/finbert revision -> ONNX fp32
uv run python -m nsa text benchmark           # FinBERT titles/s (results/finbert_benchmark.csv)
uv run python -m nsa text score --method lm       # seconds
uv run python -m nsa text score --method finbert  # about 3-4 h on a laptop CPU; resumable
uv run python -m nsa text build-sentiment
uv run python -m nsa text build-sentiment --shift-nasdaq-dateonly
uv run python -m nsa report scoring
```

Time: the downloads depend on bandwidth (roughly an hour on a fast connection); ingesting the
two large news files takes tens of minutes, FinBERT scoring a few hours, and every other step
seconds to a few minutes. The cross-checks, the jump check and the first price extension need
Yahoo Finance, so they can change if Yahoo changes its data (the cross-checks sample tickers
with fixed seeds). A fresh download can be verified against the committed
[`results/raw_manifest.json`](results/raw_manifest.json) (file, source, revision, SHA-256,
size): run `nsa data manifest` and compare the two files. The Fama-French files are not
version-pinned, so their checksums can legitimately differ.

The [data audit](reports/data_audit.md) (Plan 1) and the [scoring audit](reports/scoring_audit.md)
(Plan 2) are rendered by the two `report` commands. The scoring audit covers the headline scope
and filters, the Loughran-McDonald and FinBERT scorers (ONNX parity, speed), how far the two
agree, the score distribution by year and news source, the date-stamp test and the price
fixes. All its statistics cover the development period only, and it contains no return
figures.

The sentiment panel (`data/processed/sentiment_daily*.parquet`, read with
`nsa.data.loaders.load_sentiment`) keeps every ticker of the scoring universe; filter on its
`is_member` column (S&P 500 member on that session; `is_faang` for the five FAANG names) before
any study, see [data notes](docs/data_notes.md).

### Windows / Smart App Control

The project is developed on Windows 11 with Smart App Control on, which blocks unsigned native
binaries, including the `.exe` launchers that `uv` puts in `.venv/Scripts`. Everything still
runs through the signed Python interpreter:

- tests: `uv run python -m pytest` (not `uv run pytest`);
- the CLI: `uv run python -m nsa ...` (not `uv run nsa ...`);
- `hypothesis` is pinned below 6.156, because 6.156 and later ship a native `.pyd` that Smart
  App Control blocks (earlier versions are pure Python);
- the virtual environment was built on the signed python.org CPython 3.12.10 with
  `py -V:3.12 -m venv .venv`, then `uv sync`.

On other systems the shorter `uv run nsa` and `uv run pytest` work the same.

### Provenance stamps and config hashes

Every file in `results/` carries its provenance: JSON files a `_meta` key, CSV and Parquet
files a sibling `<name>.meta.json`, with the commit, a config hash and the time it was written.
The config hash covers every setting value of `configs/default.yaml` (not its comments or
paths) plus the bytes of `configs/ticker_map.yaml`. Artifacts are only rewritten when the
command that makes them is re-run, so they carry different config hashes: a change to any
setting or to the ticker map changes the hash of everything written afterwards, while outputs
of slow or network-bound steps (download, ingestion, cross-checks, jump check, price
extension, alias proposals, scoring) are deliberately not re-run for an unrelated change. A
different hash therefore means "written under another configuration", not "stale"; the commit
in the same stamp says which code wrote it.

Hashes in `results/` at the end of Plan 2 (2026-12-16):

| config hash | written by | artifacts |
|---|---|---|
| `bcfc41854dfd` | current configuration (Plan 2 fix wave) | `build-panel`, `unmatched-tickers`, `price-rejects`, `listing-segments`, `report data-audit` and `report scoring` summaries, `build-sentiment` reports |
| `a86faf79ce10` | FinBERT benchmark and scoring run (Tasks 9-10) | `finbert_benchmark.csv`, `scoring_report.json` |
| `6707fd004fee` | repeated-headline rule (Plan 2, Task 7, 2026-12-03) | `repeated_headlines*.csv` |
| `af0607f95991` | price checks and time-zone audit re-run (Plan 2, Tasks 5-5b, 2026-12-03) | `jump_*.csv`, `price_extension.csv`, `yahoo_alias_candidates.csv`, `vendor_splices.csv`, `price_gaps_members.csv`, `tz_audit/*.csv` |
| none | written before every writer used `write_artifact` | `ingest_*_report.json`, `price_crosscheck*.csv` (network; the code now stamps them on the next run); `raw_manifest.json` is deliberately a plain list, compared byte for byte with a fresh download |

Learning notes: [FinBERT vs a lexicon](docs/learning/finbert-vs-lexicon.md) and
[why int8 quantization failed here](docs/learning/quantization.md).

## License

MIT, see [LICENSE](LICENSE).
