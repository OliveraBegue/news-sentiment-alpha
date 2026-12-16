# news-sentiment-alpha

> Status: Plan 1 (data layer) and Plan 2 (cleaning and headline scoring) done. Next: Plan 3,
> a Phase 1 audit of the original thesis.

**Research question:** Does daily news sentiment contain information about future stock returns
that is not already in prices, once all look-ahead is removed — and does it survive as a tradable
signal after costs?

This repository is a rigorous, look-ahead-free rebuild of my original bachelor thesis:
[Sentiment-Analysis-Using-LSTM-GRU](https://github.com/OliveraBegue/Sentiment-Analysis-Using-LSTM-GRU).

Author: Víctor Olivera Begué. Python package: `nsa` (CLI: `uv run nsa version`).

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
with `uv run nsa report data-audit`.

## Reproduce

Needs about 28 GB of free disk for the raw data (FNSPID news is 5.7 GB and 23 GB; prices
590 MB) plus about 2 GB of processed Parquet, and network access for the downloads. Run the
steps in this order from the repository root (`nsa` is `uv run nsa`):

```
uv sync
uv run nsa data download          # pinned FNSPID, S&P 500 constituents, Fama-French, LM dictionary
uv run nsa data manifest          # write results/raw_manifest.json from data/raw/MANIFEST.json
uv run nsa data ingest-news
uv run nsa data ingest-prices
uv run nsa data ingest-factors
uv run nsa data tz-audit
uv run nsa data unmatched-tickers
uv run nsa data build-panel
uv run nsa data crosscheck-prices      # needs network (Yahoo Finance)
uv run nsa data crosscheck-members     # needs network (Yahoo Finance)
uv run nsa data price-rejects
uv run nsa report data-audit
```

Time: the downloads depend on bandwidth (roughly an hour on a fast connection); ingesting the
two large news files takes tens of minutes, `tz-audit` about a minute, and the rest is a few
minutes. The two cross-checks sample tickers randomly (fixed seeds) and need Yahoo Finance,
so they can change if Yahoo changes its data. A fresh download can be verified against the
committed [`results/raw_manifest.json`](results/raw_manifest.json) (file, source, revision,
SHA-256, size): run `nsa data manifest` and compare the two files. The Fama-French files are
not version-pinned, so their checksums can legitimately differ.

### Cleaning and scoring (Plan 2)

The [scoring audit](reports/scoring_audit.md) covers the headline scope and filters, the
Loughran-McDonald and FinBERT scorers (ONNX parity, speed), how far the two agree, the score
distribution by year and news source, the date-stamp test and the price fixes. All its
statistics cover the development period only, and it contains no return figures. On Windows,
use `uv run python -m nsa` where `nsa` is blocked by Smart App Control.

```
uv run nsa data price-gaps
uv run nsa data listing-segments
uv run nsa data vendor-splices
uv run nsa data yahoo-aliases              # list accepted Yahoo aliases (--propose: measure new ones)
uv run nsa data jump-check                 # needs network (Yahoo Finance)
uv run nsa data extend-prices              # needs network the first time (pinned snapshot after)
uv run nsa text repeated-headlines
uv run nsa text export-finbert             # pinned ProsusAI/finbert revision -> ONNX fp32
uv run nsa text benchmark                  # FinBERT titles/s (results/finbert_benchmark.csv)
uv run nsa text score --method lm          # seconds
uv run nsa text score --method finbert     # about 3-4 h on a laptop CPU; resumable
uv run nsa text build-sentiment
uv run nsa text build-sentiment --shift-nasdaq-dateonly
uv run nsa report scoring
```

Learning notes: [FinBERT vs a lexicon](docs/learning/finbert-vs-lexicon.md) and
[why int8 quantization failed here](docs/learning/quantization.md).

## License

MIT, see [LICENSE](LICENSE).
