# news-sentiment-alpha

> Status: work in progress.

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

## Data and citation

News data comes from FNSPID (CC BY-NC 4.0): Dong, Z., Fan, X., Peng, Z. (2024).
*FNSPID: A Comprehensive Financial News Dataset in Time Series*. arXiv:2402.06698.
Data is never committed to this repository.

## License

MIT, see [LICENSE](LICENSE).
