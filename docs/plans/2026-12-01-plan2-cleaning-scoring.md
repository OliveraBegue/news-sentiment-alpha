# Plan 2 — Limpieza de datos y puntuación de titulares — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cerrar los pendientes de datos del Plan 1 (cargadores con guardia del holdout, política de precios, fechas inválidas, comprobación de splits, filtro de titulares repetidos, test de fechas del fichero nasdaq) y puntuar todos los titulares relevantes con el léxico Loughran-McDonald y con FinBERT (ONNX int8 en CPU), terminando en un panel diario de sentimiento sin look-ahead y un informe de puntuación.

**Architecture:** Igual que el Plan 1: módulos pequeños en `src/nsa/`, CLI Typer fina. Nuevo paquete `nsa.text` (léxico, FinBERT, caché de puntuaciones) y módulo `nsa.data.loaders` como única puerta de lectura de datos procesados. La CLI se divide en `nsa/cli/data.py`, `nsa/cli/text.py`, `nsa/cli/report.py`.

**Tech Stack:** lo del Plan 1 + `torch` (CPU, índice `https://download.pytorch.org/whl/cpu`), `transformers`, `tokenizers`, `onnxruntime`, `onnx`. Verificado en esta máquina (2026-12-01, tras instalar el VC++ Redistributable): onnxruntime 1.32.0, torch 2.15.0+cpu, transformers 5.24.1, tokenizers 0.23.3, lightgbm 4.7.0 cargan; pandas debe seguir `<3`.

**Spec:** `docs/specs/2026-11-30-tfg-v2-news-sentiment-design.md` (§6–§9) y `docs/plans/plan2-backlog.md` (decisiones confirmadas por Víctor el 2026-12-01).

**Planes siguientes:** Plan 3 = Fase 1 (auditoría del TFG sobre FAANG, escalera de correcciones). Plan 4 = Fase 2 (universo point-in-time operable, IC, Fama-MacBeth, modelos, backtest, registro de pruebas). Plan 5 = congelar especificación, holdout e informes finales.

## Global Constraints

- Rama `plan2-cleaning-scoring` (sale de `plan1-foundation-data`); PR contra `main` cuando termine.
- Python `>=3.12,<3.13`; `pandas>=2.2,<3` (Smart App Control bloquea pandas 3); nunca desactivar Smart App Control.
- Holdout `2022-01-01`: ningún código de este plan lee **retornos o precios** del holdout. Puntuar titulares del holdout está permitido (no contienen retornos).
- Toda lectura de `data/processed/` pasa por `nsa.data.loaders` (Task 3). Prohibido `read_parquet` directo de datos procesados fuera de ese módulo y de los propios escritores.
- Convención de fechas: noticia con fecha D → primera sesión estrictamente posterior a D (`news.date_only_convention: true`).
- Política de precios (Víctor, 2026-12-01): `open <= 0` → `open = NaN` manteniendo el día; `close/high/low/adj_close <= 0` → se elimina ese ticker-día y se cuenta. Sin interpolación.
- FinBERT: modelo `ProsusAI/finbert`, revisión fijada en config; `max_length = 64`; puntuación = `p_pos − p_neg`.
- Léxico Loughran-McDonald `Loughran-McDonald_MasterDictionary_1993-2025.csv` (uso académico; citar Loughran & McDonald 2011); sha256 fijado en config.
- Todo artefacto de `results/` se escribe con `write_artifact` (Task 1): commit, config_hash, fecha.
- Código e informes en inglés; commits con el trailer de co-autoría.

## Review Focus

1. **Look-ahead en el sentimiento anómalo**: el z-score de la sesión t usa solo sesiones < t. Test de propiedades en Task 11.
2. **Puntuaciones mezcladas entre titulares**: la caché se indexa por `headline_hash`; un titular con distinto texto pero mismo hash es imposible (sha1), pero dos textos que normalizan igual comparten puntuación — documentado. Test en Task 10.
3. **Paridad ONNX int8 vs PyTorch fp32**: diferencia de `p_pos − p_neg` < 0,02 en 5.000 titulares y correlación > 0,99. Test en Task 9.
4. **Reanudación del scoring**: interrumpir y relanzar no duplica ni pierde titulares. Test en Task 10.
5. **Precios del holdout**: los cargadores rechazan fechas ≥ holdout salvo `unlock`. Test en Task 3.

---

### Task 1: Dependencias, config_hash completo y `write_artifact`

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `src/nsa/config.py`, `configs/default.yaml`
- Create: `src/nsa/artifacts.py`, `tests/test_artifacts.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `Settings.gate: GateCfg(min_names: int = 100, min_frac: float = 0.30, min_holdout_months: int = 18)` (los usa `build-panel` en lugar de constantes).
  - `Settings.text: TextCfg(finbert_repo: str = "ProsusAI/finbert", finbert_revision: str, max_length: int = 64, batch_size: int = 64, lm_dictionary_sha256: str, repeated_headline_max_tickers: int)` — `finbert_revision` y `lm_dictionary_sha256` se rellenan en Tasks 8–9; `repeated_headline_max_tickers` en Task 7.
  - `config_hash(settings)` incluye además el sha256 de `configs/ticker_map.yaml`.
  - `write_artifact(df_or_obj, path: Path, settings: Settings) -> Path`: escribe CSV/Parquet/JSON según extensión; JSON lleva clave `_meta = {commit, config_hash, written_at}`; CSV/Parquet llevan un fichero hermano `<name>.meta.json` con lo mismo.

- [ ] **Step 1:** `uv add torch --index pytorch=https://download.pytorch.org/whl/cpu` (índice explícito en `pyproject.toml`), `uv add transformers tokenizers onnxruntime onnx`. Comprobar `uv run python -c "import torch, onnxruntime, transformers"`.
- [ ] **Step 2: Tests que fallan**: `test_gate_defaults`, `test_config_hash_changes_with_ticker_map` (copia del yaml con un renombre añadido → hash distinto), `test_write_artifact_json_has_meta`, `test_write_artifact_parquet_sidecar`.
- [ ] **Step 3:** FAIL → implementa → PASS. `build-panel` lee umbrales de `Settings.gate`.
- [ ] **Step 4:** Commit `build: ml deps, gate config and artifact metadata`.

---

### Task 2: Fechas de noticias inválidas en la ingesta

**Files:**
- Modify: `src/nsa/data/news.py`, `src/nsa/data/coverage.py`, `tests/data/test_news.py`, `tests/data/test_coverage.py`

**Interfaces:**
- Produces: `ingest_news(..., valid_from: date = date(2009, 1, 1), valid_to: date | None = None)`; filas con fecha fuera de `[valid_from, valid_to]` cuentan en `rows_rejected_date`. `valid_to` por defecto = fecha de descarga del manifiesto. `build_news_daily` deja de filtrar años < 2009 (el campo `rows_dropped_pre2009` desaparece del informe del panel).

- [ ] **Step 1: Tests que fallan**: `test_epoch_date_rejected_at_ingest` (fila `1969-12-31 00:00:00 UTC` → `rows_rejected_date == 1`), `test_future_date_rejected`.
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Re-ejecuta `nsa data ingest-news` y `nsa data build-panel`; comprueba que `rows_written` baja exactamente 1 y que el gate no cambia.
- [ ] **Step 4:** Commit `fix: reject invalid news dates at ingestion`.

---

### Task 3: Cargadores con guardia del holdout

**Files:**
- Create: `src/nsa/data/loaders.py`, `tests/data/test_loaders.py`
- Modify: `src/nsa/validation/holdout.py` (escritura atómica del log), CLI (flag global `--unlock-holdout REASON`), todos los lectores existentes de `data/processed` (tz-audit, crosscheck, coverage, data-audit)

**Interfaces:**
- Produces:
  - `load_prices(tickers: list[str] | None, settings, guard) -> pd.DataFrame` (canonical `ticker`, columnas de `PriceSchema`).
  - `load_returns(tickers, settings, guard) -> pd.DataFrame` (`daily_returns` sobre `load_prices`).
  - `load_news_daily(settings, guard) -> pd.DataFrame` (guardado sobre `session`).
  - `load_news(columns: list[str], settings, *, until: date | None) -> pd.DataFrame` (titulares; sin retornos, no necesita guardia).
  - `load_factors(settings, guard) -> pd.DataFrame`.
  - Por defecto todos los que llevan `guard` aplican `guard.check` (error si hay filas del holdout); parámetro `truncate: bool = False` para recortar explícitamente.
  - `--unlock-holdout "motivo"` en la CLI llama `guard.unlock(reason, config_hash)`.

- [ ] **Step 1: Tests que fallan**: `test_load_prices_raises_on_holdout_rows`, `test_load_prices_truncate`, `test_load_prices_canonical_and_case` (stem `fb.parquet` → ticker `META`), `test_unlock_flag_logs_reason`, `test_unlock_log_write_is_atomic` (fallo simulado a mitad de escritura no corrompe el log existente), `test_no_raw_read_parquet_outside_loaders` (grep sobre `src/nsa` excluyendo `loaders.py` y los módulos escritores).
- [ ] **Step 2:** FAIL → implementa → migra los lectores → PASS. Re-ejecuta `tz-audit`, `build-panel`, `report data-audit`: los números no cambian.
- [ ] **Step 3:** Commit `feat: guarded data loaders and holdout unlock flag`.

---

### Task 4: Política de precios y retornos sin huecos ocultos

**Files:**
- Modify: `src/nsa/data/prices.py`, `tests/data/test_prices.py`

**Interfaces:**
- Produces:
  - `PriceIngestReport` gana `rows_open_set_nan` y conserva `rows_rejected_nonpositive` solo para close/high/low/adj_close.
  - `daily_returns(prices, sessions: pd.DatetimeIndex) -> pd.DataFrame` añade `gap_sessions: int` (sesiones NYSE perdidas entre la fila anterior y esta); `ret_cc` se calcula igual pero las filas con `gap_sessions > 0` llevan `ret_cc_valid = False`. `ret_oc`/`ret_co` NaN si `open` es NaN. Lanza si hay duplicados `(ticker, date)`. Conserva el índice de entrada.

- [ ] **Step 1: Tests que fallan**: `test_open_zero_kept_as_nan`, `test_adj_close_zero_dropped_and_counted`, `test_gap_flagged` (falta una sesión NYSE → `gap_sessions == 1`, `ret_cc_valid False`), `test_duplicate_rows_raise`, `test_index_preserved`.
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Re-ejecuta `ingest-prices` y `price-rejects`; guarda con `write_artifact` el recuento de huecos en el periodo de estudio para miembros (`results/price_gaps_members.csv`).
- [ ] **Step 4:** Commit `fix: keep days with missing open and flag return gaps`.

---

### Task 5: Comprobación de splits y saltos contra Yahoo

**Files:**
- Create: `src/nsa/data/jumps.py`, `tests/data/test_jumps.py`
- Modify: CLI (`nsa data jump-check`), `crosscheck-members` (empareja por id canónico)

**Interfaces:**
- Produces: `jump_flags(local: pd.DataFrame, reference: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame` con `(ticker, date, local_ret, ref_ret, diff, likely_split_k)` donde `likely_split_k` es el entero k∈{2..10} con `|diff − ln k| < 0.01` o NaN. CLI: todos los tickers que hayan sido miembros en el periodo de desarrollo **más** las 5 FAANG, solo fechas < holdout, con Yahoo como referencia; tickers sin Yahoo se listan aparte. Artefacto `results/jump_flags.csv`. `load_returns` gana `exclude_jump_flags: bool = True` que pone `ret_cc_valid = False` en esos días.

- [ ] **Step 1: Tests que fallan**: `test_split_detected_k2`, `test_small_diff_not_flagged`, `test_missing_reference_listed`, `test_load_returns_excludes_flagged`.
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Ejecución real (red, en segundo plano; ~750 tickers). Comprueba MNST.
- [ ] **Step 4:** Commit `feat: split and jump consistency check against yahoo`.

---

### Task 6: Test de la fecha del fichero nasdaq

**Files:**
- Modify: `src/nsa/data/tz_audit.py`, CLI `tz-audit`, `tests/data/test_tz_audit.py`

**Interfaces:**
- Produces: `date_only_reaction(news, returns, sessions, pattern) -> pd.DataFrame` por `source_file`: n, hit_rate en D, D−1 (sesión previa) y D+1 (sesión siguiente), solo titulares date-only, solo fechas < holdout. Patrones: el de "shares are trading (higher|lower)" y, para nasdaq, uno que exista en ese fichero (el implementador elige uno con ≥ 200 coincidencias en 2009–2021, p. ej. `r"\b(soars?|jumps?|surges?|plunges?|tumbles?|slides?)\b"` sobre el título, con signo positivo/negativo; documentarlo). Artefacto `results/tz_audit/date_only_reaction.csv`.

- [ ] **Step 1: Tests que fallan** con datos sintéticos: fecha = día de publicación → mayor acierto en D; fecha adelantada un día → mayor acierto en D+1.
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Ejecución real. Si nasdaq NO da el mayor acierto en D, para y reporta BLOCKED: la convención de fechas tendría que cambiar para ese fichero (decisión del controlador).
- [ ] **Step 4:** Commit `feat: date-stamp reaction test per news source`.

---

### Task 7: Filtro de titulares repetidos

**Files:**
- Create: `src/nsa/text/__init__.py`, `src/nsa/text/repeats.py`, `tests/text/test_repeats.py`
- Modify: `configs/default.yaml` (`text.repeated_headline_max_tickers`)

**Interfaces:**
- Produces: `headline_ticker_counts(settings) -> pd.DataFrame` (`headline_hash`, `session`, `n_tickers`), y `filter_repeated(news, max_tickers: int) -> tuple[pd.DataFrame, dict]` que quita titulares asociados a más de `max_tickers` tickers en la misma sesión y devuelve recuentos por fuente y año.
- Regla para fijar `max_tickers`: se elige **mirando solo la distribución de `n_tickers` en el periodo de desarrollo**, nunca retornos; valor propuesto 3 (un titular sobre una fusión puede citar 2–3 empresas). Documentar la distribución en el artefacto `results/repeated_headlines.csv`.

- [ ] **Step 1: Tests que fallan**: `test_filter_drops_headline_on_many_tickers`, `test_filter_keeps_two_company_headline`, `test_counts_by_source_year`.
- [ ] **Step 2:** FAIL → implementa → PASS → ejecución real → commit `feat: filter headlines repeated across many tickers`.

---

### Task 8: Léxico Loughran-McDonald

**Files:**
- Create: `src/nsa/text/lexicon.py`, `tests/text/test_lexicon.py`, `tests/fixtures/lm_sample.csv`
- Modify: `src/nsa/data/download.py` (fuente `lm`), CLI `nsa data download --only lm`

**Interfaces:**
- Produces: `load_lm(path) -> LMDictionary` (conjuntos `positive`, `negative`), `lm_score(titles: pd.Series, lm) -> pd.DataFrame` con `n_tokens, n_pos, n_neg, lm_score = (n_pos − n_neg) / max(n_pos + n_neg, 1)`. Tokenización: minúsculas, `[a-z]+`. Negación simple: un término positivo precedido en ≤ 3 tokens por `not|no|never|without` cuenta como negativo (Loughran-McDonald 2011 la usa así para positivos) — test.
- Descarga: Google Drive id `1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF` vía `https://drive.google.com/uc?export=download&id=…`; si devuelve HTML (página de confirmación), seguir el token de confirmación; sha256 se fija en config tras la primera descarga y se verifica después. Si no es descargable automáticamente, documentar el paso manual en el README y reportar.

- [ ] **Step 1: Tests que fallan** con el fixture: `test_counts`, `test_negation_flips_positive`, `test_no_sentiment_words_scores_zero`.
- [ ] **Step 2:** FAIL → implementa → PASS → descarga real → commit `feat: loughran-mcdonald lexicon scoring`.

---

### Task 9: FinBERT en ONNX int8 con test de paridad

**Files:**
- Create: `src/nsa/text/finbert.py`, `tests/text/test_finbert.py`
- Modify: CLI `nsa text export-finbert`, `nsa text benchmark`

**Interfaces:**
- Produces:
  - `export_onnx(repo, revision, out_dir: Path) -> Path` (exporta con `torch.onnx.export`, ejes dinámicos batch y secuencia; cuantización dinámica int8 con `onnxruntime.quantization.quantize_dynamic`). Los `.onnx` van a `data/interim/models/` (ignorado por git).
  - `class FinBertScorer(model_path, tokenizer, max_length=64, batch_size=64, threads=None)` con `score(titles: list[str]) -> np.ndarray` de forma (n, 3) en el orden de etiquetas del modelo (leer `config.id2label`, no asumir).
  - `benchmark(scorer, titles) -> dict` (titulares/s).
- Medido el 2026-12-01 en esta máquina (i7-1185G7, 8 hilos): PyTorch fp32 ≈ 24 titulares/s, PyTorch int8 dinámico ≈ 54/s. ONNX int8 debería mejorar; el benchmark lo confirma.

- [ ] **Step 1: Tests**: `test_label_order_from_config`; `@pytest.mark.slow test_onnx_int8_parity` (5.000 titulares de muestra, semilla 2026: `max |Δ(p_pos − p_neg)| < 0.02` en el percentil 99 y correlación > 0,99 frente a PyTorch fp32).
- [ ] **Step 2:** FAIL → implementa → PASS (incluido el slow, ejecutado una vez en local).
- [ ] **Step 3:** `nsa text benchmark` con 10.000 titulares; anota titulares/s y la estimación total en el informe. Si la estimación supera 12 h, para y reporta (el controlador decide Kaggle).
- [ ] **Step 4:** Commit `feat: finbert onnx int8 scorer with parity test`.

---

### Task 10: Puntuación reanudable con caché

**Files:**
- Create: `src/nsa/text/scoring.py`, `tests/text/test_scoring.py`
- Modify: CLI `nsa text score [--method lm|finbert|both] [--limit N]`

**Interfaces:**
- Produces: `score_headlines(settings, method, *, limit=None) -> ScoringReport`. Alcance: titulares distintos (`headline_hash`) de tickers que hayan sido miembros del S&P 500 en algún momento 2010–2023 **más** las 5 FAANG, tras el filtro de la Task 7. Caché `data/interim/scores/<method>/part-*.parquet` con `(headline_hash, title_norm, p_pos, p_neg, p_neu, score, model_revision)`; antes de cada lote se excluyen hashes ya puntuados; cada lote se escribe de forma atómica. `ScoringReport`: n_candidates, n_cached_before, n_scored, n_failed, seconds.

- [ ] **Step 1: Tests que fallan**: `test_resume_does_not_rescore` (dos ejecuciones con `limit` → la segunda puntúa solo lo nuevo), `test_interrupted_batch_not_half_written`, `test_same_normalized_title_shares_score`, `test_scope_includes_faang_and_members_only`.
- [ ] **Step 2:** FAIL → implementa (con un scorer falso en los tests) → PASS.
- [ ] **Step 3:** Ejecución real `--method lm` (rápida) y `--method finbert` en segundo plano (se espera una noche). Guarda `results/scoring_report.json`.
- [ ] **Step 4:** Commit `feat: resumable cached headline scoring`.

---

### Task 11: Panel diario de sentimiento

**Files:**
- Create: `src/nsa/features/__init__.py`, `src/nsa/features/sentiment.py`, `tests/features/test_sentiment.py`
- Modify: CLI `nsa text build-sentiment`

**Interfaces:**
- Consumes: `load_news` (Task 3), filtro (Task 7), caché de puntuaciones (Task 10), `assign_session` con la convención date-only, `TickerMap`.
- Produces: `data/processed/sentiment_daily.parquet` con `(session, ticker, method, n_headlines, mean_score, sum_score, frac_pos, frac_neg, abn_score)`; `abn_score` = z-score de `mean_score` frente a las últimas 60 sesiones **con noticias** de ese ticker estrictamente anteriores (mínimo 10 observaciones, si no NaN). También la fórmula del TFG `polarity_tfg = (pos − neg) / (pos + neg)` con pos/neg = nº de titulares con `score > 0` / `< 0` (necesaria para el Plan 3).

- [ ] **Step 1: Tests que fallan**: `test_abn_uses_only_past` (hypothesis: alterar sesiones ≥ t no cambia `abn_score` en t), `test_min_history_nan`, `test_session_is_next_after_stamp`, `test_tfg_polarity_formula`.
- [ ] **Step 2:** FAIL → implementa → PASS → ejecución real → commit `feat: daily sentiment panel`.

---

### Task 12: Informe de puntuación

**Files:**
- Create: `src/nsa/reporting/scoring_report.py`, `tests/reporting/test_scoring_report.py`, `reports/scoring_audit.md` (generado), figuras en `reports/figures/scoring/`
- Modify: CLI `nsa report scoring`, `README.md`, `docs/learning/` (notas `finbert-vs-lexicon.md`, `quantization.md`)

**Interfaces:**
- Produces: `render_scoring_report(results_dir, out_md, fig_dir)`. Secciones: Scope and filters (Task 7 recuentos), Lexicon, FinBERT (paridad, benchmark, tiempos reales), Agreement (correlación de Spearman LM vs FinBERT por año y fuente, matriz de signos), Distribution (por año y fuente: la señal no debe tener saltos al cambiar de fichero — si los tiene, se dice), Date-stamp test (Task 6), Price fixes (Tasks 4–5), What this means for Plan 3/4. Sin ninguna cifra de retornos futuros.

- [ ] **Step 1:** Test que falla con artefactos sintéticos (todas las secciones, figuras existentes, falla si falta un artefacto).
- [ ] **Step 2:** FAIL → implementa → PASS → render real, cruzar cada cifra con su artefacto.
- [ ] **Step 3:** Commit `docs: scoring audit report`, push, CI en verde.
- [ ] **Step 4: Parada.** Presentar a Víctor el informe antes de escribir el Plan 3.
### Task 5b: Extensión con Yahoo de ficheros de precios truncados (insertada por el controlador, 2026-12-02)

**Motivo:** 173 de 587 ficheros de precios de miembros del S&P 500 en el periodo de estudio terminan a mediados de 2020 (109 el 2020-07-02, 35 el 2020-06-19, 29 el 2020-04-01), incluidos GOOGL, NFLX y FB/META. La Fase 1 (FAANG 2017-08..2021-12) y la Fase 2 necesitan precios hasta 2021-12-31. Decisión de Víctor: FNSPID principal, Yahoo secundario.

**Files:**
- Create: `src/nsa/data/extend.py`, `tests/data/test_extend.py`
- Modify: `src/nsa/data/loaders.py` (fusión de fuentes), `src/nsa/data/download.py` / manifiesto, CLI `nsa data extend-prices`, `docs/data_notes.md`, `src/nsa/reporting/data_audit.py`

**Interfaces:**
- `find_truncated(settings) -> pd.DataFrame`: tickers (miembros del periodo de desarrollo + AAPL, AMZN, META, NFLX, GOOGL) cuyo último día FNSPID (antes del holdout) es anterior a 2021-12-31 Y cuya pertenencia al S&P 500 (o la condición FAANG) sigue después de esa fecha; columnas ticker, ticker_raw, fnspid_last_date, membership_end, needs_extension.
- `extend_prices(truncated, settings) -> ExtendReport`: para cada ticker, descarga Yahoo (`fetch_yfinance`, auto_adjust=False) desde el día siguiente al último FNSPID hasta 2021-12-31 inclusive — NUNCA fechas >= holdout_start (pasa por `guard.check`). Guarda una instantánea fija en `data/raw/yahoo/<YYYY-MM-DD>/<TICKER>.parquet`, añade cada fichero al MANIFEST (sha256, bytes, source "yahoo", revision = fecha de la instantánea) y regenera `results/raw_manifest.json`. Escribe la extensión procesada en `data/processed/prices_ext/<TICKER>.parquet` (NO modificar `data/processed/prices/`). Reutilizar la instantánea si ya existe y su sha coincide (reproducible sin volver a descargar).
- `load_prices` fusiona FNSPID + extensión por ticker canónico con columna `source` ∈ {fnspid, yahoo}; si hay solapamiento de fechas gana FNSPID; el primer día de la extensión (la unión) tiene ret_cc_valid y ret_co_valid False en `load_returns` (como un empalme). Las reglas de segmentos, saltos y empalmes siguen aplicándose.
- `ExtendReport`: n_candidates, n_extended, n_missing_on_yahoo (lista), n_rows_added, por ticker la primera/última fecha añadida. Artefacto `results/price_extension.csv` vía write_artifact.

**Steps:**
- [ ] Tests que fallan (datos sintéticos, Yahoo simulado): `test_find_truncated_uses_membership`, `test_extension_never_reaches_holdout`, `test_fnspid_wins_on_overlap`, `test_join_day_invalid`, `test_snapshot_reused_when_sha_matches`, `test_source_column`.
- [ ] FAIL → implementa → PASS.
- [ ] Ejecución real (red): `uv run nsa data extend-prices`. Comprobar GOOGL, NFLX, META hasta 2021-12-31 y la continuidad de nivel en la unión (comparar el ratio adj_close Yahoo/FNSPID del último día común si existe; documentarlo). Si Yahoo no tiene un ticker, listarlo.
- [ ] Documentar en data_notes y en la auditoría de datos: nº de ficheros extendidos, que la base de ajuste puede diferir en la unión (los niveles no son comparables a través de ella), y que las devoluciones del día de unión son inválidas.
- [ ] Commit `feat: extend truncated price files with a pinned yahoo snapshot`, push, CI.
