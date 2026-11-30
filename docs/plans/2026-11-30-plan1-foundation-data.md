# Plan 1 — Base del repo y datos (M0 + M1) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear el repo `news-sentiment-alpha` con su base de ingeniería (entorno, CLI, CI, guardia del holdout, calendario y regla de corte horario) y la capa de datos completa: noticias FNSPID, precios, universo point-in-time del S&P 500 y factores. Termina con un informe de auditoría de datos que decide si se sigue con el diseño de sección cruzada.

**Architecture:** Paquete Python `nsa` en `src/` con módulos pequeños por responsabilidad. Scripts finos expuestos como CLI Typer (`uv run nsa …`, que sustituye al Makefile porque `make` no existe en este Windows). Los datos grandes se convierten de CSV a Parquet particionado con DuckDB en streaming. Todo lo que toca fechas pasa por la guardia del holdout.

**Tech Stack:** Python 3.12 (gestionado por uv 0.13), pandas, numpy, pyarrow, duckdb, pandera, pydantic, PyYAML, typer, huggingface_hub, pandas_market_calendars, yfinance, requests, matplotlib · pytest, hypothesis, ruff · GitHub Actions.

**Spec:** `docs/specs/2026-11-30-tfg-v2-news-sentiment-design.md` (se copia al repo en la Task 1).

**Planes siguientes (no incluidos aquí):** Plan 2 = puntuación de titulares (léxico + FinBERT ONNX) + Fase 1 (auditoría del TFG). Plan 3 = Fase 2 (señal, estadística, modelos, backtest, registro de pruebas). Plan 4 = congelar la especificación, ejecutar el holdout e informes finales. Se escriben cuando termine el anterior, porque dependen de lo que salga de la auditoría de datos.

## Global Constraints

- Repo local: `C:\Users\victo\Documents\Claude\Github\news-sentiment-alpha`; remoto `OliveraBegue/news-sentiment-alpha`, público, licencia MIT.
- Python `>=3.12,<3.13` fijado con `uv python pin 3.12`; `uv.lock` se compromete.
- Código, docstrings, README e informes en inglés; el README lleva un resumen en español.
- Nunca se suben datos a git: `data/` y `results/cache/` en `.gitignore`.
- FNSPID: dataset `Zihan1004/FNSPID`, revisión fijada `bf9189c41527198897d1af3e17b1a0095279fc45`; licencia CC BY-NC 4.0; citar arXiv:2402.06698.
- Constituyentes S&P 500: repo `fja05680/sp500` (MIT), commit fijado `a2430f2af0c79ddf0748e91de11bdeb1616ab5a7`, fichero `S&P 500 Historical Components & Changes (Updated).csv` (columnas `date,tickers`).
- Holdout: `2022-01-01` en adelante, bloqueado por defecto.
- Corte horario: una noticia cuenta para la sesión *t* solo si su hora en `America/New_York` es **estrictamente anterior** a las `15:30` de *t*.
- Sin interpolación ni relleno hacia atrás en ninguna serie.
- Ruff (`line-length = 100`) y pytest deben pasar en CI antes de cada merge.

## Review Focus

1. **Zona horaria real de FNSPID**: el campo dice "UTC", pero puede no serlo. La conversión debe ser configurable (`news.source_tz`) y la Task 7 la verifica. Test en Task 4: el mismo instante en dos zonas de origen distintas cae en sesiones distintas cuando cruza el corte.
2. **Cambios de horario de verano (DST)**: 15:30 ET corresponde a 19:30 UTC en verano y a 20:30 UTC en invierno. Test en Task 4 con fechas a ambos lados del cambio de marzo.
3. **Tickers renombrados (FB→META, etc.)**: noticias, precios y constituyentes deben unirse por un identificador canónico. Test en Task 9.
4. **Filas CSV malformadas** en los ficheros de 5,7 y 23 GB (comillas, saltos de línea dentro del artículo): se cuentan y reportan, nunca se descartan en silencio. Test en Task 6.
5. **Acceso accidental al holdout** desde cualquier cargador. Test en Task 3, más uno de integración en Task 11 que verifica que el informe de auditoría no lee retornos del holdout, solo cobertura.

---

### Task 1: Esqueleto del repo, entorno, CLI y CI

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `LICENSE`, `README.md`, `src/nsa/__init__.py`, `src/nsa/cli.py`, `tests/test_cli.py`, `.github/workflows/ci.yml`, `docs/specs/2026-11-30-tfg-v2-news-sentiment-design.md` (copia), `docs/plans/2026-11-30-plan1-foundation-data.md` (copia)
- Create (vacías con `.gitkeep`): `configs/`, `data/raw/`, `data/interim/`, `data/processed/`, `results/`, `reports/`, `notebooks/`, `scripts/`, `docs/learning/`

**Interfaces:**
- Produces: `nsa.__version__: str = "0.1.0"`; `nsa.cli.app: typer.Typer` con subgrupos vacíos `data`, `report` que las tareas siguientes rellenan; comando `nsa version`.

- [ ] **Step 1:** `git init` en la ruta del repo, `uv init --package --name nsa --python 3.12`, `uv python pin 3.12`. Añade dependencias de runtime y de desarrollo (`uv add --dev pytest hypothesis ruff`). En `pyproject.toml`: `[project.scripts] nsa = "nsa.cli:app"`, `[tool.ruff] line-length = 100`, `[tool.ruff.lint] select = ["E","F","I","B","UP"]`, `[tool.pytest.ini_options] testpaths = ["tests"]`, y marca `slow` para tests que requieren red o datos reales.
- [ ] **Step 2: Test que falla**

```python
from typer.testing import CliRunner
from nsa.cli import app


def test_version_command():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout
```

- [ ] **Step 3:** `uv run pytest tests/test_cli.py -v` → FAIL (falta `nsa.cli`).
- [ ] **Step 4:** Implementa `app` y `version` en `src/nsa/cli.py`.
- [ ] **Step 5:** `uv run pytest -v` → PASS; `uv run ruff check . && uv run ruff format --check .` → sin errores.
- [ ] **Step 6:** `.gitignore`: `data/**` excepto `.gitkeep`, `results/cache/`, `.venv/`, `__pycache__/`, `*.onnx`. CI (`ubuntu-latest`): `astral-sh/setup-uv`, `uv sync --frozen`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -m "not slow"`.
- [ ] **Step 7:** README mínimo: título, pregunta de investigación (spec §5), estado "work in progress", enlace al TFG original, cita de FNSPID, resumen de 3 líneas en español.
- [ ] **Step 8:** Commit `chore: scaffold repo, cli, ci`. Crea el remoto con `gh repo create OliveraBegue/news-sentiment-alpha --public --source . --push` **solo después de confirmarlo con Víctor en el chat**. Comprueba que CI pasa en verde con `gh run watch`.

---

### Task 2: Configuración tipada

**Files:**
- Create: `src/nsa/config.py`, `configs/default.yaml`, `tests/test_config.py`

**Interfaces:**
- Produces:
  - `class Settings(pydantic.BaseModel)` con los campos `paths: Paths`, `dates: Dates`, `news: NewsCfg`, `sources: Sources`.
  - `Paths(root: Path, raw: Path, interim: Path, processed: Path, results: Path, reports: Path)`.
  - `Dates(dev_start: date, holdout_start: date = 2022-01-01, data_end: date)`.
  - `NewsCfg(source_tz: str = "UTC", cutoff: time = 15:30, market_tz: str = "America/New_York")`.
  - `Sources(fnspid_repo: str, fnspid_revision: str, sp500_repo: str, sp500_commit: str)`.
  - `load_settings(path: Path | None = None) -> Settings`: sin argumento lee `configs/default.yaml`. Las rutas relativas se resuelven respecto a la raíz del repo.
  - `config_hash(settings: Settings) -> str`: sha256 de 12 caracteres del JSON canónico.

- [ ] **Step 1: Tests que fallan**

```python
def test_defaults_match_spec():
    s = load_settings()
    assert s.dates.holdout_start == date(2022, 1, 1)
    assert s.news.cutoff == time(15, 30)
    assert s.news.market_tz == "America/New_York"
    assert s.sources.fnspid_revision == "bf9189c41527198897d1af3e17b1a0095279fc45"

def test_holdout_after_dev_start_validated(tmp_path):
    # yaml con holdout_start <= dev_start -> pydantic.ValidationError

def test_config_hash_stable_and_sensitive():
    s = load_settings()
    assert config_hash(s) == config_hash(load_settings())
    assert config_hash(s) != config_hash(s.model_copy(update={"news": s.news.model_copy(update={"source_tz": "America/New_York"})}))
```

- [ ] **Step 2:** `uv run pytest tests/test_config.py -v` → FAIL.
- [ ] **Step 3:** Implementa los modelos, el validador y el YAML. `dev_start: 2010-01-01` y `data_end: 2023-12-31` son provisionales hasta la auditoría de la Task 11; anótalo como comentario en el YAML.
- [ ] **Step 4:** Tests → PASS. Commit `feat: typed settings`.

---

### Task 3: Guardia del holdout

**Files:**
- Create: `src/nsa/validation/__init__.py`, `src/nsa/validation/holdout.py`, `tests/validation/test_holdout.py`

**Interfaces:**
- Consumes: `Settings.dates.holdout_start`, `Settings.paths.results`.
- Produces:
  - `class HoldoutLockedError(RuntimeError)`.
  - `class HoldoutGuard`, construido con `(holdout_start: date, log_path: Path)`.
  - `HoldoutGuard.check(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame`: devuelve `df` intacto si no hay fechas ≥ `holdout_start`. Si las hay y está bloqueado, lanza `HoldoutLockedError`.
  - `HoldoutGuard.truncate(df, date_col="date") -> pd.DataFrame`: devuelve solo las filas anteriores al holdout, sin error.
  - `HoldoutGuard.unlock(reason: str, config_hash: str) -> None`: añade `{"timestamp", "reason", "config_hash"}` a `log_path` (lista JSON) y desbloquea esa instancia.
  - `HoldoutGuard.n_unlocks() -> int`.
  - `guard_from_settings(s: Settings) -> HoldoutGuard`, con `log_path = results/holdout_log.json`.

- [ ] **Step 1: Tests que fallan**: `test_check_passes_dev_only`, `test_check_raises_on_holdout_row` (una fila en `2022-01-03`), `test_boundary_date_is_holdout` (`2022-01-01` exacto lanza error), `test_truncate_drops_holdout_rows`, `test_unlock_logs_and_allows` (tras `unlock`, `check` no lanza; el log tiene 1 entrada con `reason` y `config_hash`), `test_unlock_count_accumulates_across_instances` (dos instancias sobre el mismo log → `n_unlocks() == 2`), `test_tz_aware_datetimes_supported` (columna `datetime64[ns, America/New_York]`).
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Commit `feat: holdout guard`.

---

### Task 4: Calendario NYSE y asignación de noticias a sesión

**Files:**
- Create: `src/nsa/data/__init__.py`, `src/nsa/data/calendar.py`, `tests/data/test_calendar.py`

**Interfaces:**
- Produces:
  - `trading_sessions(start: date, end: date) -> pd.DatetimeIndex`: sesiones NYSE (naive, normalizadas a medianoche) según `pandas_market_calendars`.
  - `assign_session(ts: pd.Series, sessions: pd.DatetimeIndex, source_tz: str, cutoff: time, market_tz: str) -> pd.Series`. Recibe timestamps naive interpretados en `source_tz` y devuelve la sesión asignada (naive date), con `NaT` si cae después de la última sesión.

  Regla: se convierte a `market_tz`. Si el día local es sesión y la hora local es estrictamente anterior a `cutoff`, se asigna esa sesión. Si no, se asigna la primera sesión con fecha posterior al día local. En días de cierre anticipado (13:00 ET) se usa igualmente `cutoff`, pero sin pasar del cierre real: el corte efectivo es `min(cutoff, cierre − 30 min)`.

- [ ] **Step 1: Tests que fallan** (valores exactos):

```python
S = trading_sessions(date(2021, 3, 1), date(2021, 12, 31))
cfg = dict(sessions=S, cutoff=time(15, 30), market_tz="America/New_York")

def test_before_cutoff_same_session():
    # 2021-03-10 19:29 UTC = 14:29 EST -> 2021-03-10
def test_at_cutoff_goes_next_session():
    # 2021-03-10 20:30 UTC = 15:30 EST -> 2021-03-11
def test_dst_summer_offset():
    # 2021-03-15 19:29 UTC = 15:29 EDT -> 2021-03-15 ; 19:30 UTC -> 2021-03-16
def test_weekend_goes_to_monday():
    # 2021-03-13 (sábado) 15:00 UTC -> 2021-03-15
def test_holiday_goes_next_session():
    # 2021-07-05 (festivo observado) 14:00 UTC -> 2021-07-06
def test_early_close_day():
    # 2021-11-26 (cierre 13:00): 17:20 UTC = 12:20 EST -> 2021-11-26 ; 17:40 UTC = 12:40 EST -> 2021-11-29
def test_source_tz_changes_assignment():
    # mismo naive "2021-03-10 16:00": source_tz="UTC" -> 2021-03-10 ; source_tz="America/New_York" -> 2021-03-11
```

- [ ] **Step 2:** FAIL → implementa con operaciones vectorizadas (`searchsorted` sobre `S`) → PASS.
- [ ] **Step 3:** Test de propiedades con `hypothesis`: para cualquier timestamp, la sesión asignada es ≥ la fecha local y es una sesión válida.
- [ ] **Step 4:** Commit `feat: nyse calendar and news session assignment`.

---

### Task 5: Descarga de fuentes con versión fijada

**Files:**
- Create: `src/nsa/data/download.py`, `tests/data/test_download.py`
- Modify: `src/nsa/cli.py` (comando `nsa data download [--only fnspid-news|fnspid-prices|sp500|ff]`)

**Interfaces:**
- Consumes: `Settings.sources`, `Settings.paths.raw`.
- Produces:
  - `download_fnspid(raw_dir: Path, revision: str, files: list[str]) -> list[Path]`. Usa `huggingface_hub.hf_hub_download(repo_id="Zihan1004/FNSPID", repo_type="dataset", revision=revision, filename=f, local_dir=raw_dir / "fnspid")`.
  - `FNSPID_FILES = ["Stock_news/All_external.csv", "Stock_news/nasdaq_exteral_data.csv", "Stock_price/full_history.zip"]`.
  - `download_sp500(raw_dir: Path, commit: str) -> Path`, desde `https://raw.githubusercontent.com/fja05680/sp500/{commit}/S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv`.
  - `download_ff(raw_dir: Path) -> list[Path]`, que baja `F-F_Research_Data_Factors_daily_CSV.zip` y `F-F_Momentum_Factor_daily_CSV.zip` de `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/`.
  - Cada descarga escribe `raw_dir/MANIFEST.json` con `{file, source_url_or_repo, revision, sha256, bytes, downloaded_at}`.

- [ ] **Step 1: Tests que fallan** (red simulada con `monkeypatch`): `test_fnspid_uses_pinned_revision` (se llama a `hf_hub_download` con `revision` igual al hash fijado), `test_manifest_written_with_sha256`, `test_existing_file_with_matching_sha_skips_download`.
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Test `@pytest.mark.slow` que descarga de verdad el CSV del S&P 500 y comprueba la cabecera `date,tickers`.
- [ ] **Step 4:** Ejecución real: `uv run nsa data download`. Son unos 30 GB y puede tardar horas; lánzalo en segundo plano. Verifica `MANIFEST.json`.
- [ ] **Step 5:** Commit `feat: pinned data downloads with manifest`.

---

### Task 6: Ingesta de noticias FNSPID a Parquet

**Files:**
- Create: `src/nsa/data/news.py`, `src/nsa/data/schemas.py`, `tests/data/test_news.py`, `tests/fixtures/fnspid_all_external_sample.csv`, `tests/fixtures/fnspid_nasdaq_sample.csv`
- Modify: `src/nsa/cli.py` (`nsa data ingest-news`)

**Interfaces:**
- Produces:
  - `NewsSchema` (pandera) con columnas `ts_source: datetime64[ns]` (naive, tal cual viene en origen), `ticker_raw: str`, `title: str`, `title_norm: str`, `headline_hash: str` (sha1 de 40 hex sobre `title_norm`), `publisher: str | null`, `url: str | null`, `source_file: str`.
  - `normalize_title(s: str) -> str`: minúsculas, espacios colapsados, sin espacios al inicio o final, comillas tipográficas pasadas a ASCII.
  - `ingest_news(csv_paths: list[Path], out_dir: Path) -> IngestReport`. Usa DuckDB `read_csv` leyendo solo `Date, Article_title, Stock_symbol, Publisher, Url` con `all_varchar=true` y `ignore_errors=true`. Las filas rechazadas se cuentan con `store_rejects=true`. Quita el sufijo ` UTC` y parsea a timestamp. Elimina duplicados exactos de `(ticker_raw, headline_hash, ts_source)`. Escribe Parquet particionado por `year`.
  - `IngestReport(dataclass)` con `rows_read`, `rows_rejected`, `rows_null_ticker`, `rows_duplicate`, `rows_written`, `by_file: dict[str, int]`.

- [ ] **Step 1:** Crea los fixtures, de unas 30 filas cada uno, imitando las cabeceras reales (el fichero nasdaq tiene una primera columna `Unnamed: 0` y un `Article` con saltos de línea y comas entre comillas). Incluye: 1 duplicado exacto, 1 fila sin ticker, 1 fila malformada y 2 titulares iguales con distinto ticker (no deben deduplicarse).
- [ ] **Step 2: Tests que fallan**: `test_normalize_title_cases`, `test_ingest_counts_match` (`rows_written == rows_read - rows_rejected - rows_null_ticker - rows_duplicate`), `test_multiline_article_does_not_break_rows`, `test_same_title_different_ticker_kept`, `test_output_validates_schema`, `test_partitioned_by_year`.
- [ ] **Step 3:** FAIL → implementa → PASS.
- [ ] **Step 4:** Ejecución real `uv run nsa data ingest-news`. Guarda el `IngestReport` en `results/ingest_news_report.json`. Si `rows_rejected / rows_read > 0.5%`, para e investiga antes de seguir.
- [ ] **Step 5:** Commit `feat: fnspid news ingestion to parquet`.

---

### Task 7: Auditoría de la zona horaria de las noticias

**Files:**
- Create: `src/nsa/data/tz_audit.py`, `tests/data/test_tz_audit.py`
- Modify: `configs/default.yaml` (`news.source_tz` con el valor decidido y un comentario con la evidencia)

**Interfaces:**
- Consumes: Parquet de la Task 6; precios de la Task 8 (para la prueba de reacción).
- Produces:
  - `hour_histogram(news: pd.DataFrame, by: str = "publisher") -> pd.DataFrame`: recuento por hora (0–23) de `ts_source`.
  - `reaction_test(news, prices, candidate_tzs: list[str], pattern: str) -> pd.DataFrame`. Para los titulares que casan con `pattern` (por defecto `r"shares are trading (higher|lower)"`), asigna sesión con cada zona candidata y mide la tasa de acierto de signo entre "higher/lower" y el retorno close-to-close de esa sesión. Devuelve una fila por zona con `n` y `hit_rate`.

- [ ] **Step 1: Tests que fallan** con datos sintéticos: noticias generadas en ET a las 10:00 y guardadas como si fueran UTC. `reaction_test` debe dar el mayor `hit_rate` a `America/New_York`. `hour_histogram` debe sumar el total de filas.
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Ejecuta sobre los datos reales con las candidatas `["UTC", "America/New_York"]` y guarda las tablas en `results/tz_audit/`. Decide `source_tz` por la zona de mayor `hit_rate`, por editor si difieren. Si difieren por editor, añade `news.source_tz_by_publisher: dict[str, str]` a `NewsCfg`, con su test.
- [ ] **Step 4:** Commit `feat: news timezone audit` incluyendo el cambio de config y la evidencia.

> Depende de la Task 8 para el `reaction_test` sobre datos reales: ejecuta el Step 3 después de la Task 8.

---

### Task 8: Precios diarios

**Files:**
- Create: `src/nsa/data/prices.py`, `tests/data/test_prices.py`, `tests/fixtures/prices_sample/`
- Modify: `src/nsa/data/schemas.py` (`PriceSchema`), `src/nsa/cli.py` (`nsa data ingest-prices`)

**Interfaces:**
- Produces:
  - `PriceSchema` con `date: datetime64[ns]`, `ticker_raw: str`, `open`, `high`, `low`, `close`, `adj_close: float > 0`, `volume: float ≥ 0`, y la pareja `(ticker_raw, date)` única.
  - `ingest_fnspid_prices(zip_path: Path, out_dir: Path) -> PriceIngestReport`.
  - `fetch_yfinance(tickers: list[str], start: date, end: date) -> pd.DataFrame`, que devuelve datos con `PriceSchema` (`auto_adjust=False`).
  - `compare_sources(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame`: por ticker, `n_overlap` días, correlación de retornos de `adj_close`, `max_abs_ret_diff` y `n_days_abs_diff_gt_1pct`.
  - `daily_returns(prices: pd.DataFrame) -> pd.DataFrame`: `ret_cc` (log de `adj_close`), `ret_oc` y `ret_co`. Los retornos nunca usan precios posteriores a la fila.

- [ ] **Step 1:** Inspecciona el ZIP real (`zipfile.ZipFile(...).namelist()[:20]` y las cabeceras de 2 CSV) y escribe en `docs/data_notes.md` la estructura encontrada. Crea los fixtures con esa misma estructura.
- [ ] **Step 2: Tests que fallan**: `test_ingest_validates_schema`, `test_duplicate_dates_rejected`, `test_returns_use_only_past_prices` (cambiar el precio en t+1 no cambia `ret_cc` en t), `test_compare_sources_detects_split_mismatch` (un split sin ajustar en una fuente produce `n_days_abs_diff_gt_1pct == 1`).
- [ ] **Step 3:** FAIL → implementa → PASS.
- [ ] **Step 4:** Ejecución real. Compara FNSPID con yfinance en 30 tickers aleatorios (semilla 2026) y guarda el resultado en `results/price_crosscheck.csv`. Regla: la fuente primaria es FNSPID si la correlación media de retornos es > 0,999; si no, yfinance, documentado en `docs/data_notes.md`.
- [ ] **Step 5:** Commit `feat: price ingestion and cross-source check`.

---

### Task 9: Constituyentes point-in-time y mapa de tickers

**Files:**
- Create: `src/nsa/data/universe.py`, `configs/ticker_map.yaml`, `tests/data/test_universe.py`, `tests/fixtures/sp500_sample.csv`

**Interfaces:**
- Produces:
  - `load_constituents(csv_path: Path) -> pd.DataFrame` en formato largo `(date, ticker_raw)`. Cada fila del CSV es un snapshot válido hasta el siguiente.
  - `members_on(constituents: pd.DataFrame, d: date) -> set[str]`: usa el último snapshot con fecha ≤ `d`.
  - `TickerMap.from_yaml(path)`, con `canonical(ticker_raw: str, on: date) -> str`. El YAML lista renombres con fechas, por ejemplo `FB → META desde 2022-06-09`. También normaliza clases: `BRK.B`/`BRK-B` → `BRK.B` y `GOOGL`/`GOOG` se tratan como tickers distintos.
  - `apply_canonical(df: pd.DataFrame, date_col: str, ticker_col: str = "ticker_raw") -> pd.DataFrame`, que añade la columna `ticker`.

- [ ] **Step 1: Tests que fallan**: `test_members_on_uses_last_snapshot_before_date`, `test_members_on_before_first_snapshot_raises`, `test_fb_and_meta_map_to_same_canonical` (ambos dan `META`, antes y después de 2022-06-09), `test_share_class_normalization`, y `test_unmapped_ticker_passthrough`.
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Rellena `ticker_map.yaml` con los renombres que se detecten al cruzar noticias, precios y constituyentes. Lista los tickers de constituyentes sin match en precios o noticias en `results/unmatched_tickers.csv` y mapea a mano los que tengan más noticias (al menos los 50 primeros).
- [ ] **Step 4:** Commit `feat: point-in-time universe and ticker map`.

---

### Task 10: Factores Fama-French y momentum

**Files:**
- Create: `src/nsa/data/factors.py`, `tests/data/test_factors.py`, `tests/fixtures/ff_daily_sample.zip`

**Interfaces:**
- Produces: `load_ff_daily(factors_zip: Path, mom_zip: Path) -> pd.DataFrame`, con índice `date` y columnas `mkt_rf, smb, hml, rf, mom` en **decimales** (el fichero viene en %). Se salta las cabeceras de texto y el bloque anual del CSV.

- [ ] **Step 1: Tests que fallan**: `test_values_in_decimals` (una fila conocida del fixture: `mkt_rf == pytest.approx(0.0123)` para un 1,23 en origen), `test_annual_block_excluded`, `test_index_is_unique_sorted`.
- [ ] **Step 2:** FAIL → implementa → PASS. Commit `feat: fama-french daily factors`.

---

### Task 11: Universo de estudio, cobertura y criterio de continuar o no

**Files:**
- Create: `src/nsa/data/coverage.py`, `tests/data/test_coverage.py`
- Modify: `src/nsa/cli.py` (`nsa data build-panel`)

**Interfaces:**
- Consumes: noticias (Task 6) con `source_tz` (Task 7), `assign_session` (Task 4), precios y `daily_returns` (Task 8), `members_on` y `apply_canonical` (Task 9), `HoldoutGuard` (Task 3).
- Produces:
  - `build_news_daily(news, sessions, settings) -> pd.DataFrame` en `data/processed/news_daily.parquet`, con `(session, ticker, n_headlines, n_unique_headlines, publishers)`. Aún sin sentimiento, que llega en el Plan 2.
  - `coverage_table(news_daily, constituents, sessions, dev_end: date) -> pd.DataFrame`. Una fila por ticker con `days_member`, `days_with_news`, `frac_days_with_news`, `first_news`, `last_news`. Se calcula **solo sobre sesiones de desarrollo**, en las que el ticker era miembro.
  - `holdout_coverage(news_daily, constituents, sessions, holdout_start) -> pd.DataFrame`, con el recuento **mensual** de titulares y de tickers con noticias. Usa solo conteos de noticias, nunca precios ni retornos (de ahí que no pase por `check` de la guardia).
  - `evaluate_gate(cov: pd.DataFrame, hold: pd.DataFrame, min_names: int = 100, min_frac: float = 0.30, min_holdout_months: int = 18) -> GateResult`.
  - `GateResult(dataclass)` con `passed: bool`, `n_eligible: int`, `holdout_months_covered: int` y `reasons: list[str]`. Un mes cuenta como cubierto si tiene al menos `min_names // 2` tickers con noticias.

- [ ] **Step 1: Tests que fallan**: `test_coverage_counts_only_member_days`, `test_coverage_excludes_holdout_sessions`, `test_gate_passes_and_fails_with_reasons` (casos con 99 y 100 nombres elegibles y 17 y 18 meses), `test_holdout_coverage_never_reads_prices` (se pasa un objeto de precios que lanza al accederse y la función no lo toca, o la firma ni lo recibe), `test_build_news_daily_respects_cutoff` (una noticia de las 15:31 ET va a la sesión siguiente).
- [ ] **Step 2:** FAIL → implementa → PASS.
- [ ] **Step 3:** Ejecución real: `uv run nsa data build-panel`. Guarda `results/coverage.parquet`, `results/holdout_coverage.csv` y `results/gate.json`.
- [ ] **Step 4:** Commit `feat: study universe, coverage and go/no-go gate`.

---

### Task 12: Informe de auditoría de datos

**Files:**
- Create: `src/nsa/reporting/__init__.py`, `src/nsa/reporting/data_audit.py`, `tests/reporting/test_data_audit.py`, `reports/data_audit.md` (generado), `reports/figures/data_audit/*.png` (generadas)
- Modify: `src/nsa/cli.py` (`nsa report data-audit`), `README.md`

**Interfaces:**
- Consumes: todos los artefactos de `results/` de las Tasks 5–11 y `config_hash`.
- Produces: `render_data_audit(results_dir: Path, out_md: Path, fig_dir: Path) -> None`. Genera un Markdown en inglés con estas secciones:
  1. Sources & versions (desde `MANIFEST.json`).
  2. News ingestion (`IngestReport`).
  3. Timezone audit (tabla `reaction_test` y la decisión tomada).
  4. Price cross-check.
  5. Ticker mapping (no casados, con su cobertura).
  6. Coverage: titulares por año y por editor (figura), distribución de `frac_days_with_news` (figura), cobertura mensual del holdout (figura).
  7. Go/no-go (`GateResult` y qué implica para el Plan 3).
  8. Known limitations (supervivencia medida como % de miembros PIT sin precios, sectores actuales, aproximaciones de tamaño).

  Pie con `config_hash`, commit de git y fecha.

- [ ] **Step 1: Test que falla**: `test_render_on_fixture_results`, que monta un `results/` sintético en `tmp_path`, ejecuta y comprueba que el Markdown contiene las 8 cabeceras de sección y que cada figura referenciada existe.
- [ ] **Step 2:** FAIL → implementa (las figuras siguen la skill `dataviz`) → PASS.
- [ ] **Step 3:** `uv run nsa report data-audit` sobre los datos reales. Lee el informe completo y comprueba que los números coinciden con los JSON y CSV de origen.
- [ ] **Step 4:** Actualiza el README con un párrafo "Data" y el enlace al informe. Escribe en `docs/learning/` tres notas breves (qué es, por qué importa, cómo se implementó aquí y una referencia): `point-in-time-universe.md`, `news-timestamp-alignment.md` y `holdout-discipline.md`.
- [ ] **Step 5:** Commit `docs: data audit report`, push y CI en verde.
- [ ] **Step 6: Parada.** Presenta a Víctor el resultado del go/no-go y las decisiones de datos (zona horaria, fuente de precios, periodo efectivo) antes de escribir el Plan 2.
