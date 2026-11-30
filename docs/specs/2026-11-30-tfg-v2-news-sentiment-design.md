# Diseño — TFG v2: ¿Contiene el sentimiento de noticias información sobre retornos futuros?

- **Fecha:** 2026-11-30
- **Autor:** Víctor Olivera Begué (con Claude)
- **Estado:** borrador para aprobación (incluye las respuestas de Víctor: solo datos públicos, sin GPU, sin fecha límite)
- **Repo original:** <https://github.com/OliveraBegue/Sentiment-Analysis-Using-LSTM-GRU> (se conserva)
- **Repo nuevo (propuesto):** `OliveraBegue/news-sentiment-alpha`

---

## 1. Intención y por qué

Víctor quiere que su GitHub demuestre que puede trabajar como *quant / alpha researcher*. El valor no está en un backtest bonito sino en un **proceso de investigación riguroso**: hipótesis clara, datos limpios, ausencia de fuga de información, validación fuera de muestra, costes realistas y conclusiones honestas.

El TFG original (LSTM/GRU + sentimiento sobre FAANG, 2019–2023) concluye que el sentimiento "mejora significativamente" la predicción. Una revisión del código muestra que esa conclusión no se sostiene:

| # | Problema en el TFG | Dónde |
|---|---|---|
| 1 | **Look-ahead**: se predice `Close_t` usando `Open_t, High_t, Low_t, Volume_t` del mismo día | `Code/*.ipynb`, celda de split (`X = df.drop(columns=['Close'])`) |
| 2 | Se predice el **nivel** de precio; R²≈0,98 es trivial. No hay benchmark ingenuo (random walk) | celdas de métricas |
| 3 | `Sentiment.interpolate()` rellena huecos con el valor **futuro** | `Interpolacion()` |
| 4 | Comparación de modelos con Kruskal-Wallis / Mann-Whitney sobre residuos (no mide cuál predice mejor); sin corrección por comparaciones múltiples | sección de tests |
| 5 | VAR / Granger sobre precios no estacionarios | `var_model_selection()` |
| 6 | Un único split 60/20/20 (~1.100 días, 5 acciones); Hyperband con val = selección | celdas de tuning |
| 7 | No reproducible: datos de sentimiento privados del tutor, rutas de Colab/Drive, sin versiones fijadas | todo |

La v2 convierte esto en una fortaleza: **"esto afirmaba mi TFG; esto es lo que de verdad se sostiene; y así se investiga correctamente la pregunta"**. Además sirve a Víctor para aprender cada técnica a fondo, así que el diseño prioriza claridad y profundidad sobre atajos.

## 2. Objetivos, no-objetivos y anti-objetivos

**Objetivos**
1. **Fase 1 — Auditoría:** replicar el TFG, aplicar las correcciones una a una y medir el efecto de cada una (escalera de correcciones).
2. **Fase 2 — Estudio de alfa:** responder con datos públicos y método correcto si el sentimiento de noticias predice retornos futuros en sección cruzada, y si la señal sobrevive a costes.
3. Repo reproducible de extremo a extremo con un solo comando (con datos públicos), con tests, CI y documentación.
4. Un informe y una *tearsheet* breves que un revisor pueda leer en 5–10 minutos.
5. Que el código base (datos, validación, métricas, backtest) sea reutilizable para los siguientes proyectos del portafolio (TFM v2, etc.).

**No-objetivos**
- Construir un sistema de trading en producción o ejecución real.
- Entrenar un modelo de lenguaje propio; se usan modelos preentrenados (FinBERT) y un léxico financiero.
- Datos intradía de alta frecuencia.

**Anti-objetivos** (fracaso aunque "funcione")
- Cualquier resultado que dependa de información no disponible en el momento de decidir.
- Presentar un Sharpe sin contar cuántas configuraciones se probaron.
- Tocar el periodo *holdout* final antes de congelar la especificación.
- Notebooks como fuente de verdad, o resultados que no se regeneran desde scripts.
- Un README que exagere: si la señal no existe tras costes, el informe lo dice como conclusión principal.

## 3. Restricciones

- **Solo datos públicos.** Los datos de sentimiento del tutor **no se usan** en ninguna fase (decisión de Víctor, 2026-11-30). Todo el proyecto es reproducible por cualquiera.
- **Licencia FNSPID:** CC BY-NC 4.0 → uso no comercial permitido, citar el paper. Nunca se suben los datos al repo; se descargan con un script.
- **Tamaño de datos:** `All_external.csv` ≈ 5,7 GB; `nasdaq_exteral_data.csv` ≈ 23 GB (incluye texto completo). Hay que procesarlos en streaming / por bloques y quedarse solo con columnas y tickers necesarios.
- **Cómputo:** el ordenador de Víctor no tiene GPU NVIDIA, pero puede quedarse calculando un día entero. Plan de cómputo en §9.6.
- **Sin fecha límite.** Se prioriza la calidad del resultado final sobre la rapidez.
- **Plataforma:** Windows 11, Python. Todo debe correr fuera de Colab.

## 4. Enfoques considerados

| Enfoque | Qué es | A favor | En contra |
|---|---|---|---|
| A. Solo auditoría | Replicar el TFG y corregirlo paso a paso | Acotado; historia de autocrítica muy clara | Solo reproducible con datos privados; 5 acciones, 4 años: poca potencia estadística |
| B. Solo estudio de alfa | Rehacer desde cero con noticias públicas y universo amplio | Lo más "quant"; reproducible | Se pierde el hilo con el TFG; mucho más trabajo antes de tener algo publicable |
| **C. A + B por fases (elegido)** | Fase 1 auditoría, Fase 2 estudio de alfa, mismo repo y mismo código base | Historia más fuerte; Fase 1 ya es un entregable; máximo aprendizaje | El más largo |

**Elegido: C**, por decisión de Víctor (2026-11-30).

## 5. Pregunta de investigación e hipótesis

**Pregunta:** ¿El sentimiento diario de noticias de una empresa contiene información sobre sus **retornos futuros** que no esté ya contenida en los precios, una vez eliminada toda fuga de información, y sobrevive como señal operable después de costes?

Hipótesis (se fijan **antes** de mirar resultados y se registran en `docs/preregistration.md`):

- **H1 (predictiva):** el sentimiento anómalo publicado antes del cierre de *t* tiene correlación de rango positiva (Rank IC) con el retorno de *t+1*, significativamente distinta de 0.
- **H2 (incremental):** H1 se mantiene controlando por reversión a 1 y 5 días, momentum 12-1, tamaño, volatilidad y beta (Fama-MacBeth).
- **H3 (decaimiento):** el poder predictivo se concentra en horizontes cortos (1–5 días) y decae; si persiste a 20+ días, sospechar de un error.
- **H4 (económica):** una cartera long-short neutral en dólares y beta basada en la señal tiene Sharpe neto de costes > 0 en el *holdout*, y Deflated Sharpe Ratio significativo dado el número de pruebas.
- **H5 (modelos):** un modelo secuencial (GRU/LSTM) no supera de forma significativa (Diebold-Mariano) a un modelo lineal regularizado con las mismas variables. (Hipótesis "aburrida" a propósito: si se rechaza, es un resultado interesante.)

## 6. Datos

### 6.1 Fuentes

| Dato | Fuente | Notas |
|---|---|---|
| Noticias (titulares + timestamp + ticker) | **FNSPID** (Dong, Fan, Peng 2024, arXiv:2402.06698), Hugging Face `Zihan1004/FNSPID` | Columnas: `Date` (marcado "UTC"), `Article_title`, `Stock_symbol`, `Publisher`… Cobertura variable por año/editor: hay que medirla |
| Precios diarios | FNSPID `Stock_price/full_history.zip` y/o `yfinance` | Validar ajustes por splits/dividendos cruzando ambas fuentes en una muestra |
| Constituyentes históricos del S&P 500 | Fuente pública de constituyentes históricos (a elegir y documentar) | Para evitar sesgo de supervivencia |
| Factores de control | Kenneth French Data Library (Mkt-RF, SMB, HML, MOM, RF) | Para regresiones y beta |

### 6.2 Universo y periodo

- **Universo:** acciones que eran miembros del S&P 500 en cada fecha (*point-in-time*), filtradas a las que tienen cobertura de noticias mínima. El tamaño final (≈100–500) se decide tras el análisis de cobertura.
- **Periodo:** el que permita la cobertura de FNSPID (previsiblemente ~2010–2023), dividido en:
  - **Desarrollo:** desde el inicio hasta 2021-12-31 (walk-forward dentro de él).
  - **Holdout final:** 2022-01-01 → fin de datos. **Bloqueado** por código (ver §9.4) hasta congelar la especificación.

### 6.3 Alineación temporal (la parte crítica)

- Verificar empíricamente la zona horaria real de `Date` en FNSPID (p. ej., comparando con horas conocidas de publicación de resultados). **No asumir que "UTC" es correcto.**
- Regla de corte: una noticia cuenta para la señal del día *t* solo si se publicó **antes de las 15:30 ET** de *t* (30 min antes del cierre); si no, pasa a *t+1*. Fines de semana y festivos → siguiente sesión.
- La señal de *t* se opera al **cierre de *t*** (variante principal) y, como robustez, a la **apertura de *t+1*** con retorno open-to-close/close-to-close correspondiente.
- Sin interpolación. Días sin noticias → señal ausente (o 0 con indicador explícito), nunca rellenada hacia atrás.

## 7. Fase 1 — Auditoría del TFG

### 7.0 Datos y ventana de la Fase 1

- **Sentimiento:** FinBERT sobre titulares de FNSPID para AAPL, AMZN, META (ticker `FB` antes de jun-2022), NFLX y GOOGL, agregado con la **misma fórmula** del TFG: (pos − neg)/(pos + neg).
- **Ventana:** misma duración que el TFG (~4,4 años de sesiones), pero desplazada para terminar el **2021-12-31** (≈ 2017-08 → 2021-12). Así la Fase 1 no toca nunca el holdout de la Fase 2 y no necesita exención.
- El paso 0 replica el **método** del TFG, no sus números exactos (otros datos de sentimiento y otra ventana). El informe compara cualitativamente con las cifras de la memoria.

### 7.1 Escalera de correcciones

Cada escalón cambia **una sola cosa** respecto al anterior y se evalúa en las 5 acciones del TFG. El resultado es una tabla y un gráfico "cómo cambia la conclusión en cada paso".

| Paso | Cambio | Qué se espera ver |
|---|---|---|
| 0 | Replicación fiel del **método** del TFG (mismo split 60/20/20, mismas variables, mismo tuning Hyperband) | Métricas del mismo orden que la memoria (R²≈0,93–0,98) |
| 1 | Añadir benchmark **random walk** (`Ĉ_t = C_{t-1}`) | El RW iguala o supera a LSTM/GRU |
| 2 | Eliminar `Open/High/Low/Volume` del mismo día (solo info hasta *t-1*) | Caída fuerte del rendimiento |
| 3 | Objetivo = **retorno logarítmico** de *t+1*; métricas: MSE vs. media cero, R² fuera de muestra (Campbell-Thompson), acierto direccional | R²_OOS ≈ 0 |
| 4 | Imputación sin futuro (forward-fill limitado + indicador) en lugar de `interpolate()` | Desaparece parte de la "mejora" por sentimiento |
| 5 | **Walk-forward** con ventana expandible y tuning anidado (solo con datos pasados) | Varianza realista entre folds |
| 6 | Comparación con **Diebold-Mariano** (errores HAC) + corrección de Holm | Diferencias no significativas, previsiblemente |
| 7 | Sustituir la fórmula de polaridad del TFG por **sentimiento anómalo** (z-score sobre la propia historia) y añadir el léxico Loughran-McDonald como comparación | Puente hacia la señal de la Fase 2 |

### 7.2 Entregable de Fase 1

- `reports/phase1_audit.md` (+ HTML/PDF): tabla "afirmación del TFG → resultado corregido", gráfico de la escalera, y una sección "lecciones" (qué error, por qué ocurre, cómo se detecta, cómo se previene).
- Tests que fallarían si se reintrodujera cada error (ver §9.3).
- README del repo original actualizado: aviso honesto + enlace a la v2.

## 8. Fase 2 — Estudio de alfa

### 8.1 Construcción de la señal

1. **Puntuación de titulares** con dos métodos, para tener una referencia barata:
   - **Léxico Loughran-McDonald** (positivo − negativo)/(total), determinista y rápido.
   - **FinBERT** (`ProsusAI/finbert`): `p(pos) − p(neg)` por titular. Modelo y versión fijados.
2. **Limpieza:** deduplicación de titulares casi idénticos, filtrado de titulares genéricos multi-ticker ("71 Biggest Movers…", "Stocks That Hit 52-Week Highs") — con una regla documentada y medida, no a ojo.
3. **Agregación diaria por ticker** (con la regla de corte de §6.3): media, suma, nº de noticias.
4. **Sentimiento anómalo:** z-score respecto a la propia historia del ticker (ventana móvil solo pasada), para separar "noticia sorprendente" de "empresa que siempre sale positiva".
5. Variantes con decaimiento exponencial (vida media 1, 3, 5 días). **Todas** las variantes cuentan como pruebas en el registro (§8.5).

### 8.2 Evaluación estadística

- **IC y Rank IC diarios** por horizonte (1, 2, 5, 10, 20 días); media, t-stat con Newey-West, IC por año.
- **Regresiones Fama-MacBeth** del retorno *t+h* sobre la señal + controles (reversión 1d/5d, momentum 12-1, log tamaño, volatilidad 20d, beta), errores Newey-West.
- **Event study:** retornos anormales acumulados (CAR) alrededor de días con sentimiento extremo, separando días de resultados (earnings) del resto.
- **Análisis de cobertura:** ¿el efecto depende de nº de noticias, sector, tamaño, año?

### 8.3 Modelos

Mismas variables y mismo walk-forward para todos:

1. Señal cruda (sin modelo) — referencia principal.
2. Ridge / regresión lineal regularizada.
3. LightGBM.
4. GRU y LSTM sobre secuencias de (retornos, sentimiento, volumen de noticias) — el hilo con el TFG.

Comparación por pares con Diebold-Mariano y por **IC fuera de muestra**; el criterio de selección se fija antes de ver el holdout.

### 8.4 Cartera y backtest

- Cartera diaria **long-short por deciles** (o ponderada por rango), neutral en dólares y en beta; variante solo-largo vs. índice para comparar.
- **Costes:** escenario base 10 pb por lado + sensibilidad 0/5/10/20/30 pb; gráfico de "Sharpe neto vs. coste" y **coste de equilibrio** (*breakeven*).
- **Turnover** y efecto de suavizar la señal (reducir rotación).
- **Capacidad** aproximada: participación sobre volumen medio diario.
- Métricas: Sharpe, Sortino, max drawdown, Calmar, hit rate, skew/kurtosis, exposición a factores (regresión sobre Fama-French + momentum), alfa y su t-stat.

### 8.5 Control del *data snooping*

- **Registro de pruebas** (`results/trials.parquet`): cada configuración evaluada (método de puntuación, agregación, vida media, horizonte, modelo, hiperparámetros) se apunta automáticamente con su resultado. No se puede borrar.
- **Deflated Sharpe Ratio** (Bailey & López de Prado 2014) con el nº real de pruebas y su varianza.
- **Probability of Backtest Overfitting** mediante CSCV (Bailey et al. 2017).
- Corrección de Holm / Benjamini-Hochberg sobre los t-stats de IC por horizonte.
- **Holdout**: se ejecuta **una vez**, con la especificación congelada (hash del config guardado en el informe).

### 8.6 Robustez

Subperiodos (pre-2020 / COVID / 2021), sectores, excluir días de resultados, solo FinBERT vs. solo léxico, distintos cortes horarios, señal ejecutada en la apertura de *t+1*, universo solo large-caps.

## 9. Ingeniería

### 9.1 Estructura del repo

```
news-sentiment-alpha/
├── README.md                  # resumen ejecutivo + resultados clave + cómo reproducir
├── pyproject.toml             # dependencias; lockfile con uv
├── uv.lock
├── Makefile / tasks           # make data | features | phase1 | phase2 | report | test
├── configs/                   # YAML: universo, fechas, costes, horizontes, modelos
├── src/nsa/
│   ├── data/                  # descarga, lectura por bloques, limpieza, universo point-in-time
│   ├── text/                  # léxico LM, FinBERT, caché de puntuaciones
│   ├── features/              # agregación diaria, z-scores, controles
│   ├── validation/            # walk-forward, purging/embargo, holdout guard
│   ├── models/                # ridge, lightgbm, gru/lstm
│   ├── stats/                 # IC, Newey-West, Fama-MacBeth, DM, DSR, PBO, Holm
│   ├── backtest/              # carteras, costes, turnover, métricas
│   ├── audit/                 # escalera de correcciones de la Fase 1
│   └── reporting/             # figuras, tablas, tearsheet
├── scripts/                   # puntos de entrada CLI (finos, llaman a src/)
├── tests/                     # pytest
├── notebooks/                 # solo exploración; nunca fuente de resultados
├── data/                      # fuera de git: raw/, interim/, processed/
├── results/                   # generados por scripts (tablas, trials, figuras)
├── reports/                   # informe Fase 1, informe Fase 2, tearsheet
└── docs/                      # preregistro, decisiones, glosario, notas de aprendizaje
```

### 9.2 Dependencias y reproducibilidad

- Python 3.12, entorno con **uv** y `uv.lock` comprometido.
- Semillas fijas; FinBERT con versión de modelo fijada (revisión del hub).
- Formato intermedio: **Parquet** particionado (por año/ticker) para trabajar con los 5–23 GB sin cargarlos en memoria.
- Cada artefacto de `results/` lleva metadatos: commit, hash del config, fecha.
- Un comando reproduce todo con datos públicos (`make all`).

### 9.3 Tests

- **Unitarios** de cada métrica y test estadístico contra valores conocidos (p. ej., DSR del paper, Newey-West contra `statsmodels`).
- **Tests anti-look-ahead** (los más importantes): propiedades del tipo "perturbar datos posteriores a *t* no cambia ninguna feature ni señal en *t*" (con `hypothesis`); la regla de corte horario; que el `holdout guard` lanza error si se accede antes de tiempo.
- **Tests de regresión de la Fase 1:** cada escalón tiene un test que reproduce el error original en datos sintéticos y verifica que la versión corregida no lo tiene.
- **Contratos de datos** (esquemas con `pandera`): tipos, rangos, unicidad (ticker, fecha), sin fechas futuras.
- **CI en GitHub Actions:** `ruff` (lint+formato), tests sobre un dataset sintético pequeño incluido en `tests/fixtures/`.

### 9.4 Guardia del holdout

El cargador de datos rechaza fechas ≥ inicio del holdout salvo que se ejecute con un flag explícito (`--unlock-holdout`) que además registra la ejecución en `results/holdout_log.json`. El informe final muestra cuántas veces se abrió (objetivo: 1).

### 9.6 Plan de cómputo (sin GPU)

**Principio:** el paso caro (FinBERT) es un script independiente, reanudable y portátil. Produce un Parquet con el esquema `(headline_hash, p_pos, p_neg, p_neu, model_revision)` y puede ejecutarse en local o en la nube con el mismo código.

**Optimización en CPU (camino por defecto):**
1. Se puntúan solo **titulares**, no artículos. Son cortos (~15–25 tokens), así que se usa `max_length=64` y relleno dinámico por lote, ordenando los titulares por longitud.
2. **Deduplicación** por hash del texto normalizado antes de puntuar. Muchos titulares se repiten entre tickers y editores.
3. Filtrado previo al universo y periodo de estudio.
4. FinBERT exportado a **ONNX Runtime** con **cuantización dinámica int8**. Un test de paridad comprueba que la diferencia en `p_pos − p_neg` frente al modelo original es < 0,02 en una muestra de 5.000 titulares, y que la correlación es > 0,99.
5. Procesado por bloques con **checkpoint**: si se interrumpe, continúa donde lo dejó.
6. **Benchmark al inicio de M3:** se mide el rendimiento con 10.000 titulares y se estima el tiempo total antes de lanzar nada largo. Si sale por debajo de unas ~10 h, se hace en local (una noche o un día). Si sale por encima, se usa la nube.

**Nube (si el benchmark lo pide):** **Kaggle Notebooks**, con GPU gratuita (unas 30 h/semana) y datasets persistentes. Los titulares deduplicados se suben como dataset de Kaggle, se ejecuta el mismo script con `--device cuda` y se descarga el Parquet. Google Colab gratuito queda como alternativa. No se usa ningún servicio de pago sin preguntar antes.

**Resto del cómputo:** Ridge, LightGBM y backtests son baratos en CPU. GRU y LSTM se implementan en **PyTorch** (CPU), con redes pequeñas, secuencias cortas y entrenamiento por fold. Si el walk-forward anidado completo resulta demasiado lento, se reduce la búsqueda de hiperparámetros (Optuna con presupuesto fijo, registrado en el registro de pruebas), no la validación.

**FinBERT y léxico:** el léxico Loughran-McDonald se calcula en segundos y siempre está disponible como alternativa barata y como control de robustez.

### 9.5 Idioma

Código, README e informes en **inglés** (audiencia internacional de recruiting); un resumen en español en el README. *(Decisión de Claude — Víctor puede cambiarla.)*

## 10. Entregables

1. Repo `news-sentiment-alpha` público con CI en verde.
2. README con: pregunta, respuesta en 3 líneas, figura principal, tabla de resultados netos de costes, limitaciones, cómo reproducir.
3. `reports/phase1_audit` — auditoría del TFG.
4. `reports/phase2_study` — informe del estudio (≈10–15 páginas).
5. `reports/tearsheet` — 1 página: equity curve, drawdown, Sharpe bruto/neto, DSR, turnover, exposición a factores, coste de equilibrio.
6. `docs/learning/` — notas breves de cada técnica (qué es, por qué, cómo se implementó, referencia), pensadas para que Víctor estudie y pueda explicarlas en una entrevista.
7. README del repo original actualizado con enlace a la v2.

## 11. Hitos

| Hito | Contenido | Entregable visible |
|---|---|---|
| M0 | Esqueleto del repo, entorno, CI, datos sintéticos, guardia del holdout | CI en verde |
| M1 | Ingesta FNSPID + precios + universo PIT; informe de cobertura y verificación de zona horaria | `reports/data_audit` |
| M2 | Fase 1 completa (escalera 0–7) | `reports/phase1_audit` + README original actualizado |
| M3 | Puntuación de titulares (léxico + FinBERT con caché) y señal diaria | features en Parquet + tests anti-look-ahead |
| M4 | Evaluación estadística (IC, Fama-MacBeth, event study) | sección de resultados en desarrollo |
| M5 | Modelos + backtest con costes + registro de pruebas, DSR, PBO | tearsheet de desarrollo |
| M6 | Congelar especificación → holdout una vez → informe final | `reports/phase2_study` + tearsheet final |

## 12. Lo que queda a criterio del builder

- Elección concreta de la fuente de constituyentes históricos del S&P 500 (documentarla).
- Regla exacta de filtrado de titulares genéricos (debe ser explícita y medida).
- Detalles de arquitectura GRU/LSTM e hiperparámetros dentro del walk-forward anidado.
- Herramienta de informe (Quarto o Markdown + figuras generadas), siempre generado por script.
- Umbral de cobertura mínima de noticias para entrar en el universo (fijarlo antes de mirar retornos).

## 12b. Decisiones tomadas tras la revisión del builder (propuestas de Claude, revisables)

1. **Fase 1 y el holdout.** Al no usar los datos del tutor, la Fase 1 se hace con datos públicos en una ventana que termina el 2021-12-31 (§7.0), así que **no toca el holdout** y no necesita exención. Como precaución adicional, los resultados del holdout de la Fase 2 se publican **con y sin** las 5 acciones FAANG.
2. **Datos gratuitos con aproximaciones.** No hace falta que todos los datos sean point-in-time exactos. Se aceptan aproximaciones documentadas:
   - **tamaño:** volumen en dólares medio de 60 días en lugar de capitalización;
   - **sectores:** clasificación actual (sesgo reconocido);
   - **fechas de resultados:** se infieren de titulares de FNSPID ("reports Q… results") y de saltos de volumen; si no son fiables, el análisis se marca como exploratorio.

   El sesgo de supervivencia que quede (acciones deslistadas sin precio) se **mide** con el porcentaje del universo point-in-time sin datos y se declara como limitación.
3. **Corte del holdout y criterio de continuar o no.** La fecha del holdout puede moverse en M1 **solo con criterios de cobertura de noticias**, nunca mirando retornos. Las dos condiciones de M1 son:
   - **universo:** al menos 100 nombres con 1 noticia o más en al menos el 30 % de los días del periodo de desarrollo;
   - **holdout:** al menos 18 meses.

   Si M1 no cumple esto, la Fase 2 pasa a un diseño de **series temporales por acción** (señal frente a retorno de la propia acción, combinada en un panel), sin la cartera por deciles, y se documenta.
4. **Puntuaciones FinBERT en caché.** Se publican como *release asset* (Parquet) con atribución a FNSPID y la misma licencia CC BY-NC. `make all` las descarga por defecto; `make score` las recalcula desde cero.
5. **Firma del preregistro y de la especificación congelada.** Víctor firma ambos. El plan incluye una **parada explícita** antes de M6: Claude prepara la especificación final y la variante principal, y Víctor la aprueba antes de ejecutar el holdout.

## 13. Referencias clave

- Dong, Fan, Peng (2024). *FNSPID: A Comprehensive Financial News Dataset in Time Series.* arXiv:2402.06698.
- Tetlock (2007). *Giving Content to Investor Sentiment.* Journal of Finance.
- Loughran & McDonald (2011). *When Is a Liability Not a Liability?* Journal of Finance.
- Araci (2019). *FinBERT.* arXiv:1908.10063.
- Bailey & López de Prado (2014). *The Deflated Sharpe Ratio.*
- Bailey, Borwein, López de Prado, Zhu (2017). *The Probability of Backtest Overfitting.*
- Diebold & Mariano (1995). *Comparing Predictive Accuracy.*
- Campbell & Thompson (2008). *Predicting Excess Stock Returns Out of Sample.*
- Fama & MacBeth (1973). *Risk, Return, and Equilibrium.*
- Harvey, Liu, Zhu (2016). *…and the Cross-Section of Expected Returns.*
