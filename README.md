<div align="center">
  <a href="https://github.com/b0rxx">
    <img src="https://github.com/b0rxx.png" alt="b0rxx" width="120" />
  </a>

  <h1>muceim-statistical-work</h1>
  <h3>Statistical Learning / Machine Learning II — TRA + LAB (MUCEIM · UPV)</h3>

  <p>
    <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11" />
    <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
    <img src="https://img.shields.io/badge/XGBoost%20%7C%20LGBM%20%7C%20CatBoost-ready-2e7d32?style=flat-square" alt="Boosting stack" />
    <img src="https://img.shields.io/badge/LaTeX-Tectonic-008080?style=flat-square&logo=latex&logoColor=white" alt="LaTeX Tectonic" />
    <img src="https://img.shields.io/badge/pytest-14%2F14_passing-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
    <img src="https://img.shields.io/badge/Ruff-0_errors-242424?style=flat-square&logo=ruff&logoColor=white" alt="Ruff" />
  </p>

  <p>
    Código SOLID, experimentos reproducibles, pipelines anti-leakage e informes científicos (formato ICSO-UPV / MDPI) para <strong>Statistical Learning / Machine Learning II</strong>.<br />
    Un único <code>.venv</code> compartido, núcleo común en <code>shared/</code> y seguimiento en vivo de las <strong>33 actividades</strong> del curso.
  </p>
</div>

---

## Índice

- [Resumen de estado](#resumen-de-estado)
- [Checklist de tareas — Compañero A (Persona 1)](#checklist-de-tareas--compañero-a-persona-1)
- [Checklist de tareas — Compañero B (Persona 2)](#checklist-de-tareas--compañero-b-persona-2)
- [Tareas comunes y entrega final](#tareas-comunes-y-entrega-final)
- [Cómo funciona la arquitectura](#cómo-funciona-la-arquitectura)
- [Estructura](#estructura)
- [Primeros pasos](#primeros-pasos)
- [Autor](#autor)

## Resumen de estado

- **Compañero A (`@b0rxx`, Persona 1)** — **18/18 actividades (`DONE`: Bloques `A1`, `A2` y `A3` 100 % completos — 61/61 pts, 10 informes PDF de 3 págs.)**.
- **Compañero B (Persona 2)** — **0/15 actividades** (`PENDING`; 64 pts — Clustering `04`–`6b` + Reducción de Dimensionalidad `07`–`07b`).
- **Auditoría Drive + OCR** — **33/33 actividades verificadas** sobre las 22 presentaciones `.pptx` (755 diapositivas, 407 enriquecidas con Apple Vision OCR).

> El desglose sub-tarea a sub-tarea de las 33 actividades vive en [`exercises.md`](exercises.md).

## Checklist de tareas — Compañero A (Persona 1)

### Bloque A1 — Ensemble Learning & Bagging (`01`, `02`, `02c`)

- [x] **`DONE` · Acts. 1–3 (`01`) — Intro to Ensemble Learning** · [`01/ensemble-intro/`](01/ensemble-intro/) · [`paper.pdf`](01/ensemble-intro/report/paper.pdf) — Descomposición Monte Carlo Bias²-Varianza ($d^*=5$, MSE `0.346`), Bagging vs. Boosting (`-9.9%` / `-19.3%` RMSE), diversidad en `make_moons`, benchmark Breast Cancer (`F1=0.989`, `AUC=0.997`) y tabla de aplicaciones empresariales + ética EU AI Act.
- [x] **`DONE` · Acts. 4–6 (`02`) — Bagging Techniques: RF & ET** · [`02/bagging-rf-et/`](02/bagging-rf-et/) · [`paper.pdf`](02/bagging-rf-et/report/paper.pdf) — CLT/Bootstrap Gamma (3/3 CIs 95 % acertados), Extra Trees `1.71x` más rápido y mejor AUC (`0.960`) que RF, Feature Selection (`+3.81 pp`), OOB Early Stop (75 árboles), RandomizedSearchCV `3.36x` más rápido que GridSearchCV + resúmenes verbatim de los 6 vídeos.
- [x] **`DONE` · Act. 7 (`02c`) — Project: Customer Classification (Paper 3 págs.)** · [`02c/customer-classification/`](02c/customer-classification/) · [`paper.pdf`](02c/customer-classification/report/paper.pdf) · [Pack presentación](presentations/customer-classification-02c/PRESENTATION_PACK.md) — 9 modelos Core vs. Soriano 2024 + **Opcional Solly 2026** + **Model Optimization Top-4** (`OOF Stacking`: `AUC=0.7332`, `€1.313.066`) + **PCA selectivo bloque `INE_*` ($\ge 80\% \Rightarrow k=5$, `83,3 %` var.)** (`XGBoost 20U+5 INE-PCs`: **€1.322.317**, `3.26x` baseline, `+€89.654` sobre Soriano 2024).

### Bloque A2 — Boosting & Proyectos Supervisados (`03`, `03c`, `03d`)

- [x] **`DONE` · Acts. 8–10 (`03`) — Boosting Methods** · [`03/boosting-methods/`](03/boosting-methods/) · [`paper.pdf`](03/boosting-methods/report/paper.pdf) — Comparativa de los 5 boosting vs. RF (`CatBoost` $R^2=0.930$, `LightGBM` AUC `0.967`, `XGBoost` `9.3x` más rápido que GBDT), optimización ES/FI/Grid/Random, `scale_pos_weight` (`+20.4 pp` recall minoritario), categóricas nativas + `.ubj` + 2 resúmenes verbatim de StatQuest.
- [x] **`DONE` · Act. 11 (`03c`) — Project: Losses Prediction** · [`03c/losses-prediction/`](03c/losses-prediction/) · [`paper.pdf`](03c/losses-prediction/report/paper.pdf) — Resúmenes Lemke (2025) & Men (2025), 143.490 huracanes (`3.48M` filas), Etapa (a) `CatBoost 3-Class` Macro-F1 `0.6889` & `Hierarchical 2-Level` `0.6753` (`0.86 s`), Etapa (b) 6 regresores 5-fold CV y reducción de **-82.5 %** en *basis risk* (`$11.61M -> $2.03M`).
- [x] **`DONE` · Act. 12 (`03d`) — Project: Dynamic Pricing** · [`03d/dynamic-pricing/`](03d/dynamic-pricing/) · [`paper.pdf`](03d/dynamic-pricing/report/paper.pdf) — Resumen Juan et al. (2025) + **Opcional PWL-MILP(XGBoost) en HiGHS**: baja el gap al oráculo no lineal de `23.47%` (QP) / `9.91%` (PSO) a **`2.19%`** en $T=24$ (`25.1 ms`) y **`1.36%`** en $T=48$ (`55.5 ms`).

### Bloque A3 — Series Temporales (`08a`, `08b`, `08c`, `08d`)

- [x] **`DONE` · Act. 13 (`08a`, Opcional) — Preprocessing TS Data with Python** · [`08a/ts-preprocessing/`](08a/ts-preprocessing/) · [`paper.pdf`](08a/ts-preprocessing/report/paper.pdf) — Alineado B-day (`2014–2016`, `782` días, `26` festivos `ffill`), base 100 (`MSFT +67.22%`, `SP500` vol. `13.19%`), upsampling interpolado vs. `ffill` (`-47.3%` MAE) + comparativa razonada de GenAI.
- [x] **`DONE` · Acts. 14–15 (`08b`, Opcionales) — TSA 101 & Exponential Smoothing** · [`08b/tsa-exp-smoothing/`](08b/tsa-exp-smoothing/) · [`paper.pdf`](08b/tsa-exp-smoothing/report/paper.pdf) — Descomposición aditiva vs. multiplicativa, `WMA(4)` (`MAPE=3.09%` en `Riverc.csv`), y progresión SES (`16.4%–24.2%`) → Holt (`18.4%`) → **Holt-Winters Multiplicativo** (`MAPE=6.39%`, `RMSE=32.49` en `AirPassengers`, $h=24\text{m}$).
- [x] **`DONE` · Acts. 16–17 (`08c`, Opcionales) — ARIMA & SARIMAX Models** · [`08c/tsa-arima-sarimax/`](08c/tsa-arima-sarimax/) · [`paper.pdf`](08c/tsa-arima-sarimax/report/paper.pdf) — Progresión ADF ($\Delta\Delta_{12}\ln y_t$, $p=0.0002$), Auto-SARIMA$(1,1,0)(0,1,1)_{12}$ (`-57.5%` RMSE vs. ARIMA), ARIMAX/SARIMAX con exógenas de clima/festivos (`MAPE=6.64%`) + resumen verbatim del vídeo `9Kc5vuC48ME`.
- [x] **`DONE` · Act. 18 (`08d`) — Project: AQUAWISE Forecasting Models** · [`08d/aquawise-forecasting/`](08d/aquawise-forecasting/) · [`paper.pdf`](08d/aquawise-forecasting/report/paper.pdf) — Arquitectura batch vs. RTI, contenedor Docker propio (`aquawise-forecast:v2`, verificado con Colima: `hw` `0.03 s`, `ensemble` `0.14 s`), auditoría de fuga *teacher-forced* y benchmark 4-fold walk-forward recursivo (`CatBoost m=365` mejor RMSE `10.89 L` / `11.73 L`, `Last-7d MAPE=6.00%`).

## Checklist de tareas — Compañero B (Persona 2)

### Bloque B1 — Clustering, K-Means & HC (`04`, `05`, `05b`, `05c`)

- [ ] **`PENDING` · Acts. 19–22 (`04`) — Intro to Clustering** · `04/clustering-intro/` — K-Means, HC/DBSCAN, GMM/EM (+ 3 vídeos) y caso práctico de negocio + presentación 5–7 min.
- [ ] **`PENDING` · Acts. 23–24 (`05`) — K-means & Hierarchical Clustering** · `05/kmeans-hc/` — Codo/silueta/gap, segmentación, compresión de color + paper 3 págs. Biased-Randomized Ward (+ 2 vídeos).
- [ ] **`PENDING` · Act. 25 (`05b`) — Project: Clustering by Sales Over Time** · `05b/sales-clustering/` — Análisis K-Means + silhouette + PCA sobre `store_sales_over_time.csv`, mejora de $k$ y comparativa con HC.
- [ ] **`PENDING` · Act. 26 (`05c`) — Project: Call for AI Projects** · `05c/ai-call-proposal/` — Propuesta detallada para convocatoria IA 2025 alineada con consorcio UPV/i2Cat/UPC/UOC.

### Bloque B2 — Density-Based Clustering (`06`, `6b`)

- [ ] **`PENDING` · Acts. 27–28 (`06`) — Density-Based Clustering** · `06/density-clustering/` — DBSCAN (`eps`, `MinPts`), absentismo con t-SNE + vídeo + caso práctico de negocio.
- [ ] **`PENDING` · Act. 29 (`6b`) — Project: DBSCAN for the VRP** · `06b/dbscan-vrp/` — Estrategia *cluster-first / route-second* en instancias Kelly + opcional comparativa y gap vs. BKS.

### Bloque B3 — Reducción de Dimensionalidad (`07`, `07b`)

- [ ] **`PENDING` · Acts. 30–32 (`07`) — Dimensionality Reduction Techniques** · `07/dim-reduction/` — PCA/FA + otros métodos + vídeo, K-Means + PCA, t-SNE y SVD.
- [ ] **`PENDING` · Act. 33 (`07b`) — Project: Dimensionality Reduction Applications** · `07b/dim-reduction-apps/` — PCA rostros, NMF `20newsgroups`, SVD MovieLens + extensión y mejora de un caso base.

## Tareas comunes y entrega final

- [x] **`DONE`** — Estructura SOLID, plantilla LaTeX MDPI ([`shared/paper/icso_paper.sty`](shared/paper/icso_paper.sty)), fetchers de datasets ([`shared/data/`](shared/data/)) y guía [`AGENTS.md`](AGENTS.md).
- [x] **`DONE` (Compañero A) · `PENDING` (Compañero B)** — Contribución individual y feedback personal del curso (obligatorio en Act. 33 / `07b`) · [`common/contribution-and-feedback/`](common/contribution-and-feedback/) · [`paper.pdf`](common/contribution-and-feedback/report/paper.pdf).
- [ ] **`PENDING`** — Revisión cruzada A ↔ B e integración final del informe PDF para entrega.

## Cómo funciona la arquitectura

```mermaid
flowchart LR
  Data["shared/data/<br/>fetchers CLI -> data/ (git-ignored)"] -.-> Core
  Core["shared/core + paper/<br/>SOLID · metrics · plotting · icso_paper"] --> Alg["shared/algorithms/<br/>ensembles/ · timeseries/ · clustering/ · dimred/"]
  Alg --> A["Compañero A (Persona 1)<br/>01 · 02 · 02c · 03 · 03c · 03d · 08a–08d"]
  Alg --> B["Compañero B (Persona 2)<br/>04 · 05 · 05b · 05c · 06 · 06b · 07 · 07b"]
  Alg -.-> Tests["tests/ (pytest offline + ruff)"]
```

- **Sin duplicación**: contratos SOLID, evaluación (`shared/core/evaluation.py`), estilo 300 DPI (`shared/core/plotting.py`) y `icso_paper.sty` viven en `shared/`; **cada dominio agrupa sus módulos reutilizables en su propia carpeta** dentro de `shared/algorithms/`.
- **Datasets pesados fuera de Git**: `data/` y `slides/` están en `.gitignore` y se poblan bajo demanda con `.venv/bin/python -m shared.data.fetch --all`.
- **Guía para colaboradores y agentes**: leer [`AGENTS.md`](AGENTS.md) antes de añadir actividades.

## Estructura

```text
statistical-work/
├── AGENTS.md                     # Guía de arquitectura, convenciones SOLID y reglas para A / B y agentes IA
├── exercises.md                  # Checklist detallado de las 33 actividades (reparto A / B)
├── requirements.txt              # Dependencias únicas del .venv compartido
├── pyproject.toml                # Configuración de pytest y ruff
├── shared/
│   ├── core/                     # Protocolos SOLID, evaluación, resultados, IO/CSV y plotting 300 DPI
│   ├── data/                     # Fetchers SOLID (insurance, hurricanes, timeseries, clustering, dimred)
│   ├── algorithms/               # Módulos reutilizables por dominio (ensembles/, timeseries/, clustering/, dimred/)
│   └── paper/icso_paper.sty      # Plantilla LaTeX compartida estilo MDPI Algorithms
├── data/                         # [git-ignored] Datasets descargados vía: python -m shared.data.fetch --all
├── presentations/                # Presentaciones de clase
└── tests/                        # Tests unitarios offline (pytest)
```

## Primeros pasos

```bash
# 1. Crear el entorno virtual compartido e instalar dependencias
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Poblar datasets (desde slides/Data Files o Google Drive)
.venv/bin/python -m shared.data.fetch --all

# 3. Verificar tests offline y linter
MPLCONFIGDIR=/tmp/mpl .venv/bin/pytest -v
.venv/bin/ruff check shared tests
```

## Autor

Hecho por [@b0rxx](https://github.com/b0rxx) (Compañero A · Persona 1) para *Statistical Learning / Machine Learning II* (MUCEIM · UPV).
