# AGENTS.md — Guía de Arquitectura y Convenciones del Repositorio

Este archivo define las reglas obligatorias de organización, Clean Code / SOLID, entorno, testing, informes/papers y flujo Git para cualquier persona o agente de IA que trabaje en este repositorio (**Compañero A** y **Compañero B**, asignatura *Statistical Learning / Machine Learning II — MUCEIM · UPV*, Prof. Dr. Angel A. Juan).

> **Antes de tocar código**, lee [`exercises.md`](exercises.md) para ver el reparto exacto de las actividades y comprobar qué tareas están `DONE` y cuáles `PENDING`.

---

## 1. Reparto de propiedad (evitar colisiones)

- **Compañero A (`@b0rxx`, Persona 1) — Aprendizaje Supervisado (Ensembles) + Series Temporales (18 actividades, 61 pts):**
  - **Bloque `A1` — Ensemble Learning & Bagging (`01`, `02`, `02c`):**
    - `01/ensemble-intro/` (Págs. 13, 28, 44: Bias-Variance, Bagging/Boosting/Diversity, Voting/Stacking + Aplicaciones de negocio y ética)
    - `02/bagging-rf-et/` (Págs. 15, 23, 38: Bootstrap/CLT, RF & ET, Optimización RF/ET + 6 resúmenes de vídeos)
    - `02c/customer-classification/` (Pág. 16: Proyecto Soriano et al. 2024 + opcional Solly et al. 2026 — paper 3 páginas)
  - **Bloque `A2` — Boosting & Proyectos Supervisados (`03`, `03c`, `03d`):**
    - `03/boosting-methods/` (Págs. 25, 38, 52: AdaBoost/GB/XGB/LGBM/CatBoost, Optimización, Desbalanceo/CV/Categóricas + 2 resúmenes de vídeos)
    - `03c/losses-prediction/` (Pág. 3: Proyecto huracanes Kingston Hotel — 2 resúmenes de artículos + clasificación 3 clases + regresión pérdida parcial)
    - `03d/dynamic-pricing/` (Pág. 6: Resumen Juan et al. 2025 + opcional linealización ML no lineal)
  - **Bloque `A3` — Series Temporales (`08a`, `08b`, `08c`, `08d`):**
    - `08a/ts-preprocessing/` (Pág. 16, opcional: Preprocesado temporal con pandas + comparativa herramientas GenAI)
    - `08b/tsa-exp-smoothing/` (Págs. 23, 42, opcionales: Descomposición/MA/Métricas + Suavizado exponencial/Holt-Winters)
    - `08c/tsa-arima-sarimax/` (Págs. 37, 51, opcionales: ACF/PACF/Box-Jenkins/auto_arima + ARIMA/SARIMA/SARIMAX + vídeo)
    - `08d/aquawise-forecasting/` (Pág. 31: Resumen AQUAWISE + contenedor Docker + mejora de modelos base)
  - **Regla:** no modificar ni romper los ejercicios del Compañero A ni sus contratos existentes en `shared/`.
- **Compañero B (Persona 2) — Aprendizaje No Supervisado (Clustering) + Reducción de Dimensionalidad (15 actividades, 64 pts):**
  - **Bloque `B1` — Clustering Fundamentos, K-Means & HC (`04`, `05`, `05b`, `05c`):**
    - `04/clustering-intro/` (Págs. 16, 26, 38, 54)
    - `05/kmeans-hc/` (Págs. 47, 78 — incluye paper 3 págs. Biased-Randomized Ward)
    - `05b/sales-clustering/` (Pág. 4)
    - `05c/ai-call-proposal/` (Pág. 7)
  - **Bloque `B2` — Density-Based Clustering (`06`, `06b`):**
    - `06/density-clustering/` (Págs. 17, 33)
    - `06b/dbscan-vrp/` (Pág. 21)
  - **Bloque `B3` — Reducción de Dimensionalidad (`07`, `07b`):**
    - `07/dim-reduction/` (Págs. 45, 73, 87)
    - `07b/dim-reduction-apps/` (Pág. 3 — incluye parte común obligatoria: contribución de cada miembro + feedback individual)

---

## 2. Dónde debe ir cada archivo (estructura obligatoria)

```text
statistical-work/
├── AGENTS.md                     # Esta guía (leer siempre al iniciar sesión)
├── README.md                     # Portada + checklist visual DONE / PENDING
├── exercises.md                  # Checklist detallado sub-tarea a sub-tarea (33 actividades)
├── requirements.txt              # Dependencias ÚNICAS del .venv raíz
├── pyproject.toml                # Configuración de pytest y ruff
├── shared/
│   ├── core/                     # Contratos SOLID, métricas (evaluation.py), resultados, IO/CSV, plotting 300 DPI
│   ├── data/                     # Fetchers SOLID (insurance, hurricanes, timeseries, clustering, dimred) + CLI fetch.py
│   ├── algorithms/               # Una carpeta por dominio/técnica (modelos, preprocesado, plotting y algoritmos juntos)
│   │   ├── ensembles/            #   Bias-variance, bagging, voting/stacking, boosting wrappers reutilizables
│   │   ├── timeseries/           #   Preprocesado temporal, suavizado exponencial, ARIMA/SARIMAX, forecasting
│   │   ├── clustering/           #   [Compañero B] K-Means, Ward/BR-Ward, DBSCAN, GMM helpers
│   │   └── dimred/               #   [Compañero B] PCA, NMF, SVD, t-SNE helpers
│   └── paper/
│       └── icso_paper.sty        # Plantilla LaTeX única estilo MDPI Algorithms (3 páginas)
├── data/                         # [GIT-IGNORED] Datasets descargados con: .venv/bin/python -m shared.data.fetch --all
├── presentations/                # Presentaciones completas realizadas para clase
├── tests/                        # Tests unitarios pytest + mini-fixtures offline en tests/fixtures/
└── <codigo>/<nombre-ejercicio>/  # Una carpeta autocontenida por actividad/tema
    ├── todo.md                   # Spec y checklist de la actividad
    ├── main.py                   # Runner reproducible (fija semilla, guarda CSV y figuras 300 DPI)
    ├── src/                      # Solo lógica específica de esa actividad (si se reutiliza -> shared/algorithms/)
    ├── results/                  # Tablas de resultados (*.csv / *.json)
    ├── figures/                  # Gráficas 300 DPI (*.png) generadas con shared.core.plotting
    └── report/
        ├── paper.tex             # Fuente LaTeX importando ../../../shared/paper/icso_paper
        └── paper.pdf             # PDF compilado (equilibrado, 0 Overfull \hbox)
```

### Regla de oro para ubicar código
1. **¿Es una utilidad transversal** (Protocolos, evaluación clasificación/regresión/forecast/clustering, CSV, estilo de gráficas)? → **`shared/core/`** (reutilizar lo existente antes de crear nada).
2. **¿Es un modelo, preprocesador, visualizador o algoritmo reutilizable de un dominio** (`ensembles/`, `timeseries/`, `clustering/`, `dimred/`)? → **`shared/algorithms/<dominio>/`**.
3. **¿Es código específico de una sola actividad** (experimento, *tuning*, *pipeline* ad-hoc o runner)? → **`<codigo>/<ejercicio>/src/`** y **`<codigo>/<ejercicio>/main.py`**.
4. **¿Es una presentación de clase con su replicación asociada?** → **`presentations/<nombre>/`**.
5. **¿Es un dataset externo o pesado (CSV, XLSX, MAT, PDFs de artículos)?** → **Nunca subirlo a Git (`data/` y `slides/` están en `.gitignore`)**; añadir o reutilizar un `DatasetFetcher` en **`shared/data/fetchers.py`** y poblarlo con `.venv/bin/python -m shared.data.fetch --domain <dominio>`. Para tests unitarios offline, usar solo fixtures mínimos o sintéticos en `tests/fixtures/`.

---

## 3. Clean Code y SOLID (imperativo)

Todo el código Python del repositorio debe respetar estrictamente:
- **Single Responsibility (SRP):** separar carga/preprocesado, modelos/estrategias (`shared/algorithms/` o `src/`), evaluación (`shared/core/evaluation.py`), visualización (`shared/core/plotting.py`) y orquestación (`main.py`).
- **Open/Closed & Dependency Inversion (OCP / DIP):** inyectar modelos, pipelines, escaladores o forecasters en lugar de duplicar bucles de entrenamiento/evaluación.
- **Inmutabilidad y validación:** resultados como `@dataclass(frozen=True)` (`ClassificationResult`, `RegressionResult`, `ForecastResult`, `ClusteringResult`).
- **Reproducibilidad:** pasar siempre `random_state` / `seed` explícitos (`42` por defecto) y guardar métricas en `results/*.csv` y figuras a 300 DPI en `figures/*.png`.
- **Anti-leakage obligatorio en ML y Series Temporales:**
  - En ML tabular: ajustar imputadores, escaladores, codificadores y sobremuestreo (SMOTE) **solo sobre train** (preferiblemente dentro de `sklearn.pipeline.Pipeline` / `imblearn.pipeline.Pipeline`).
  - En Series Temporales: usar siempre particiones cronológicas (*walk-forward* / *holdout* temporal), nunca `train_test_split(..., shuffle=True)`.

---

## 4. Entorno Python compartido (`.venv`)

- Existe un **único entorno virtual** `.venv/` en la raíz del repo (Python 3.11+). **Nunca crear `.venv` dentro de subcarpetas.**
- Si una actividad necesita nuevas dependencias, añadirlas a [`requirements.txt`](requirements.txt) en la raíz e instalarlas con `uv pip install -r requirements.txt`.
- Al ejecutar `matplotlib` en entornos sin acceso a `$HOME`, usar `MPLCONFIGDIR=/tmp/mpl`.

---

## 5. Normas para Informes y Papers (LaTeX / PDF)

Cada tema/proyecto genera `report/paper.tex` y `report/paper.pdf`:
1. **Plantilla común:** empezar siempre con:
   ```latex
   \documentclass[9.5pt]{article}
   \usepackage{../../../shared/paper/icso_paper}
   ```
2. **Idioma y estilo:** inglés académico conciso al estilo MDPI *Algorithms* del Prof. Angel A. Juan (resumen estructurado, keywords, formulación/metodología, tablas `booktabs`, figuras a 300 DPI, resúmenes de vídeos/artículos cuando se pidan y referencias con entorno `icsorefs`).
3. **Extensión y maquetación limpia:**
   - Proyectos que pidan paper de 3 páginas (`02c`, `05` BR-Ward, etc.): **exactamente 3 páginas** equilibradas.
   - **0 warnings de `Overfull \hbox`**: dentro de `\texttt{...}`, insertar `\allowbreak{}` tras `/` y `\_` en rutas/identificadores largos.
4. **Etiquetado obligatorio de ejercicios opcionales:** marcar cualquier apartado opcional explícitamente en `\icsoheader` y con `\section{Optional Activity: ...}` o `\subsection{Optional Activity ...}`.
5. **Compilación:** compilar con `tectonic <ruta>/report/paper.tex` y verificar páginas y avisos antes de hacer commit.

---

## 6. Checklist obligatoria antes de hacer commit y push

1. **Tests:** añadir pruebas unitarias offline en `tests/` y verificar:
   ```bash
   MPLCONFIGDIR=/tmp/mpl .venv/bin/pytest -v
   ```
2. **Linter:** cero errores en todo el código añadido o tocado:
   ```bash
   .venv/bin/ruff check shared tests <tus-carpetas>
   ```
3. **Papers/Informes:** comprobar 0 `Overfull \hbox` y paginación limpia en cada PDF.
4. **Actualizar progreso:** marcar `- [x]` (`DONE`) en `<codigo>/<ejercicio>/todo.md`, [`exercises.md`](exercises.md) y [`README.md`](README.md).
5. **Higiene Git:** nunca commitear `data/`, `slides/`, `slides-md/`, `*.pptx`, `.venv/`, cachés ni temporales LaTeX.
