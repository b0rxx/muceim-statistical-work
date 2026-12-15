# Checklist de Actividades — Machine Learning II / Statistical Learning (MUCEIM · UPV)

> **Auditoría completa contra Google Drive (22 presentaciones `.pptx`, 755 diapositivas, 407 enriquecidas vía Apple Vision OCR):** **33/33 actividades verificadas página a página** (18 actividades / 61 pts para **Compañero A · Persona 1**; 15 actividades / 64 pts para **Compañero B · Persona 2**).

## Resumen del reparto

| Bloque | Propietario | Temas / Documentos | Actividades | Carga (pts) | Estado |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`A1`** — Ensemble Learning & Bagging | **Compañero A (`@b0rxx`)** | `01`, `02`, `02c` | 7 | 24 | **`DONE` (7/7)** |
| **`A2`** — Boosting & Proyectos Supervisados | **Compañero A (`@b0rxx`)** | `03`, `03c`, `03d` | 5 | 19 | **`DONE` (5/5)** |
| **`A3`** — Series Temporales | **Compañero A (`@b0rxx`)** | `08a`, `08b`, `08c`, `08d` | 6 | 18 | **`DONE` (6/6)** |
| **`B1`** — Clustering, K-Means & HC | **Compañero B** | `04`, `05`, `05b`, `05c` | 8 | 35 | `PENDING` |
| **`B2`** — Density-Based Clustering | **Compañero B** | `06`, `6b` | 3 | 16 | `PENDING` |
| **`B3`** — Reducción de Dimensionalidad | **Compañero B** | `07`, `07b` | 4 | 13 | `PENDING` |
| **Total** | **Equipo (A + B)** | **18 documentos con actividades** | **33** | **125** | **18/33** |

*(Documentos sin actividades: `00 UPV Stat Learning Course Overview`, `00b Programming with Python 101`, `02b RF and ET Basic Concepts`, `02d Random Forest Advanced Concepts`.)*

---

## Compañero A (Persona 1 — `@b0rxx`) · Supervisado (Ensembles) + Series Temporales

### `01` — Intro to Ensemble Learning (`01/ensemble-intro/`) · `A1`
- [x] **Act. 1 (Pág. 13) — Bias-Variance Trade-off** · ⚖️ `2 pts`
  - [x] Generar código original ilustrando sesgo/underfitting, varianza/overfitting y equilibrio sesgo-varianza (curvas de complejidad y descomposición empírica).
  - [x] Explicar resultados con gráficas 300 DPI y tablas en el informe PDF ([`01/ensemble-intro/report/paper.pdf`](01/ensemble-intro/report/paper.pdf)).
- [x] **Act. 2 (Pág. 28) — Bootstrap, Bagging, Boosting y Diversidad** · ⚖️ `2 pts`
  - [x] Generar código ilustrando ensemble learning, bootstrap/bagging, boosting, comparación bagging vs. boosting y diversidad de modelos (p. ej. `make_moons` / clasificación no lineal).
  - [x] Explicar cómo ilustran por qué funciona el ensemble learning.
- [x] **Act. 3 (Pág. 44) — Voting, Stacking y Aplicaciones de Negocio + Ética** · ⚖️ `3 pts`
  - [x] Generar código comparando Hard/Soft Voting, Stacking, Bagging y Boosting con validación reproducible.
  - [x] Documentar aplicaciones empresariales adicionales de Ensemble Learning (finanzas, sanidad, industria, energía, logística) incluyendo consideraciones éticas (sesgo algorítmico, explicabilidad, privacidad, auditoría).

---

### `02` — Bagging Techniques: Random Forest & Extra Trees (`02/bagging-rf-et/`) · `A1`
- [x] **Act. 4 (Pág. 15) — Bootstrap, Bagging y Teorema Central del Límite** · ⚖️ `3 pts`
  - [x] Código original de bootstrap, bagging, CLT y estimación de intervalos de confianza / parámetros poblacionales.
  - [x] Resumen de los 2 vídeos (`b5xQmk9veZ4`, `Xz0x-8-cgaQ`) desde transcripción verbatim en [`02/bagging-rf-et/report/paper.pdf`](02/bagging-rf-et/report/paper.pdf).
- [x] **Act. 5 (Pág. 23) — Random Forest y Extra Trees (Clasificador y Regresor)** · ⚖️ `3 pts`
  - [x] Código comparando RF y ET en clasificación y regresión (calidad predictiva vs. tiempos de cómputo).
  - [x] Resumen de los 2 vídeos (`J4Wdy0Wc_xQ`, `y6NI9qZBwgw`) desde transcripción verbatim.
- [x] **Act. 6 (Pág. 38) — Estrategias de Optimización de RF/ET** · ⚖️ `3 pts`
  - [x] Código cubriendo importancia de variables (MDI y permutación), validación cruzada, *early stopping* (`warm_start`), error Out-of-Bag (OOB), `GridSearchCV` y `RandomizedSearchCV`.
  - [x] Resumen de los 2 vídeos (`fSytzGwwBVw`, `lfiw2Rh2v8k`) desde transcripción verbatim.

---

### `02c` — Project: Customer Classification (`02c/customer-classification/`) · `A1`
- [x] **Act. 7 (Pág. 16) — Clasificación de Clientes de Seguros (Paper 3 págs.)** · ⚖️ `8 pts`
  - [x] Entrenar y comparar múltiples clasificadores (Naive Bayes, Logistic Regression, Decision Tree, RF, Extra Trees, HistGradientBoosting, XGBoost ES, LightGBM ES, CatBoost ES) sobre `BBDD_V7_SINCO_SoftImputer.csv` (con pipeline anti-leakage).
  - [x] Comparar métricas (ROC-AUC, PR-AUC, F1, beneficio estimado en €) y tiempos de cómputo frente a Soriano-Gonzalez et al. (2024, *Information* 15(9):546).
  - [x] *(Opcional)* Extensión avanzada inspirada en Solly et al. (2026, *Risks* 14(4):91): ensembles balanceados (`BalancedRandomForest`, `BalancedBagging HGB`) y umbral optimizado bajo restricción de omisión $\le 8\%$, más Model Optimization Top-4 (`5-Fold CV + ES + OOF Stacking`) y PCA selectivo en el bloque `INE_*` (`k=5`, `83,3 %` var. → **`€1.322.317`**).
  - [x] Redactar paper científico de **exactamente 3 páginas** ([`02c/customer-classification/report/paper.pdf`](02c/customer-classification/report/paper.pdf)).

---

### `03` — Boosting Methods: AdaBoost, Gradient Boosting, XGBoost (`03/boosting-methods/`) · `A2`
- [x] **Act. 8 (Pág. 25) — AdaBoost, Gradient Boosting, XGBoost, LightGBM y CatBoost** · ⚖️ `3 pts`
  - [x] Código original comparando los 5 métodos de boosting frente a bagging en calidad y tiempo de entrenamiento.
  - [x] Resumen del vídeo (`LsK-xG1cLYA`, StatQuest AdaBoost) desde transcripción verbatim en [`03/boosting-methods/report/paper.pdf`](03/boosting-methods/report/paper.pdf).
- [x] **Act. 9 (Pág. 38) — Optimización de Modelos Boosting (XGBoost y CatBoost)** · ⚖️ `3 pts`
  - [x] Código cubriendo importancia de variables, CV, *early stopping*, `GridSearchCV` y `RandomizedSearchCV` en XGBoost y CatBoost.
  - [x] Resumen del vídeo (`3CC4N4z3GJc`, StatQuest Gradient Boost) desde transcripción verbatim.
- [x] **Act. 10 (Pág. 52) — XGBoost Avanzado: Desbalanceo, CV + Early Stopping y Categóricas** · ⚖️ `2 pts`
  - [x] Código cubriendo clasificación binaria desbalanceada (`scale_pos_weight`), CV + *early stopping* y codificación nativa de variables categóricas (`enable_categorical=True`) + serialización `.ubj` verificada.

---

### `03c` — Project: Losses Prediction (`03c/losses-prediction/`) · `A2`
- [x] **Act. 11 (Pág. 3) — Predicción de Pérdidas por Huracanes (Cat Bonds — Kingston Hotel)** · ⚖️ `8 pts`
  - [x] Leer y resumir los 2 artículos de `Selected Articles/`: Lemke-Verderame et al. (2025, Cat-in-a-Circle) y Men et al. (2025, Hybrid ML Framework).
  - [x] Analizar el preprocesado de las diapositivas sobre `stochastic_catalogue.csv` (3,48M filas / 143.490 eventos) y `elt_singleasset_KingstonHotel.csv`.
  - [x] Construir etapa (a): clasificación multiclase (`non-payable`, `partially payable`, `fully payable`) comparando 5 clasificadores (`CatBoost 3-Class` Macro-F1 `0.6889`, `Hierarchical 2-Level` `0.6753` en `0.86 s`).
  - [x] Construir etapa (b): regresión de pérdida real para eventos parcialmente pagables (6 regresores 5-fold CV + `-82.5%` *basis risk* end-to-end frente a Cat-in-a-Circle).
  - [x] Documentar resultados y arquitectura híbrida en informe PDF de 3 páginas ([`03c/losses-prediction/report/paper.pdf`](03c/losses-prediction/report/paper.pdf)).

---

### `03d` — Project: Dynamic Pricing (`03d/dynamic-pricing/`) · `A2`
- [x] **Act. 12 (Pág. 6) — Learnheuristic para Dynamic Pricing** · ⚖️ `3 pts`
  - [x] Leer y resumir Juan et al. (2025) *A Learnheuristic Algorithm for Context-Aware and Multi-Period Dynamic Pricing*.
  - [x] *(Opcional)* Proponer y validar computacionalmente una **linealización PWL-MILP condicionada por contexto** de XGBoost resuelta con HiGHS (`scipy.optimize.milp`) frente a Linear QP y PSO+XGBoost en $T\in\{12,24,48\}$ ([`03d/dynamic-pricing/report/paper.pdf`](03d/dynamic-pricing/report/paper.pdf)).

---

### `08a` — Preprocessing Time Series Data with Python (`08a/ts-preprocessing/`) · `A3`
- [x] **Act. 13 (Pág. 16, Opcional) — Preprocesado Temporal con pandas + GenAI** · ⚖️ `2 pts`
  - [x] *(Opcional)* Ejemplo original completo cubriendo `Timestamp`, `Period`, `date_range`, `to_datetime`, `shift`/`div`/`sub`/`mul`, normalización base 100 y tasas de crecimiento, `concat`, `asfreq()` y `resample()` sobre datasets del curso (`google.csv`, `msft_aapl.csv`, `sp500.csv`).
  - [x] *(Opcional)* Análisis comparativo razonado de herramientas GenAI para preprocesamiento de datos temporales con ejemplos concretos ([`08a/ts-preprocessing/report/paper.pdf`](08a/ts-preprocessing/report/paper.pdf)).

---

### `08b` — TSA 101 and Exponential Smoothing (`08b/tsa-exp-smoothing/`) · `A3`
- [x] **Act. 14 (Pág. 23, Opcional) — Componentes, Medias Móviles, Tendencia y Precisión** · ⚖️ `2 pts`
  - [x] *(Opcional)* Ejemplos numéricos reproducibles cubriendo tendencia, estacionalidad aditiva vs. multiplicativa, medias móviles (`WMA(4)` `MAPE=3.09%` en `Riverc.csv`), análisis de tendencia, descomposición clásica y métricas MAD, MSD, RMSE y MAPE.
- [x] **Act. 15 (Pág. 42, Opcional) — Suavizado Exponencial (SES, Holt, Holt-Winters)** · ⚖️ `2 pts`
  - [x] *(Opcional)* Ejemplos numéricos de SES ($\alpha$), Holt ($\alpha, \gamma$) y Holt-Winters aditivo/multiplicativo ($\alpha, \gamma, \delta$) en `AirPassengers.csv` (`h=24m`, HW Multiplicativo `MAPE=6.39%`, `RMSE=32.49`) en [`08b/tsa-exp-smoothing/report/paper.pdf`](08b/tsa-exp-smoothing/report/paper.pdf).

---

### `08c` — TSA with ARIMA and SARIMAX Models (`08c/tsa-arima-sarimax/`) · `A3`
- [x] **Act. 16 (Pág. 37, Opcional) — ACF/PACF, Box-Jenkins, AR/MA/ARMA/ARIMA y auto_arima** · ⚖️ `2 pts`
  - [x] *(Opcional)* Ejemplos numéricos con rezagos, ACF/PACF, diferenciación $\Delta\Delta_{12}\ln y_t$, test ADF ($p=0.0002$), selección AIC/BIC (`grid_search_sarimax`, top-6 candidatos) y diagnosis Ljung-Box de residuos.
- [x] **Act. 17 (Pág. 51, Opcional) — ARIMA, SARIMA y SARIMAX + Vídeo** · ⚖️ `3 pts`
  - [x] *(Opcional)* Reproducción documentada de exploración, *rolling statistics*, test ADF, Auto-ARIMA vs. Auto-SARIMA (`-57.5%` RMSE en `AirPassengers`), y ARIMA/ARIMAX/SARIMA/SARIMAX con exógenas de clima/festivos (`meter_data_test.csv`, `MAPE=6.64%`).
  - [x] *(Opcional)* Resumen verbatim del vídeo *TS forecasting using ARIMAX and SARIMAX in Python* (`youtu.be/9Kc5vuC48ME`) en [`08c/tsa-arima-sarimax/report/paper.pdf`](08c/tsa-arima-sarimax/report/paper.pdf).

---

### `08d` — Project: AQUAWISE Forecasting Models (`08d/aquawise-forecasting/`) · `A3`
- [x] **Act. 18 (Pág. 31) — Proyecto AQUAWISE: Previsión de Consumo de Agua + Docker** · ⚖️ `7 pts`
  - [x] Resumir el enfoque AQUAWISE de las diapositivas (inferencia batch vs. tiempo real, Holt-Winters 7 días, XGBoost 2–3 semanas, arquitectura Docker).
  - [x] Construir `Dockerfile` propio (`aquawise-forecast:v2`), ejecutar el contenedor verificado con Colima/Docker (`hw` `0.03 s`, `ensemble` `0.14 s`) y generar evidencia en `figures/fig2_docker_container.png`.
  - [x] Auditar la fuga de rezagos *teacher-forced* de Diap. 29 y mejorar los modelos base bajo evaluación walk-forward recursiva (`h=7d` y `h=14d`): `CatBoost (m=365)` logra mejor RMSE (`10.89 L` / `11.73 L`, `Last-7d MAPE=6.00%`) y `AQUAWISE v2 Hybrid Ensemble` / `Ridge` superan consistentemente ambos baselines ([`08d/aquawise-forecasting/report/paper.pdf`](08d/aquawise-forecasting/report/paper.pdf)).

---

## Compañero B (Persona 2) · No Supervisado (Clustering) + Reducción de Dimensionalidad

### `04` — Intro to Clustering (`04/clustering-intro/`) · `B1`
- [ ] **Act. 19 (Pág. 16)** — Código de K-Means y elección de $K$ + resumen vídeo (`youtu.be/4b5d3muPQmA`). · ⚖️ `3 pts`
- [ ] **Act. 20 (Pág. 26)** — Código de clustering jerárquico (dendrogramas, aglomerativo vs. divisivo) y DBSCAN + resumen vídeo (`youtu.be/7xHsRkOdVwo`). · ⚖️ `3 pts`
- [ ] **Act. 21 (Pág. 38)** — Código de GMM y algoritmo EM + resumen vídeo (`youtu.be/wT2yLNUfyoM`). · ⚖️ `3 pts`
- [ ] **Act. 22 (Pág. 54)** — Caso práctico de negocio con clustering (dataset real + código) y presentación de 5–7 min. · ⚖️ `7 pts`

### `05` — K-means and Hierarchical Clustering (`05/kmeans-hc/`) · `B1`
- [ ] **Act. 23 (Pág. 47)** — Código de K-Means (codo, silueta, gap statistic, segmentación de clientes, compresión de color) + resumen vídeo (`youtu.be/ikt0sny_ImY`). · ⚖️ `3 pts`
- [ ] **Act. 24 (Pág. 78)** — Resumen vídeo (`youtu.be/7xHsRkOdVwo`) + **paper original de 3 páginas** sobre *Biased-Randomized Ward's method* (Grasas et al., 2017) y sus aplicaciones. · ⚖️ `7 pts`

### `05b` — Project: Clustering by Sales Over Time (`05b/sales-clustering/`) · `B1`
- [ ] **Act. 25 (Pág. 4)** — Analizar código base (`store_sales_over_time.csv`: K-Means + silhouette + PCA), mejorar $k$, añadir clustering jerárquico y comparar resultados. · ⚖️ `5 pts`

### `05c` — Project: Applying to a Call for AI Projects (`05c/ai-call-proposal/`) · `B1`
- [ ] **Act. 26 (Pág. 7)** — Esbozar propuesta original y detallada para `2025_Call_for_AI_proposals.pdf` alineada con el consorcio (UPV, i2Cat, UPC, UOC); *(Opcional)* presentación en clase. · ⚖️ `4 pts`

### `06` — Density-Based Clustering (`06/density-clustering/`) · `B2`
- [ ] **Act. 27 (Pág. 17)** — Código de DBSCAN (`eps`, `MinPts`, puntos core/border/noise) + resumen vídeo (`youtu.be/RDZUdRSDOok`). · ⚖️ `3 pts`
- [ ] **Act. 28 (Pág. 33)** — Código de DBSCAN (segmentación clientes, `Absenteeism_at_work.csv` con t-SNE + silhouette, ajuste de hiperparámetros) + caso práctico de negocio con clustering. · ⚖️ `6 pts`

### `6b` — Project: DBSCAN for the VRP (`06b/dbscan-vrp/`) · `B2`
- [ ] **Act. 29 (Pág. 21)** — Estrategia propia *cluster-first / route-second* con DBSCAN sobre instancias Kelly del VRP + *(Opcional)* comparativa numérica y gap vs. heurística sin clustering y BKS. · ⚖️ `7 pts`

### `07` — Dimensionality Reduction Techniques (`07/dim-reduction/`) · `B3`
- [ ] **Act. 30 (Pág. 45)** — Código de PCA y Análisis Factorial + resumen de otros métodos de reducción + resumen vídeo (`youtu.be/HMOI_lkzW08`). · ⚖️ `4 pts`
- [ ] **Act. 31 (Pág. 73)** — Código de segmentación de clientes con K-Means y K-Means + PCA (silhouette). · ⚖️ `2 pts`
- [ ] **Act. 32 (Pág. 87)** — Código de t-SNE (vs. PCA y clustering con t-SNE) y SVD. · ⚖️ `2 pts`

### `07b` — Project: Dimensionality Reduction Applications (`07b/dim-reduction-apps/`) · `B3`
- [ ] **Act. 33 (Pág. 3)** — Analizar código (PCA rostros, NMF `20newsgroups`, SVD MovieLens), extender y mejorar un caso base. · ⚖️ `5 pts`
  - [x] **[COMÚN OBLIGATORIO — Compañero A (`DONE`)]** Contribución individual (18/18 actividades + infraestructura SOLID) y feedback personal del curso redactados en [`common/contribution-and-feedback/report/paper.pdf`](common/contribution-and-feedback/report/paper.pdf).
  - [ ] **[COMÚN OBLIGATORIO — Compañero B (`PENDING`)]** Completar su bloque de contribuciones (`B1`–`B3`) y feedback individual en [`common/contribution-and-feedback/report/paper.tex`](common/contribution-and-feedback/report/paper.tex).
