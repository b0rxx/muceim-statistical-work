# 03c — Project: Hurricane Losses Prediction (`03c/losses-prediction/`)

**Propietario:** Compañero A (`@b0rxx` · Bloque `A2`)  
**Actividad cubierta:** Act. 11 (Pág. 3, `8 pts`).

## Checklist
- [x] Lectura y resumen técnico de los 2 artículos de `Selected Articles/`: Lemke-Verderame, Guidotti & Franco (2025, Cat-in-a-Circle) y Men et al. (2025, *Algorithms* 19(1):15, Hybrid ML Framework).
- [x] Preprocesado fiel a Diaps. 4–19 sobre `stochastic_catalogue.csv` (3.483.569 filas / 143.490 huracanes) y `elt_singleasset_KingstonHotel.csv` (POI Kingston, Jamaica; `lb=$15k`, `ub=$115k`; 15 observaciones más cercanas pivotadas + `ffill` con duplicación de distancia).
- [x] **Etapa (a) — Clasificación multiclase** (no pagable / parcialmente pagable / totalmente pagable, desbalanceo extremo `99.91% / 0.07% / 0.02%`): comparativa de RF balanceado, XGBoost ponderado, LightGBM, CatBoost y clasificador jerárquico 2 niveles (Men et al., 2025).
- [x] **Etapa (b) — Regresión de pérdida parcial** ($15.000 \le L < 115.000$): comparativa de Ridge, RF, Extra Trees, XGBoost, LightGBM y CatBoost (5-fold CV sobre los 94 eventos parciales + evaluación end-to-end de *basis risk* en dólares sobre el test set).
- [x] Paper de **3 páginas exactas** (`report/paper.tex` y `report/paper.pdf`, 0 `Overfull \hbox`).
- [x] Tests unitarios offline (`pytest`) y `ruff` en verde.
