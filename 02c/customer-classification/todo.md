# 02c — Project: Customer Classification (`02c/customer-classification/`)

**Propietario:** Compañero A (`@b0rxx` · Bloque `A1`)  
**Actividad cubierta:** Act. 7 (Pág. 16, `8 pts`) — Paper científico de **exactamente 3 páginas**.

## Checklist
- [x] Preprocesado fiel a Soriano et al. (2024) y Diaps. 17–23 sobre `BBDD_V7_SINCO_SoftImputer.csv` (51.618 clientes con `SINCO != 0`, target binario `BMA_corregido <= 0`, partición 70/30 + 90/10 train/val sin data leakage).
- [x] Selección de variables (*Union Strategy* XGBoost + LightGBM sobre `X_train`).
- [x] Benchmark comparativo de 9 clasificadores (Naive Bayes, LogReg, DT, RF, Extra Trees, Gradient Boosting, XGBoost ES, LightGBM ES, CatBoost ES) midiendo ROC-AUC, PR-AUC, F1, beneficio estimado (€) y tiempos de cómputo frente a Soriano et al. (2024).
- [x] **(Opcional — Solly et al., 2026):** Ensembles balanceados (`BalancedRandomForest`, `BalancedBagging`) + red neuronal tabular (`MLPClassifier` con early stopping) y optimización de umbral de rechazo bajo restricción de omisión máxima del 8 % sobre validación.
- [x] Paper científico de **exactamente 3 páginas** (`report/paper.tex` y `report/paper.pdf`, 0 `Overfull \hbox`, etiquetado explícito de `Optional Activity`).
- [x] Tests unitarios offline (`pytest`) y `ruff` en verde.
