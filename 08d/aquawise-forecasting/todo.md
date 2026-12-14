# 08d — Project: AQUAWISE Forecasting Models (`08d/aquawise-forecasting/`)

**Propietario:** Compañero A (`@b0rxx` · Bloque `A3`)  
**Actividad cubierta:** Act. 18 (Pág. 31, **Obligatoria**, `7 pts`).

## Checklist
- [x] Resumen arquitectónico completo de AQUAWISE (inferencia batch vs. tiempo real, flujo móvil → backend → DB nube → contenedor Docker programado, Holt-Winters 7 días, XGBoost 2–3 semanas).
- [x] Contenedor Docker propio (`docker/Dockerfile`, `docker/requirements.txt`, `docker/forecast_aquawise.py`) con soporte `MODE=dev`/`MODE=prod` y `MODEL_TYPE`, compilación y ejecución verificada + captura de evidencia en `figures/`.
- [x] Análisis crítico de los modelos base (incluyendo fuga de rezagos *teacher-forced* en Diap. 29) y mejora con arquitecturas alternativas en `meter_data_test.csv` (`365` días): **validación walk-forward recursiva multi-horizonte (`h=7d` y `h=14d`)** comparando Holt-Winters (`m=90`), XGBoost (`m=90`), LightGBM (`m=365` + calendario cíclico/rolling), CatBoost, Ridge, SARIMAX y Ensemble Híbrido AQUAWISE v2.
- [x] Paper de **3 páginas exactas** (`report/paper.tex` y `report/paper.pdf`, 0 `Overfull \hbox`).
- [x] Tests unitarios offline (`pytest`) y `ruff` en verde.
