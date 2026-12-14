# 03d — Project: Dynamic Pricing (`03d/dynamic-pricing/`)

**Propietario:** Compañero A (`@b0rxx` · Bloque `A2`)  
**Actividad cubierta:** Act. 12 (Pág. 6, `3 pts` + Opcional).

## Checklist
- [x] Lectura y resumen completo de Juan, A.A., Men, Y., Medina, V. & Escoto, M. (2025) *A Learnheuristic Algorithm for Context-Aware and Multi-Period Dynamic Pricing*.
- [x] **(Opcional)** Propuesta matemática y validación computacional de una **linealización PWL-MILP condicionada por contexto** de XGBoost resuelta a optimalidad global con HiGHS (`scipy.optimize.milp`), comparando ingresos reales (bajo demanda no lineal verdadera) y tiempos de cómputo frente a Linear-Demand QP y PSO+XGBoost Learnheuristic en horizontes $T \in \{12, 24, 48\}$ y resoluciones $M \in \{10, 20, 40\}$.
- [x] Paper de **3 páginas exactas** (`report/paper.tex` y `report/paper.pdf`, 0 `Overfull \hbox`, etiquetado explícito de `Optional Activity`).
- [x] Tests unitarios offline (`pytest`) y `ruff` en verde.
