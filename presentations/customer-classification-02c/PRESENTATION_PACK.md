# Material Completo de Presentación — Customer Classification in Auto Insurance (`02c`)

> **Tema:** *Balancing Risk and Profit in Auto Insurance: Multi-Model Benchmark, Omission-Constrained Ensembles, and Selective k-Fold CV Model Optimization*  
> **Duración ideal:** **7–8 minutos** (11 diapositivas, ~40 s/slide) + 2–3 min de preguntas  
> **Artículos base del profesor:**
> - **Soriano-Gonzalez, R., Tsertsvadze, V., Osorio, C., Fuster, N., Juan, A. A., & Perez-Bernabeu, E. (2024).** *Balancing Risk and Profit: Predicting the Performance of Potential New Customers in the Insurance Industry.* **Information**, 15(9), 546. `https://doi.org/10.3390/info15090546`
> - **Solly, F. L., Soriano-Gonzalez, R., Juan, A. A., & Guerrero, A. (2026).** *Advanced Insurance Risk Modeling for Pseudo-New Customers Using Balanced Ensembles and Transformer Architectures.* **Risks**, 14(4), 91. `https://doi.org/10.3390/risks14040091`
>
> **Figuras 300 DPI listas para insertar (en `figures/` de esta misma carpeta):**
> 1. `figures/fig1_profit_and_roc.png` — Beneficio en test (€M) de los 12 modelos base + curvas ROC ($n = 15{,}486$).
> 2. `figures/fig2_omission_profit_curve.png` — Sensibilidad del beneficio real frente a la tasa de omisión de clientes (0 % a 16 %, corte Solly en 8 %).
> 3. `figures/fig3_model_optimization.png` — Salto "Antes vs. Después" al aplicar Model Optimization (RandomizedSearch + 5-Fold CV + Early Stopping + OOF Stacking) a los Top-4 de Table 1 + Top-10 variables de riesgo consensuadas.
> 4. `figures/fig4_ine_pca_analysis.png` — Scree Plot + Varianza Acumulada del bloque censal `INE_*` (57 cols → $k=5$ al umbral $\ge 80\%$ = `83,3 %`) + progresión paso a paso hasta el récord final (**`1.334.963 €` OOF / `1.336.240 €` `@8 %`**).
> 5. `figures/fig5_union_venn_ine_pca.png` — Diagrama de Venn actualizado (estilo Soriano 2024) tras aplicar PCA al bloque INE *antes* de Union Feature Selection (`XGBClassifier` + `LGBMClassifier` $\ge 1\%$): pasa de `20` → **`37` variables** (destapando `INE_PC3` + 17 predictores reales).

---

## 1. Hilo Conductor (Elevator Pitch en 30 segundos)

> *"Una aseguradora de coches en España quiere decidir si aceptar o rechazar a clientes nuevos sin historial interno. El problema es que el 81 % son rentables con márgenes modestos (~247 €), pero el 19 % restante genera pérdidas de cola pesada (media > 1.097 €, picos de -185.990 €). Si aceptamos a todos, ganamos 406.006 € en el test set. Replicamos Soriano et al. (2024) con 9 modelos, extendemos con la estrategia de Solly et al. (2026) bajo un tope comercial de rechazar como máximo el 8 % de clientes, y aplicamos Model Optimization selectiva (RandomizedSearch + 5-Fold CV + Early Stopping + OOF Stacking) solo a los 4 mejores modelos de la Tabla 1. Resultado: pasamos de **406.006 €** a **1.313.066 €** (**3,23× más beneficio**, **+80.403 €** por encima de Soriano 2024 y **Test AUC = 0.7332**), con cero data leakage."*

---

## 2. Guion Slide a Slide (11 Diapositivas Listas para Montar)

### Slide 1 — Portada
- **Título:** *Balancing Risk & Profit in Auto Insurance*
- **Subtítulo:** *Multi-Model Classification, Omission-Constrained Ensembles & Selective k-Fold Model Optimization*
- **Metadatos:** Statistical Learning / Machine Learning II — MUCEIM · UPV | Proyecto `02c` (Soriano 2024 + Solly 2026) | Autor: Compañero A (`@b0rxx`)
- **Guion oral (15 s):** *"Buenos días. Voy a presentar nuestro trabajo sobre el proyecto 02c de clasificación de nuevos clientes en seguros de automóvil, donde replicamos Soriano et al. (2024), incorporamos la extensión opcional de Solly et al. (2026) y aplicamos las técnicas de Model Optimization del curso sobre los mejores modelos."*

---

### Slide 2 — El Problema de Negocio: El "Vacío de Datos" y el Coste Asimétrico
- **Bullets para la slide:**
  - **Contexto:** Aseguradora española de autos ante clientes *pseudo-nuevos* (sin historial interno de siniestros, solo datos básicos + registro inter-aseguradoras **SINCO**).
  - **Target económico (AAP — `BMA_corregido`):**
    $$\text{AAP}_i = \frac{p_i - c_i - a_i - 0.15\, p_i}{e_i}$$
    - **Clase 0 (Aceptar):** $\text{AAP}_i > 0$ (**80,8 %** de clientes).
    - **Clase 1 (Excluir / Alto Riesgo):** $\text{AAP}_i \le 0$ (**19,2 %** de clientes).
  - **Asimetría extrema de errores:**
    - **Falso Positivo** (rechazar buen cliente): pérdida media de oportunidad $\approx 247\text{ €}$.
    - **Falso Negativo** (aceptar mal cliente): pérdida media $> 1{,}097\text{ €}$ (colas hasta $-185{,}990\text{ €}$).
  - **Impacto sin ML (Test $n=15{,}486$):** Aceptar a todos da solo **406.006 €** (11,0 % del máximo teórico de **3.674.846 €**).
- **Guion oral (45 s):** *"El reto real aquí no es clasificar por clasificar. Un falso positivo nos cuesta unos 247 € de margen no ganado, pero un falso negativo puede costarnos más de 1.000 € de media y hasta 185.000 € en un siniestro grave. Por eso el beneficio base sin modelo en el test set es de solo 406.006 €, apenas un 11 % del techo teórico."*

---

### Slide 3 — Pipeline Zero-Leakage y Selección de Variables (Union Strategy)
- **Bullets para la slide:**
  - **Dataset real:** `BBDD_V7_SINCO_SoftImputer.csv` (`116.934` registros, `200` columnas).
  - **Higiene anti-leakage estricta:**
    1. Eliminamos variables *post-póliza* no disponibles al suscribir (`PrimaTotalPoliza`, `ComisionTotalPoliza`, `SiniestralidadTotalPoliza`, `ExposicionTotalPoliza`, `BMA_pol`).
    2. Filtramos a clientes con registro SINCO válido (`SINCO != 0`) → **`51.618` pólizas**.
    3. Partición exacta de Soriano (2024): **70 % desarrollo (`36.132`: `32.518` train + `3.614` val)** y **30 % test sellado (`15.486`)**.
  - **Union Feature Selection (solo sobre `X_train`):** XGBoost + LightGBM (importancia normalizada $\ge 0.01$) → **`20` variables** clave (reduciendo 90 % de dimensionalidad).
- **Visual sugerido:** Diagrama de flujo simple: `116,934 raw → Drop post-policy + SINCO!=0 → 51,618 → 70/30 Split → Union XGB+LGBM (20 vars)`.
- **Guion oral (40 s):** *"Para que los resultados sean 100 % honestos, quitamos todas las variables que solo existen después de emitir la póliza y dejamos el test set de 15.486 clientes completamente sellado. Usando la estrategia Union de XGBoost y LightGBM solo en train, bajamos de 194 columnas a 20 variables muy limpias."*

---

### Slide 4 — Table 1 (Core): 9 Clasificadores vs. Soriano et al. (2024)
- **Visual:** Insertar **`figures/fig1_profit_and_roc.png`** (mitad izquierda/derecha o a ancho completo).
- **Tabla compacta clave (umbral estándar `0.50`):**

| Modelo (Core — Split único) | Test AUC | PR-AUC | Excl. (%) | Beneficio Test (€) | % Máx | Tiempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sin Modelo (Aceptar todos) | 0.5000 | 0.192 | 0.0 % | 406.006 € | 11,0 % | 0,00 s |
| Naive Bayes / LogReg / DT ($d=8$) | 0.642–0.700 | 0.293–0.435 | 1,2–14,8 % | 527k–1,12M € | 14–30 % | 0,02–0,15 s |
| Random Forest / Extra Trees | 0.709–0.725 | 0.390–0.457 | 0,2–4,1 % | 427k–870k € | 12–24 % | 0,56–1,71 s |
| HistGradientBoosting | 0.7303 | **0.477** | 5,9 % | **1.215.400 €** | **33,1 %** | 0,65 s |
| XGBoost (Early Stop) | 0.7316 | 0.471 | 5,6 % | 1.185.968 € | 32,3 % | **0,31 s** |
| LightGBM (Early Stop) | 0.7312 | 0.475 | 5,0 % | 1.115.504 € | 30,4 % | 0,33 s |
| **CatBoost (Early Stop)** | **0.7319** | 0.469 | 5,4 % | 1.147.302 € | 31,2 % | 0,94 s |
| *Ref. Soriano et al. (2024) XGB ES* | *0.7200* | — | *6,5 %* | *1.232.663 €* | *33,5 %* | *10,0 s* |

- **Guion oral (50 s):** *"En la Tabla 1 vemos dos mensajes clarísimos: primero, los modelos clásicos y Bagging puro se quedan cortos en ranking o son demasiado conservadores con el corte 0.50; segundo, el Gradient Boosting domina por completo. CatBoost y XGBoost superan el AUC de Soriano 2024 (0.732 frente a 0.720) entrenando 10 a 30 veces más rápido (menos de 1 segundo)."*

---

### Slide 5 — Extensión Opcional (Solly et al., 2026): Umbral de Negocio ($\le 8\%$) y Ensembles Balanceados
- **Bullets para la slide:**
  - **El límite de `p >= 0.50`:** No respeta la asimetría financiera ni los objetivos comerciales.
  - **Optimización restringida en validación (Solly 2026):** Maximizar el beneficio esperado rechazando como máximo el **8 %** de los solicitantes:
    $$r^* = \arg\max_{r \in [0.01, 0.08]} \sum_{i \in \mathcal{V}} \text{AAP}_i \cdot \mathbb{I}\!\left[\hat{p}_i < Q_{1-r}(\hat{p}_{\mathcal{V}})\right]$$
  - **3 arquitecturas avanzadas evaluadas (split único):**
    - **CatBoost ES ($\le 8\%$):** sube de `1.147.302 €` → **`1.255.167 €`** (`+9,4 %`, 7,1 % excl.).
    - **Balanced Bagging HGB ($\le 8\%$):** **`1.278.552 €`** (`34,8 %` máx., **`3,15×`** baseline, **`+45.889 €`** sobre Soriano 2024).
    - **Balanced RF ($\le 8\%$):** `1.068.646 €` (`AUC 0.7232`, por debajo de los ensembles de boosting balanceados).
- **Visual:** Insertar **`figures/fig2_omission_profit_curve.png`**.
- **Guion oral (45 s):** *"Siguiendo Solly et al. (2026), en vez de usar el corte fijo 0.50 optimizamos el umbral bajo el límite comercial de no rechazar más del 8 % de clientes. Solo con alinear el corte al negocio, CatBoost sube casi un 10 % en beneficio y Balanced Bagging HGB alcanza 1,28 millones, superando ya a Soriano 2024 en 45.889 €."*

---

### Slide 6 — ¿Por Qué Aplicar Model Optimization Solo a los Top-4 de Table 1?
- **Bullets para la slide:**
  - **Principio de eficiencia (Topics `02` y `03`):** Optimizar modelos débiles (Naive Bayes, LogReg, DT) no cierra la brecha estructural; concentramos el cómputo en los **Top-4 de Table 1**: **CatBoost, XGBoost, LightGBM y Balanced Bagging HGB**.
  - **Problemas del split único 90/10:**
    1. Desperdicia un 10 % de los datos de desarrollo (`3.614` pólizas) fuera del entrenamiento.
    2. Calibrar Early Stopping y el umbral $\le 8\%$ sobre solo `3.614` clientes introduce ruido de muestreo.
  - **Nuestro pipeline de Model Optimization (4 piezas del curso):**
    1. **Randomized Hyperparameter Search** (profundidad/hojas, `lr`, regularización $L_2$, `min_child`, y ratio de *undersampling* $r$ en Balanced Bagging).
    2. **5-Fold Stratified Cross-Validation + Early Stopping por fold** (paciencia `45` rondas) → predicciones **Out-of-Fold (OOF)** sobre las **36.132 pólizas** + promediado de 5 modelos en test.
    3. **Calibración OOF del umbral $\le 8\%$** (10× más datos que `X_val`, 0 % leakage).
    4. **Top-4 OOF Stacking** (`LogisticRegression` meta-learner regularizado con evaluación OOF anidada).
- **Guion oral (50 s):** *"Aquí aplicamos todas las herramientas de optimización vistas en clase de forma quirúrgica, solo sobre los 4 mejores modelos. Al pasar de un split único 90/10 a 5-Fold Stratified CV con Early Stopping y RandomizedSearch, aprovechamos las 36.132 pólizas de desarrollo, reducimos la varianza promediando 5 modelos y calibramos el umbral del 8 % con 10 veces más datos Out-of-Fold."*

---

### Slide 7 — Table 2: Impacto Real de Model Optimization (Antes vs. Después)
- **Visual:** Insertar **`figures/fig3_model_optimization.png`** (Panel a: salto de beneficio; Panel b: Top-10 predictores).
- **Tabla de resultados reales (mismo test set sellado $n = 15{,}486$):**

| Modelo Optimizado (5-Fold CV + ES) | OOF AUC ($\pm$ std) | Test AUC | PR-AUC | Excl. | Beneficio Test (€) | $\Delta$ vs. Table 1 | Hiperparámetros / Árboles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| XGBoost CV+ES (`0.50`) | $0.7253 \pm 0.0068$ | 0.7306 | 0.465 | 5,5 % | 1.188.703 € | `+2.735 €` | `d=4, lr=0.03, l2=5` (267 it.) |
| **XGBoost CV+ES ($\le 8\%$)** | $0.7253 \pm 0.0068$ | 0.7306 | 0.465 | 7,9 % | **1.309.564 €** | **`+123.596 €`** | OOF $\tau=0.413$ (`15,4 s`) |
| LightGBM CV+ES (`0.50`) | $\mathbf{0.7273} \pm 0.0063$ | 0.7325 | 0.473 | 5,9 % | 1.199.627 € | **`+84.123 €`** | `leaves=15, lr=0.02, l2=15` (359 it.) |
| **LightGBM CV+ES ($\le 8\%$)** | $\mathbf{0.7273} \pm 0.0063$ | 0.7325 | 0.473 | 8,0 % | **1.309.250 €** | **`+193.746 €`** | OOF $\tau=0.429$ (`16,3 s`) |
| **CatBoost CV+ES ($\le 8\%$)** | $0.7264 \pm \mathbf{0.0053}$ | 0.7320 | 0.471 | 8,0 % | **1.303.951 €** | **`+48.784 €`** | `d=7, lr=0.03, l2=15` (334 it.) |
| **BalBag HGB CV+ES ($\le 8\%$)** | $0.7249 \pm 0.0069$ | 0.7325 | 0.471 | 7,8 % | **1.289.679 €** | **`+11.127 €`** | `ratio=0.6, leaves=15, l2=4` |
| **🏆 Top-4 OOF Stacking ($\le 8\%$)** | $0.7270 \pm 0.0063$ | **0.7332** | **0.474** | 8,0 % | **1.313.066 €** | **`+34.514 €`** *(vs. mejor T1)* | Meta-LR (`Cat .33, LGB .30, BB .28`) |

- **Guion oral (55 s):** *"El resultado es contundente: los 4 modelos mejoran sin excepción y TODOS superan los 1,29 millones. Fijaos en LightGBM: incluso dejando el corte en 0.50 gana +84.000 € solo gracias a la regularización (`leaves=15, l2=15`) y al 5-fold CV+ES, y con el corte OOF llega a 1,309M €. CatBoost logra la menor desviación entre folds (`±0.0053`), Balanced Bagging descubre que el ratio óptimo de undersampling es `0.6`, y al combinar los 4 mediante OOF Stacking batimos todos los récords: **Test AUC 0.7332**, **PR-AUC 0.474** y **1.313.066 €** de beneficio (+80.403 € sobre Soriano 2024)."*

---

### Slide 8 — Progresión Paso a Paso: PCA en el Bloque Censal `INE_*` ($\ge 80\%$) + PCA-First Union FS (Récord `1.336.240 €`)
- **Visuales:** Insertar **`figures/fig4_ine_pca_analysis.png`** (Scree Plot + escalera de euros) y **`figures/fig5_union_venn_ine_pca.png`** (Diagrama de Venn actualizado estilo Soriano 2024).
- **Selección del umbral $\ge 80\%$ en las 57 columnas `INE_001..INE_057`:**
  - `PC1 = 41,2 %` · `PC2 = 17,2 %` · `PC3 = 12,9 %` · `PC4 = 7,3 %` (acum. `78,7 % < 80 %`) → **`PC5 = 4,7 %` cruza el umbral (`83,3 %`)** ⇒ exactamente **`k = 5` componentes** (ajustados fold a fold, 0 % leakage).
- **Hallazgo clave (PCA INE *antes* de Union Feature Selection `XGB + LGBM ≥ 1 %`):**
  - Al comprimir las 57 columnas colineales del INE antes de seleccionar variables, dejan de diluir los splits y el filtro Union pasa de **`20` → `37` variables** (`7` compartidas, `8` exclusivas XGB, `22` exclusivas LGBM): entra **`INE_PC3`** (`1,04 %` LGB) y se destapan **17 variables reales** (`NumeroDanyosMaterialesSINCO`, `DGT_001`, `id72_2`, `TiempoSINCO_Anos`, `NotaLUA_F`, bloque `SEA_*`, bloque `DGC_*`, `IGN_001`).
- **Comparativa progresiva paso a paso (Test $n = 15{,}486$):**
  1. **Baseline sin tocar nada (XGBoost Single Split, `0.50`):** `1.185.968 €` (`5,6 %` excl.).
  2. **+ Solo PCA en `INE_*` (`k=5`, Single Split, `0.50`):** `1.170.886 €` (`-15,1k €`, sin optimizar el umbral no se monetiza).
  3. **+ 5-Fold CV + Early Stopping + Umbral $\le 8\%$ (sin PCA):** `1.311.458 €` (`+125,5k €`).
  4. **+ Añadir 5 INE-PCs sobre las 20 Union:** `BalBag + 5 PCs` = `1.317.551 €` (OOF) / `1.315.402 €` (`@8 %`); `XGB + 5 PCs` = `1.322.317 €` (`+136,3k €`).
  5. **🏆 PCA-First → Union FS (`37` variables) + 5-Fold CV + ES + $\le 8\%$ (XGBoost):**
     - **Umbral OOF (`7,89 %` excl., 0 % leakage):** **`1.334.963 €`** (**`+102.300 €`** sobre Soriano 2024).
     - **Corte exacto `8,0 %`:** **`1.336.240 €`** (**`+150,3k €`** sobre Baseline, **`36,4 %`** del techo, **`3,29×`** sin ML, **`+103.577 €`** sobre Soriano 2024).
- **Guion oral (50 s):** *"Primero comprimimos las 57 columnas colineales del INE exigiendo al menos un 80 % de varianza —con 4 componentes nos quedamos en 78,7 %, así que el umbral elige exactamente k=5 (83,3 %). El hallazgo más potente llegó al aplicar esa compresión ANTES de la selección Union de XGBoost y LightGBM: al eliminar la colinealidad del INE, dejan de robarse splits y se destapan 18 predictores clave —entre ellos `INE_PC3`, `DGT_001`, daños materiales SINCO y variables SEA/DGC—, pasando de 20 a 37 variables y disparando el beneficio a 1.334.963 € en OOF y 1.336.240 € al 8 %: más de +100.000 € por encima del paper original."*

---

### Slide 9 — Interpretabilidad: Top-10 Factores de Riesgo Consensuados (5-Fold CV)
- **Visual:** Zoom o referencia al Panel (b) de **`figures/fig3_model_optimization.png`** (Top-10 Consensus Feature Importance).
- **Top-10 consenso (media normalizada de CatBoost + XGBoost + LightGBM en 5-Fold CV):**
  1. `id55` (**20,4 %**) — atributo tarifario/segmento de riesgo principal.
  2. `AnyoPoliza` (**11,0 %**) — año/cosecha de suscripción (efecto ciclo/tarifa).
  3. `Cliente_Diverso` (**7,5 %**) — perfil de diversificación del tomador.
  4. `PerteneceSINCO` (**6,7 %**) — presencia verificada en el fichero SINCO.
  5. `FrecuenciaSiniestroSINCO` (**6,0 %**) — frecuencia histórica de siniestros.
  6. `Result_siniestros_SINCO` (**5,9 %**) — resultado/culpabilidad de siniestros previos.
  7. `TiempoMedioSINCO` (**4,5 %**) — antigüedad media registrada en SINCO.
  8. `ValorVehiculoMercado` (**3,7 %**) — valor de mercado del vehículo.
  9. `SINCOTotalVehiculos` (**3,6 %**) — número de vehículos en historial SINCO.
  10. `ScoreCanal` (**3,6 %**) — calidad/riesgo del canal de adquisición.
- **Guion oral (35 s):** *"Para una aseguradora regulada no basta una caja negra: las 3 familias de boosting coinciden en que el historial inter-aseguradoras SINCO (frecuencia, resultado y antigüedad de siniestros), el año de póliza, el perfil de cliente y el valor del vehículo concentran el poder predictivo."*

---

### Slide 9 — Comparativa Global de Evolución (De 406k € a 1,31M € — y el Secreto de Solly 2026)
- **Escalera visual de progreso (muy potente para una slide):**
  1. **Sin ML (Aceptar todos):** `406.006 €` (`11,0 %` máx., `1,00×`)
  2. **Modelos Clásicos (LogReg / RF):** `526.701 €` – `870.485 €` (`14–24 %` máx.)
  3. **Soriano et al. (2024) XGB ES:** `1.232.663 €` (`33,5 %` máx., `3,04×`, Test AUC `0.7200`)
  4. **Nuestro Table 1 — BalBag HGB ($\le 8\%$):** `1.278.552 €` (`34,8 %` máx., `3,15×`, Test AUC `0.7315`)
  5. **Nuestro Table 2 — Top-4 OOF Stacking ($\le 8\%$):** **`1.313.066 €`** (**`35,7 %`** máx., **`3,23×`**, Test AUC **`0.7332`**, **`+80.403 €`** vs. Soriano)
  6. **¿Por qué Solly et al. (2026) llega a `1.459.411 €` (`40 %`)?**
     - Hallazgo clave al auditar su paper: Solly no entrena sobre `AAP <= 0` (`19,2 %`), sino que **redefine el target binario directamente sobre el 8 % de pérdidas extremas (`AAP <= -1.708 €`)** usando todas las features. Eso evita "gastar" capacidad de exclusión en pérdidas leves de `-10 €` y apunta directo a la cola pesada.
- **Guion oral (45 s):** *"Esta escalera resume todo el recorrido: multiplicamos por 3,23 el beneficio base y superamos en más de 80.000 € a Soriano 2024 manteniendo exactamente su mismo target y las 20 variables. Además, al analizar el paper de Solly 2026 descubrimos por qué ellos llegan a 1,46M €: redefinen la etiqueta de entrenamiento al 8 % de siniestros extremos por debajo de -1.708 €, lo que abre una línea natural de trabajo futuro."*

---

### Slide 10 — Recomendación de Despliegue y Conclusiones
- **Bullets para la slide:**
  - **En producción rápida (baja latencia / mantenimiento simple):** **LightGBM 5-Fold CV+ES ($\le 8\%$)** (`1.309.250 €`, AUC `0.7325`, `16,3 s` de reentrenamiento total) o **CatBoost 5-Fold CV+ES** (`1.303.951 €`, mínima varianza entre folds `±0.0053`).
  - **Máximo retorno financiero:** **Top-4 OOF Stacking ($\le 8\%$)** → **`1.313.066 €`** y **Test AUC `0.7332`**.
  - **3 conclusiones clave:**
    1. **Calidad de datos > complejidad ciega:** eliminar leakage post-póliza + Union Feature Selection (`20` vars) acelera 10–30× y supera el AUC publicado.
    2. **Alinear el corte con el negocio paga más que cambiar de modelo:** optimizar el umbral $\le 8\%$ aporta `+49k €` a `+194k €` adicionales.
    3. **Model Optimization selectiva funciona:** `RandomizedSearch + 5-Fold CV + Early Stopping + OOF Stacking` mejora a los 4 líderes de Table 1 y reduce el riesgo de sobreajuste del umbral.
- **Guion oral (35 s):** *"En resumen: si el equipo busca simplicidad, LightGBM o CatBoost con 5-fold CV+ES ya superan los 1,30 millones en segundos; si busca exprimir el máximo retorno, el Stacking OOF llega a 1,313 millones. La gran lección es que combinar optimización rigurosa con umbrales alineados al negocio multiplica por más de 3 el beneficio real."*

---

### Slide 11 — Cierre, Repositorio Reproducible y Preguntas
- **Bullets:**
  - Código SOLID 100 % reproducible, tests `pytest` offline y paper LaTeX de 3 páginas:  
    `https://github.com/b0rxx/muceim-statistical-work` (`02c/customer-classification/`)
  - Referencias: Soriano-Gonzalez et al. (2024, *Information* 15(9):546) · Solly et al. (2026, *Risks* 14(4):91).
  - *"Muchas gracias. ¿Alguna pregunta?"*

---

## 3. Banco de Preguntas Difíciles del Profesor (Q&A Preparado)

1. **P: ¿Cómo garantizáis que no hay *data leakage* al hacer 5-Fold CV, selección de variables y optimización del umbral?**
   - **R:** *"Tres barreras estrictas: (1) borramos las 5 columnas post-póliza antes de todo; (2) el 30 % de test (`15.486` pólizas) nunca se toca ni en la selección de variables, ni en el RandomizedSearch, ni en el Early Stopping, ni en el cálculo del umbral del 8 %; (3) incluso el meta-modelo de Stacking usa predicciones Out-of-Fold anidadas para evitar sobreajustar los pesos del ensemble."*
2. **P: ¿Por qué en Table 2 el `OOF AUC` (~`0.727`) es ligeramente menor que el `Val AUC` de Table 1 (`0.746`) pero el `Test AUC` sube (`0.7332`)?**
   - **R:** *"Excelente observación: el `Val AUC` de Table 1 se medía sobre una única partición pequeña de 3.614 filas que por azar era algo más fácil y además se usaba para detener el Early Stopping (ligero sesgo optimista). El `OOF AUC` evalúa las 36.132 pólizas completas de desarrollo en 5 folds distintos — es una estimación mucho más honesta y por eso generaliza mejor al test set (`0.7332`)."*
3. **P: ¿Por qué en el Stacking el peso de XGBoost sale pequeño (`-0.09`) si individualmente gana `1.309.564 €`?**
   - **R:** *"Porque las predicciones de XGBoost, LightGBM y CatBoost están muy correlacionadas (colinealidad entre GBDTs). La regresión logística regularizada reparte el peso principal entre los tres modelos con mayor diversidad complementaria: CatBoost (`0.33`, árboles simétricos), LightGBM (`0.30`, crecimiento leaf-wise) y Balanced Bagging HGB (`0.28`, submuestreo balanceado)."*
4. **P: ¿Qué pasa si la aseguradora decide rechazar el 12 % o 15 % de clientes en vez del 8 %?**
   - **R:** *"En nuestra gráfica `fig2_omission_profit_curve.png` se ve que el beneficio sigue subiendo hasta ~14–16 %, pero con rendimientos decrecientes y a costa de perder cuota de mercado. Por eso Solly et al. (2026) fijan el 8 % como compromiso operativo entre rentabilidad y crecimiento comercial."*
5. **P: ¿Por qué aplicar PCA solo al bloque `INE_*` y no a todo el dataset?**
   - **R:** *"En datos tabulares con árboles de gradiente, un PCA global mezcla y destruye los cortes limpios de variables clave como `id55` o `SINCO`; en cambio, aplicarlo solo a las 57 columnas censales `INE_*` (altamente colineales) condensa el `83,3 %` de su varianza en `k=5` componentes y, combinado con 5-Fold CV + ES + $\le 8\%$, eleva XGBoost a `1.322.317 €`."*

---

## 4. Prompt Listo para Generar las Diapositivas Automáticamente (Gamma / Canva / PowerPoint Copilot)

Si quieres pegar esto en **Gamma.app**, **Canva Magic Design** o **PowerPoint**:

> Crea una presentación académica limpia y ejecutiva de **11 diapositivas** (estilo corporativo azul marino `#1F4E79`, verde acento `#2E7D32`, fondo blanco, tipografía sans-serif moderna, sin texto excesivo) titulada *"Balancing Risk & Profit in Auto Insurance: Multi-Model Classification & Selective k-Fold Model Optimization"* para un máster en Ingeniería (MUCEIM · UPV). Usa exactamente las 11 diapositivas, tablas, cifras reales y marcadores de figuras (`fig1_profit_and_roc.png`, `fig2_omission_profit_curve.png`, `fig3_model_optimization.png`) del contenido siguiente: *(pegar la Sección 2 completa)*.
