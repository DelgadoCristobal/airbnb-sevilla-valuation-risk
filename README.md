# Tasador Inteligente y Riesgo de Valoración — Airbnb Sevilla

Plataforma de valoración inmobiliaria turística en Sevilla diseñada bajo criterios de **Validación y Gobierno de Modelos (*Model Risk Management*)**: validación cruzada anidada agrupada por anfitrión (`GroupKFold` en `host_id`), cruce geoespacial real con el INE (`CUSEC`), NLP multilingüe (`mBERT`) con *shrinkage* bayesiano, intervalos calibrados mediante **Mondrian Conformal Prediction** (comparado frente a *Split*, *CQR* y la regla heredada `±15%`), explicabilidad **SHAP** global/local y detección estadística de *mispricing*.

> **Origen y evolución del proyecto:** Este repositorio parte de un trabajo académico realizado durante la carrera. Tras revisarlo posteriormente con criterio técnico, me propuse auditarlo en profundidad, corregir varios errores estructurales detectados (fuga de datos por anfitrión, cruce incompleto con el INE sustituido por constantes manuales, vecinos KNN desalineados, ausencia de validación y banda fija `±15%` sin calibrar) y reconstruirlo con una arquitectura modular, tests automatizados y foco en validación y riesgo de modelos.

Documentación completa de auditoría: [reports/model_card.md](reports/model_card.md) · **Demo en vivo:** https://airbnb-sevilla-valuation-risk.streamlit.app/

---

## 1. Arquitectura del proyecto

```text
airbnb-sevilla-valuation-risk/
├── app.py                     # Interfaz Streamlit (4 pestañas: solo carga models/tasador.joblib y reportes)
├── utils.py                   # Gráficas Plotly, SHAP/cobertura visual y benchmark Pandas vs. Dask (Parquet)
├── pyproject.toml             # Dependencias core, grupo opcional [nlp] y configuración pytest
├── src/
│   ├── config.py              # Constantes de alcance, landmarks, splits y grupos de ablación
│   ├── data_prep.py           # ETL desde crudos, join espacial CUSEC con INE y salida Parquet
│   ├── features.py            # Ingeniería determinista, indicadores de ausencia, ColumnWeighter, GroupMedianRegressor
│   ├── nlp.py                 # Script batch con nlptown/bert-base-multilingual-uncased-sentiment
│   ├── evaluate.py            # Métricas (MAE, RMSE, MAPE, MdAPE, R², P90/P95), splits agrupados y segmentos
│   ├── train.py               # Harness de validación anidada (7 modelos), experimentos E1–E4 y ablación
│   ├── uncertainty.py         # Benchmark de intervalos (±15%, Split, Mondrian, CQR) y auditorías U1–U4
│   ├── production.py          # Entrenamiento en proper-train (75% hosts) + calibración (25% hosts) -> tasador.joblib
│   ├── serving.py             # Contrato de lectura/inferencia, comparables alineados y avisos de cobertura
│   ├── explain.py             # Explicabilidad global y local con SHAP TreeExplainer
│   └── report.py              # Generador automático de reports/model_card.md desde JSON
├── reports/
│   ├── model_card.md          # Model Card completa generada automáticamente
│   ├── evaluation/results.json
│   └── uncertainty/results.json
├── tests/                     # 6 suites pytest (features, evaluation, uncertainty, serving, governance, AppTest)
└── models/
    └── tasador.joblib         # Artefacto único de producción (v2.0.0)
```

---

## 2. Decisiones metodológicas clave y control de fugas

- **Cruce geoespacial real INE (`CUSEC`):** unión espacial (`EPSG:25830`) entre InsideAirbnb y las 521 secciones censales de Sevilla capital (`41091`), logrando **100.0% de cruce directo** sobre **7.581** viviendas (**368** valores únicos de renta neta media por hogar, 2023).
- **Control de fuga por anfitrión (`host_id`):** el **75.0%** de los anuncios en alcance (`5.617 / 7.494` viviendas hasta `1.000 €/noche`) pertenecen a anfitriones multi-propiedad (hasta `196` anuncios en un mismo `host_id`). Evaluamos con `GroupKFold(5)` externo y `GroupKFold(3)` interno sobre `host_id` (**0 anfitriones compartidos** entre train y test).
- **Por qué el MAE honesto es distinto al holdout aleatorio previo:** el antiguo holdout aleatorio 80/20 daba `42.36 €` con menos variables porque compartía anfitriones entre train y test y reentrenaba sobre el 100% de train. El experimento **E1** demuestra que mezclar anfitriones entre train y test sesga el error a la baja en **`-5.88 €`** (`36.81 €` aleatorio vs. `42.69 €` agrupado por `host_id`, con `479–495` anfitriones filtrados por pliegue).
- **Mediana condicional vs. media:** la transformación `log1p(price)` invertida con `expm1` estima la **mediana condicional** en euros (no la media) y así se etiqueta en la aplicación y en `metadata.point_estimate_kind`.
- **Calibración honesta en producción:** el modelo servido en `models/tasador.joblib` se entrena exclusivamente sobre el **75% de anfitriones** (`5.545` filas *proper-train*) y se calibra sobre el **25% restante** (`1.949` filas *calibration*), sin reentrenar posteriormente sobre el 100%.

---

## 3. Escalera de modelos (Out-of-Fold `GroupKFold(5)` en `host_id`)

| Modelo | MAE (€) | RMSE (€) | MdAPE (%) | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| `GlobalMedian` | 65.05 ± 4.99 | 110.28 ± 7.93 | 33.10 ± 2.38 | -0.061 ± 0.031 |
| `GroupMedian` (distrito × tipo) | 60.98 ± 5.72 | 112.93 ± 10.24 | 30.27 ± 2.71 | -0.127 ± 0.241 |
| `KNN_Inherited_Replica` (`k=7`, lineal, peso ×2) | 52.11 ± 1.89 | 90.70 ± 8.11 | 26.45 ± 0.99 | 0.277 ± 0.112 |
| `KNN_Log_Tuned` (`k=25`, `distance`) | 47.16 ± 2.58 | 87.45 ± 8.74 | 23.48 ± 0.98 | 0.328 ± 0.107 |
| `Ridge_Log` (`alpha=1.0`) | 43.82 ± 3.51 | 84.21 ± 10.53 | 21.66 ± 0.91 | 0.376 ± 0.126 |
| `RandomForest_Log` | 43.27 ± 4.01 | 83.59 ± 10.87 | 20.93 ± 1.66 | 0.384 ± 0.129 |
| **`HistGBDT_Log` (Campeón)** | **42.69 ± 4.00** | **82.60 ± 9.82** | **20.64 ± 2.34** | **0.400 ± 0.114** |

---

## 4. Experimentos controlados (E1–E4) y *Ablation Study*

- **E1 (Fuga por `host_id`):** aleatorio `36.81 €` vs. agrupado `42.69 €` (**delta `-5.88 €`**).
- **E2 (Causalidad inversa — `availability_365`, `reviews_per_month`):** añadir resultados de demanda bajaría artificialmente el MAE en **`-1.13 €`**; permanecen excluidas.
- **E3 (Sin recorte de cola `>1.000 €`, `7.581` filas hasta `10.000 €`):** MAE sube a **`103.26 ± 40.08 €`** y RMSE a **`633.55 ± 264.04 €`** (`R² = 0.013`).
- **E4 (Peso `×2.0` en `superhost` sobre KNN `k=7`):** factor `0.0` (`47.77 €`, `61.2%` vecinos igual flag) → factor `2.0` (**`49.51 €`**, **`99.5%`** vecinos con el mismo flag; actúa como filtro duro y empeora el error).
- **Estrés espacial (`GroupKFold(5)` por micro-barrio):** MAE = **`40.39 ± 1.49 €`** (`MdAPE = 18.84%`).

| Variante de ablación (`HistGBDT_Log`) | MAE (€) | $\Delta$ MAE vs. core (€) | MdAPE (%) |
| :--- | :---: | :---: | :---: |
| `core_only` | 44.77 ± 3.71 | — | 21.59% |
| `core_plus_ine` (+ `renta_media_ine`) | 44.74 ± 3.82 | `-0.03 ± 0.14` | 21.38% |
| `core_plus_reviews` (+ conteo y estrellas) | 42.79 ± 4.00 | `-1.98 ± 0.52` | 20.73% |
| `core_plus_reviews_plus_sentiment` (+ `mBERT`) | 42.70 ± 3.76 | `-2.06 ± 0.60` | 20.41% |
| `full_model` | **42.69 ± 4.00** | **`-2.08 ± 0.61`** | 20.64% |

---

## 5. Incertidumbre conformal, *Mispricing* y SHAP (U1–U4)

| Método | Cobertura 80% (Gap) | Cobertura 90% (Gap) | Anchura media 90% | Spread quintiles 90% |
| :--- | :---: | :---: | :---: | :---: |
| `inherited_pm15` (`±15%` original) | 37.55% (-42.45 pp) | 37.55% (-52.45 pp) | 41.62 € | 7.68 pp |
| `split_conformal` | 80.93% (+0.93 pp) | 90.15% (+0.15 pp) | 174.12 € | 3.39 pp |
| **`mondrian_conformal` (Elegido)** | **81.24% (+1.24 pp)** | **91.05% (+1.05 pp)** | **187.85 €** | **2.39 pp** |
| `cqr` (*Conformalized Quantile Regression*) | 81.29% (+1.29 pp) | 90.57% (+0.57 pp) | 192.45 € | 4.61 pp |

- **U3 (Auditoría `±15%`):** solo cubría el **37.55%**; alcanzar 80% y 90% con una banda porcentual fija requeriría **±41.0%** y **±57.3%**.
- **U4 (Calibración aleatoria vs. `host_id`):** mezclar anfitriones en calibración (`426–457` hosts compartidos) hunde la cobertura al 90% en **`-5.42 pp`** (Split) y **`-4.94 pp`** (Mondrian).
- **Explicabilidad y avisos en producción:** SHAP local/global (`TreeExplainer`), **8 comparables** ilustrativos sobre el índice `proper-train` (`RangeIndex` validado) y **alertas automáticas en runtime** cuando la consulta cae en segmentos con déficit de cobertura (`Shared room`, `Private room`, `Palmera - Bellavista`, `Sur`, `Cerro - Amate`).

---

## 6. Reproducibilidad y ejecución local

```powershell
# 1. Instalar entorno (añadir --extra nlp si se desea re-ejecutar mBERT)
uv sync

# 2. Preparar datos crudos -> data/processed/
.\.venv\Scripts\python.exe -m src.data_prep

# 3. Validación anidada, experimentos E1-E4 y ablación -> reports/evaluation/results.json
.\.venv\Scripts\python.exe -u -m src.train

# 4. Comparativa de incertidumbre U1-U4 -> reports/uncertainty/results.json
.\.venv\Scripts\python.exe -u -m src.uncertainty

# 5. Artefacto único de producción -> models/tasador.joblib
.\.venv\Scripts\python.exe -u -m src.production

# 6. Generar Model Card -> reports/model_card.md
.\.venv\Scripts\python.exe -m src.report

# 7. Suite completa de tests (22 tests)
.\.venv\Scripts\pytest.exe -v

# 8. Lanzar aplicación Streamlit
.\.venv\Scripts\streamlit.exe run app.py
```
