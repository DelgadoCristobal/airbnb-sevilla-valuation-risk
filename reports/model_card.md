# Model Card: Tasador de Alquiler Turístico — Sevilla

- **Artefacto:** `models/tasador.joblib` (v2.0.0)
- **Entrenado (UTC):** `2026-12-05T17:28:10.117271+00:00` · **Semilla:** `42`
- **Entorno:** Python 3.12.13 · scikit-learn 1.9.1 · pandas 3.1.2
- **Estimación puntual:** `conditional_median` (mediana condicional en euros, no media)

---

## 1. Uso previsto y exclusiones

Herramienta de apoyo a la decisión para estimar el **precio mediano indicativo por noche** de un alojamiento en Sevilla capital junto con una banda conformal calibrada y avisos de cobertura condicional.

### Usos prohibidos
- Tasación hipotecaria, fiscal, aseguradora o legal (modela precios publicados de anuncio, no transacciones ni valor patrimonial).
- Fijación automática de tarifas dinámicas o estacionales (una sola instantánea estática sin calendario futuro).
- Municipios fuera de Sevilla capital (`41091`).
- Alojamientos fuera del universo modelado (**12.00 € – 1000.00 €**).
- Afirmaciones causales (ej. cuánto sube el precio por ser Superhost).

---

## 2. Datos, universo y protocolo de validación

| Concepto | Valor observado |
| :--- | ---: |
| Filas limpias con precio válido | 7,581 |
| Excluidas por umbral (`> 1000 EUR`) | 87 |
| **Universo modelado** | **7,494** |
| Anfitriones distintos (`host_id`) | 2,800 |
| Filas de anfitriones multi-propiedad | 5,617 |
| Máximo de anuncios en un mismo anfitrión | 196 |
| Split de producción (`proper-train / calibration`) | 5,545 / 1,949 (agrupado por `host_id`) |

- **Protocolo de evaluación:** `GroupKFold(5) on host_id` con ajuste interno `GroupKFold(3) on host_id` (0 anfitriones compartidos entre train y test en los 5 pliegues). Por qué `host_id`: el 75.0% de los pisos pertenecen a anfitriones con múltiples anuncios; un split aleatorio filtra gemelos entre train y test.

---

## 3. Escalera de modelos (Out-of-Fold `GroupKFold` en `host_id`)

> HistGBDT_Log achieves the lowest mean MAE (42.69 ± 4.00 EUR) vs. RandomForest_Log (43.27 EUR); gap of 0.58 EUR is smaller than one fold-level std, so the two are not statistically distinguishable on MAE alone.

| Modelo | MAE (€) | RMSE (€) | MdAPE (%) | R² |
| :--- | :---: | :---: | :---: | :---: |
| GlobalMedian | 65.05 ± 4.99 | 110.28 ± 7.93 | 33.10 ± 2.38 | -0.061 ± 0.031 |
| GroupMedian | 60.98 ± 5.72 | 112.93 ± 10.24 | 30.27 ± 2.71 | -0.127 ± 0.241 |
| KNN_Inherited_Replica | 52.11 ± 1.89 | 90.70 ± 8.11 | 26.45 ± 0.99 | 0.277 ± 0.112 |
| Ridge_Log | 43.82 ± 3.51 | 84.21 ± 10.53 | 21.66 ± 0.91 | 0.376 ± 0.126 |
| KNN_Log_Tuned | 47.16 ± 2.58 | 87.45 ± 8.74 | 23.48 ± 0.98 | 0.328 ± 0.107 |
| RandomForest_Log | 43.27 ± 4.01 | 83.59 ± 10.87 | 20.93 ± 1.66 | 0.384 ± 0.129 |
| **HistGBDT_Log (Campeón)** | 42.69 ± 4.00 | 82.60 ± 9.82 | 20.64 ± 2.34 | 0.400 ± 0.114 |

---

## 4. Experimentos controlados (E1–E4) y estrés espacial

- **Estrés espacial (`GroupKFold` por micro-barrio):** MAE = 40.39 ± 1.49 EUR (MdAPE = 18.84%).
- **E1 (Split aleatorio vs. agrupado por `host_id`):** MAE agrupado 42.69 EUR vs. aleatorio 36.81 EUR (**delta -5.88 EUR**; anfitriones filtrados por pliegue: [495, 494, 479, 483, 494]).
- **E2 (Variables de demanda / causalidad inversa `['availability_365', 'reviews_per_month']`):** MAE = 41.56 EUR (delta -1.13 EUR) — excluidas por causalidad inversa.
- **E3 (Sin recorte de cola, 7,581 filas hasta 10000 EUR):** MAE = 103.26 ± 40.08 EUR, RMSE = 633.55 ± 264.04 EUR.
- **E4 (Peso ×2 sobre `superhost` en KNN):**
  - Factor `0.0`: MAE = 47.77 ± 1.96 EUR · vecinos con igual flag Superhost = **61.2%** (indiferente: 52.3%).
  - Factor `1.0`: MAE = 48.97 ± 1.89 EUR · vecinos con igual flag Superhost = **92.3%** (indiferente: 52.3%).
  - Factor `2.0`: MAE = 49.51 ± 1.57 EUR · vecinos con igual flag Superhost = **99.5%** (indiferente: 52.3%).

### Ablation Study (INE, reseñas/estrellas y sentimiento `mBERT`)

| Variante | MAE (€) | Δ MAE vs. core (€) | MdAPE (%) |
| :--- | :---: | :---: | :---: |
| `core_only` | 44.77 ± 3.71 | +0.00 ± 0.00 | 21.59% |
| `core_plus_ine` | 44.74 ± 3.82 | -0.03 ± 0.14 | 21.38% |
| `core_plus_reviews` | 42.79 ± 4.00 | -1.98 ± 0.52 | 20.73% |
| `core_plus_reviews_plus_sentiment` | 42.70 ± 3.76 | -2.06 ± 0.60 | 20.41% |
| `full_model` | 42.69 ± 4.00 | -2.08 ± 0.61 | 20.64% |

---

## 5. Cuantificación de incertidumbre (U1–U4)

- **Método seleccionado:** `mondrian_conformal` — Selected mondrian_conformal: meets |gap| <= 1.5 pp at both nominal levels with smallest 90% predicted-quintile coverage spread (2.39 pp).

| Método | Cobertura 80% (Gap) | Cobertura 90% (Gap) | Anchura media 90% | Spread quintiles 90% |
| :--- | :---: | :---: | :---: | :---: |
| `inherited_pm15` | 37.55% (-42.45 pp) | 37.55% (-52.45 pp) | 41.62 EUR | 7.68 pp |
| `split_conformal` | 80.93% (+0.93 pp) | 90.15% (+0.15 pp) | 174.12 EUR | 3.39 pp |
| `mondrian_conformal` | 81.24% (+1.24 pp) | 91.05% (+1.05 pp) | 187.85 EUR | 2.39 pp |
| `cqr` | 81.29% (+1.29 pp) | 90.57% (+0.57 pp) | 192.45 EUR | 4.61 pp |

- **U3 (Auditoría de la regla heredada ±15%):** cubre solo el **37.55%** de las viviendas (anchura media 41.62 EUR). Alcanzar 80% y 90% con una banda porcentual simétrica requeriría **±41.0%** y **±57.3%**.
- **U4 (Intercambiabilidad en calibración — `host_id` vs. aleatorio):** anfitriones compartidos entre proper-train y calibración = [426, 428, 438, 457, 454] (aleatorio) vs. [0, 0, 0, 0, 0] (agrupado). Impacto en cobertura: Split 90% `-5.42 pp`, Mondrian 90% `-4.94 pp`.

### Segmentos con déficit de cobertura condicional (> 5 pp por debajo del nominal)

**Nivel 80%:**
- `room_type=Shared room` (n=19, fold_mean): cobertura 0.0% (déficit 80.0 pp)
- `room_type=Private room` (n=1051, fold_mean): cobertura 70.0% (déficit 10.0 pp)
- `district=Palmera - Bellavista` (n=107, fold_mean): cobertura 61.4% (déficit 18.6 pp)
- `district=Cerro - Amate` (n=88, fold_mean): cobertura 71.5% (déficit 8.5 pp)
- `district=Sur` (n=123, fold_mean): cobertura 74.7% (déficit 5.3 pp)

**Nivel 90%:**
- `room_type=Shared room` (n=19, fold_mean): cobertura 0.0% (déficit 90.0 pp)
- `room_type=Hotel room` (n=16, pooled): cobertura 81.2% (déficit 8.8 pp)
- `room_type=Private room` (n=1051, fold_mean): cobertura 81.7% (déficit 8.3 pp)
- `district=Palmera - Bellavista` (n=107, fold_mean): cobertura 77.2% (déficit 12.8 pp)

---

## 6. Limitaciones conocidas

1. **Una sola instantánea estática:** no captura estacionalidad ni tarifas dinámicas por eventos (Semana Santa, Feria).
2. **Precios de anuncio, no transacciones reales:** refleja el precio pedido por el anfitrión, no reservas cerradas ni descuentos.
3. **Desfase temporal del INE:** la renta por sección censal corresponde al ejercicio 2023 respecto a la foto de InsideAirbnb.
4. **Mediana condicional vs. media:** `expm1` de la predicción en log-espacio estima la mediana condicional (infraestima el ingreso medio esperado por asimetría positiva).
5. **Segmentos finos (`Shared room`, `Hotel room`):** tamaño muestral reducido; su cobertura se reporta agrupada (`pooled`) como referencia descriptiva.
6. **Barrio ≠ dirección exacta:** al seleccionar un barrio sin coordenadas exactas, la aplicación usa el centroide mediano del barrio como aproximación.
7. **Proxy de ocupación excluido:** `availability_occupancy_proxy` mezcla reservas con bloqueos manuales del anfitrión y queda fuera del modelo predictivo.
