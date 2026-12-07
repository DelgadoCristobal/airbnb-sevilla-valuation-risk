"""Generate `reports/model_card.md` strictly from persisted JSON and artifact metadata."""

import json
from pathlib import Path
from typing import Any

from src.config import ARTIFACT_PATH, REPORTS_DIR
from src.serving import load_artifact


def generate_model_card(
    artifact_path: Path = ARTIFACT_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> Path:
    """Render `reports/model_card.md` dynamically without any hardcoded metrics."""
    artifact = load_artifact(artifact_path)
    meta = artifact["metadata"]
    eval_rep = json.loads(
        (reports_dir / "evaluation" / "results.json").read_text(encoding="utf-8")
    )
    unc_rep = json.loads(
        (reports_dir / "uncertainty" / "results.json").read_text(encoding="utf-8")
    )

    u = eval_rep["universe"]
    champ = eval_rep["champion_model"]
    chosen_method = unc_rep["chosen_method"]

    lines: list[str] = [
        "# Model Card: Tasador de Alquiler Turístico — Sevilla",
        "",
        f"- **Artefacto:** `models/tasador.joblib` (v{meta['version']})",
        f"- **Entrenado (UTC):** `{meta['trained_at']}` · **Semilla:** `{meta['seed']}`",
        f"- **Entorno:** Python {meta['environment']['python']} · scikit-learn {meta['environment']['scikit_learn']} · pandas {meta['environment']['pandas']}",
        f"- **Estimación puntual:** `{meta['point_estimate_kind']}` (mediana condicional en euros, no media)",
        "",
        "---",
        "",
        "## 1. Uso previsto y exclusiones",
        "",
        "Herramienta de apoyo a la decisión para estimar el **precio mediano indicativo por noche** de un alojamiento en Sevilla capital junto con una banda conformal calibrada y avisos de cobertura condicional.",
        "",
        "### Usos prohibidos",
        "- Tasación hipotecaria, fiscal, aseguradora o legal (modela precios publicados de anuncio, no transacciones ni valor patrimonial).",
        "- Fijación automática de tarifas dinámicas o estacionales (una sola instantánea estática sin calendario futuro).",
        "- Municipios fuera de Sevilla capital (`41091`).",
        f"- Alojamientos fuera del universo modelado (**{u['min_price_eur']:.2f} € – {u['max_price_eur']:.2f} €**).",
        "- Afirmaciones causales (ej. cuánto sube el precio por ser Superhost).",
        "",
        "---",
        "",
        "## 2. Datos, universo y protocolo de validación",
        "",
        "| Concepto | Valor observado |",
        "| :--- | ---: |",
        f"| Filas limpias con precio válido | {u['total_clean_rows']:,} |",
        f"| Excluidas por umbral (`> {u['max_price_scope']:.0f} EUR`) | {u['excluded_tail_rows']:,} |",
        f"| **Universo modelado** | **{u['universe_rows']:,}** |",
        f"| Anfitriones distintos (`host_id`) | {u['distinct_hosts']:,} |",
        f"| Filas de anfitriones multi-propiedad | {u['multi_host_rows']:,} |",
        f"| Máximo de anuncios en un mismo anfitrión | {u['max_listings_per_host']} |",
        f"| Split de producción (`proper-train / calibration`) | {meta['proper_train_rows']:,} / {meta['calibration_rows']:,} (agrupado por `host_id`) |",
        "",
        f"- **Protocolo de evaluación:** `{eval_rep['protocol']['outer_cv']}` con ajuste interno `{eval_rep['protocol']['inner_cv']}` (0 anfitriones compartidos entre train y test en los 5 pliegues). Por qué `host_id`: el {u['multi_host_rows'] / u['universe_rows'] * 100:.1f}% de los pisos pertenecen a anfitriones con múltiples anuncios; un split aleatorio filtra gemelos entre train y test.",
        "",
        "---",
        "",
        "## 3. Escalera de modelos (Out-of-Fold `GroupKFold` en `host_id`)",
        "",
        f"> {eval_rep['headline_comparison']}",
        "",
        "| Modelo | MAE (€) | RMSE (€) | MdAPE (%) | R² |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for mname, mblock in eval_rep["ladder"].items():
        m = mblock["metrics"]
        tag = f"**{mname} (Campeón)**" if mname == champ else mname
        lines.append(
            f"| {tag} | {m['mae']['mean']:.2f} ± {m['mae']['std']:.2f} | "
            f"{m['rmse']['mean']:.2f} ± {m['rmse']['std']:.2f} | "
            f"{m['mdape']['mean']:.2f} ± {m['mdape']['std']:.2f} | "
            f"{m['r2']['mean']:.3f} ± {m['r2']['std']:.3f} |"
        )

    ex = eval_rep["experiments"]
    e1 = ex["E1_shuffled_vs_grouped"]
    e2 = ex["E2_demand_outcomes"]
    e3 = ex["E3_no_trim"]
    sp = ex["spatial_stress"]["metrics"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Experimentos controlados (E1–E4) y estrés espacial",
            "",
            f"- **Estrés espacial (`GroupKFold` por micro-barrio):** MAE = {sp['mae']['mean']:.2f} ± {sp['mae']['std']:.2f} EUR (MdAPE = {sp['mdape']['mean']:.2f}%).",
            f"- **E1 (Split aleatorio vs. agrupado por `host_id`):** MAE agrupado {e1['grouped']['mae']['mean']:.2f} EUR vs. aleatorio {e1['shuffled']['mae']['mean']:.2f} EUR (**delta {e1['delta_mae_shuffled_minus_grouped']:+.2f} EUR**; anfitriones filtrados por pliegue: {e1['shared_hosts_per_fold_shuffled']}).",
            f"- **E2 (Variables de demanda / causalidad inversa `{e2['excluded_cols']}`):** MAE = {e2['metrics']['mae']['mean']:.2f} EUR (delta {e2['delta_vs_champion']['mae_delta']['mean']:+.2f} EUR) — excluidas por causalidad inversa.",
            f"- **E3 (Sin recorte de cola, {e3['rows']:,} filas hasta {e3['max_price_eur']:.0f} EUR):** MAE = {e3['metrics']['mae']['mean']:.2f} ± {e3['metrics']['mae']['std']:.2f} EUR, RMSE = {e3['metrics']['rmse']['mean']:.2f} ± {e3['metrics']['rmse']['std']:.2f} EUR.",
            "- **E4 (Peso ×2 sobre `superhost` en KNN):**",
        ]
    )
    for row in ex["E4_superhost_weight"]["factors"]:
        lines.append(
            f"  - Factor `{row['factor']}`: MAE = {row['metrics']['mae']['mean']:.2f} ± {row['metrics']['mae']['std']:.2f} EUR · vecinos con igual flag Superhost = **{row['same_flag_share_mean_pct']:.1f}%** (indiferente: {row['indifferent_baseline_pct']:.1f}%)."
        )

    lines.extend(
        [
            "",
            "### Ablation Study (INE, reseñas/estrellas y sentimiento `mBERT`)",
            "",
            "| Variante | MAE (€) | Δ MAE vs. core (€) | MdAPE (%) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for vname, vblock in eval_rep["ablation"].items():
        vm = vblock["metrics"]
        vd = vblock["delta_vs_core"]
        lines.append(
            f"| `{vname}` | {vm['mae']['mean']:.2f} ± {vm['mae']['std']:.2f} | "
            f"{vd['mae']['mean']:+.2f} ± {vd['mae']['std']:.2f} | {vm['mdape']['mean']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Cuantificación de incertidumbre (U1–U4)",
            "",
            f"- **Método seleccionado:** `{chosen_method}` — {unc_rep['selection_rationale']}",
            "",
            "| Método | Cobertura 80% (Gap) | Cobertura 90% (Gap) | Anchura media 90% | Spread quintiles 90% |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for mname, mblock in unc_rep["methods"].items():
        c80 = mblock["0.80"]["marginal"]
        c90 = mblock["0.90"]["marginal"]
        lines.append(
            f"| `{mname}` | {c80['coverage']['mean']*100:.2f}% ({c80['gap_pp']:+.2f} pp) | "
            f"{c90['coverage']['mean']*100:.2f}% ({c90['gap_pp']:+.2f} pp) | "
            f"{c90['mean_width_eur']['mean']:.2f} EUR | {mblock['0.90']['predicted_quintile_spread_pp']:.2f} pp |"
        )

    u3 = unc_rep["U3_inherited_band_audit"]
    u4 = unc_rep["U4_exchangeability_host_split"]
    lines.extend(
        [
            "",
            f"- **U3 (Auditoría de la regla heredada ±15%):** cubre solo el **{u3['inherited_pm15_80_coverage']*100:.2f}%** de las viviendas (anchura media {u3['inherited_mean_width_eur']:.2f} EUR). Alcanzar 80% y 90% con una banda porcentual simétrica requeriría **±{u3['symmetric_pct_needed']['0.80']['pooled_pct']:.1f}%** y **±{u3['symmetric_pct_needed']['0.90']['pooled_pct']:.1f}%**.",
            f"- **U4 (Intercambiabilidad en calibración — `host_id` vs. aleatorio):** anfitriones compartidos entre proper-train y calibración = {u4['random_shared_hosts_per_fold']} (aleatorio) vs. {u4['grouped_shared_hosts_per_fold']} (agrupado). Impacto en cobertura: Split 90% `{u4['comparisons']['split_conformal']['0.90']['random_minus_grouped_pp']:+.2f} pp`, Mondrian 90% `{u4['comparisons']['mondrian_conformal']['0.90']['random_minus_grouped_pp']:+.2f} pp`.",
            "",
            "### Segmentos con déficit de cobertura condicional (> 5 pp por debajo del nominal)",
            "",
        ]
    )
    for lvl_str, entries in meta["segment_shortfalls"].items():
        lines.append(f"**Nivel {float(lvl_str)*100:.0f}%:**")
        if not entries:
            lines.append("- Ningún segmento supera 5 pp de déficit.")
        else:
            for e in entries[:8]:
                lines.append(
                    f"- `{e['dimension']}={e['segment']}` (n={e['rows']}, {e['label']}): cobertura {e['coverage_mean']*100:.1f}% (déficit {e['shortfall_pp']:.1f} pp)"
                )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 6. Limitaciones conocidas",
            "",
            "1. **Una sola instantánea estática:** no captura estacionalidad ni tarifas dinámicas por eventos (Semana Santa, Feria).",
            "2. **Precios de anuncio, no transacciones reales:** refleja el precio pedido por el anfitrión, no reservas cerradas ni descuentos.",
            "3. **Desfase temporal del INE:** la renta por sección censal corresponde al ejercicio 2023 respecto a la foto de InsideAirbnb.",
            "4. **Mediana condicional vs. media:** `expm1` de la predicción en log-espacio estima la mediana condicional (infraestima el ingreso medio esperado por asimetría positiva).",
            "5. **Segmentos finos (`Shared room`, `Hotel room`):** tamaño muestral reducido; su cobertura se reporta agrupada (`pooled`) como referencia descriptiva.",
            "6. **Barrio ≠ dirección exacta:** al seleccionar un barrio sin coordenadas exactas, la aplicación usa el centroide mediano del barrio como aproximación.",
            "7. **Proxy de ocupación excluido:** `availability_occupancy_proxy` mezcla reservas con bloqueos manuales del anfitrión y queda fuera del modelo predictivo.",
            "",
        ]
    )

    out_path = reports_dir / "model_card.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated model card at {out_path}")
    return out_path


if __name__ == "__main__":
    generate_model_card()
