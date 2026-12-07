"""Streamlit web application for Seville Airbnb valuation and model risk analytics."""

import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import utils as ut
from src.config import ARTIFACT_PATH, DATA_DIR, MAX_PRICE_SCOPE, PROCESSED_DIR, REPORTS_DIR
from src.explain import explain_single_prediction
from src.features import engineer_features
from src.serving import available_levels, estimate, load_artifact, nearest_listings, reliability_warnings
from src.uncertainty import assess_mispricing

st.set_page_config(
    page_title="Tasador Airbnb Sevilla | Riesgo y Valoración",
    layout="wide",
)

ROOM_TYPE_LABELS: dict[str, str] = {
    "Piso / casa completa": "Entire home/apt",
    "Habitación privada": "Private room",
    "Habitación compartida": "Shared room",
    "Habitación de hotel": "Hotel room",
}

REVIEWS_RANGE_MAP: dict[str, int] = {
    "Ninguna (Nuevo)": 0,
    "1 a 10 reseñas": 5,
    "11 a 50 reseñas": 30,
    "51 a 150 reseñas": 100,
    "151 a 300 reseñas": 225,
    "Más de 300 reseñas": 400,
}


@st.cache_resource
def load_production_artifact() -> dict[str, Any]:
    """Load validated single serving artifact once per process."""
    return load_artifact(ARTIFACT_PATH)


@st.cache_data
def load_explorer_data(sentiment_prior: float) -> pd.DataFrame:
    """Load clean parquet listings enriched for the Market Explorer tab."""
    df_raw = pd.read_parquet(PROCESSED_DIR / "listings_clean.parquet")
    df_scope = df_raw[df_raw["price"] <= MAX_PRICE_SCOPE].copy().reset_index(drop=True)
    return engineer_features(df_scope, sentiment_prior_mean=sentiment_prior)


@st.cache_data
def load_governance_reports() -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load evaluation JSON, uncertainty JSON, and generated model card markdown."""
    eval_rep = json.loads(
        (REPORTS_DIR / "evaluation" / "results.json").read_text(encoding="utf-8")
    )
    unc_rep = json.loads(
        (REPORTS_DIR / "uncertainty" / "results.json").read_text(encoding="utf-8")
    )
    mc_path = REPORTS_DIR / "model_card.md"
    model_card_md = mc_path.read_text(encoding="utf-8") if mc_path.exists() else ""
    return eval_rep, unc_rep, model_card_md


try:
    ARTIFACT = load_production_artifact()
    META = ARTIFACT["metadata"]
    df_market = load_explorer_data(float(META["sentiment_prior_mean"]))
    eval_report, unc_report, model_card_text = load_governance_reports()
except (FileNotFoundError, ValueError) as exc:
    st.error(
        "Faltan artefactos procesados o reportes de validación. Ejecuta en orden: "
        "`python -m src.data_prep`, `python -m src.train`, `python -m src.uncertainty`, "
        "`python -m src.production` y `python -m src.report`.\n\n"
        f"Detalle: {exc}"
    )
    st.stop()

DOMAIN = META["input_domain"]
NUMERIC_DOMAIN = DOMAIN["numeric"]
BARRIOS_REF = ARTIFACT["barrios_reference"]
LEVELS = available_levels(ARTIFACT)

st.title("Tasador Inteligente y Riesgo de Valoración — Airbnb Sevilla")
st.caption(
    f"Modelo campeón: **{META['champion_model']}** (mediana condicional en EUR) · "
    f"Intervalo: **{META['interval_method']}** · "
    f"Validación `GroupKFold` en `host_id` · Entrenado el {META['trained_at'][:10]}"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Tasador y Mispricing",
        "Explorador de Mercado",
        "Riesgo del Modelo",
        "Análisis Territorial (R) y Big Data",
    ]
)

# =============================================================================
# TAB 1: VALUATION, CALIBRATED CONFORMAL BAND, WARNINGS, MISPRICING, SHAP & 8 COMPARABLES
# =============================================================================
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("Ubicación y características")
        barrios_list = sorted(BARRIOS_REF.keys())
        selected_barrio = st.selectbox("Barrio de Sevilla", barrios_list)

        room_label = st.selectbox("Tipo de alojamiento", list(ROOM_TYPE_LABELS.keys()))
        room_type_val = ROOM_TYPE_LABELS[room_label]

        ptype_options = list(DOMAIN["property_types"]) + [str(DOMAIN["property_type_other"])]
        property_type_val = st.selectbox("Tipo de propiedad", ptype_options)

        c1, c2, c3, c4 = st.columns(4)
        accommodates = c1.number_input("Huéspedes", min_value=1, max_value=16, value=4)
        bedrooms = c2.number_input("Dormitorios", min_value=0, max_value=10, value=2)
        bathrooms = c3.number_input(
            "Baños", min_value=0.5, max_value=10.0, value=1.0, step=0.5
        )
        minimum_nights = c4.number_input(
            "Noches mín.",
            min_value=1,
            max_value=int(max(30, NUMERIC_DOMAIN["minimum_nights"]["p90"])),
            value=int(max(1, NUMERIC_DOMAIN["minimum_nights"]["p50"])),
        )

        st.subheader("Anfitrión, reputación y cobertura")
        c5, c6, c7 = st.columns(3)
        is_superhost = c5.toggle("Anfitrión Superhost")
        host_listings_count = c6.number_input(
            "Anuncios del anfitrión",
            min_value=1,
            max_value=int(max(50, NUMERIC_DOMAIN["host_listings_count"]["max"])),
            value=int(max(1, NUMERIC_DOMAIN["host_listings_count"]["p50"])),
        )
        reviews_range = c7.selectbox(
            "Volumen de reseñas", list(REVIEWS_RANGE_MAP.keys()), index=2
        )
        n_reviews_val = REVIEWS_RANGE_MAP[reviews_range]

        no_rating = st.checkbox("Sin puntuación de estrellas todavía", value=(n_reviews_val == 0))
        rating_val = st.slider(
            "Puntuación oficial (0 a 5)",
            min_value=1.0,
            max_value=5.0,
            value=round(float(NUMERIC_DOMAIN["review_scores_rating"]["p50"]), 2),
            step=0.05,
            disabled=no_rating,
        )

        default_sent = round(float(META["sentiment_prior_mean"]), 2)
        score_sent = st.slider(
            "Índice de sentimiento NLP (0 a 1)",
            min_value=0.0,
            max_value=1.0,
            value=default_sent,
            disabled=(n_reviews_val == 0),
            help="Sin reseñas, el modelo aplica shrinkage bayesiano hacia la media del mercado.",
        )

    with col_right:
        st.subheader("Comodidades y parámetros de riesgo")
        c8, c9 = st.columns(2)
        has_ac = c8.checkbox("Aire acondicionado", value=True)
        has_pool = c8.checkbox("Piscina")
        has_elevator = c8.checkbox("Ascensor")

        has_parking = c9.checkbox("Parking")
        has_balcony = c9.checkbox("Terraza o balcón")
        has_workspace = c9.checkbox("Zona de trabajo")

        selected_level = st.radio(
            "Nivel nominal del intervalo conformal",
            options=LEVELS,
            format_func=lambda lvl: f"{int(round(lvl * 100))}% (cobertura observada {META['observed_coverage'][f'{lvl:.2f}']*100:.1f}%)",
            index=len(LEVELS) - 1,
            horizontal=True,
        )

        listed_price = st.number_input(
            "Precio publicado / objetivo (€/noche, 0 para omitir auditoría de mispricing)",
            min_value=0.0,
            max_value=float(META["max_price_scope"]),
            value=0.0,
            step=5.0,
        )

        barrio_info = BARRIOS_REF[selected_barrio]
        st.info(
            f"**Contexto territorial ({selected_barrio}):** "
            f"Distrito `{barrio_info['district']}` · "
            f"Renta neta media por hogar (INE): **{barrio_info['renta_media_ine']:,.0f} €** "
            "(aproximación al centroide mediano del barrio)."
        )

    st.divider()

    if st.button("Calcular Tasación y Riesgo", type="primary", width="stretch"):
        raw_sent = np.nan if n_reviews_val == 0 else float(score_sent)
        raw_rating = np.nan if no_rating else float(rating_val)
        input_row = {
            "latitude": float(barrio_info["latitude"]),
            "longitude": float(barrio_info["longitude"]),
            "renta_media_ine": float(barrio_info["renta_media_ine"]),
            "neighbourhood_group_cleansed": str(barrio_info["district"]),
            "room_type": room_type_val,
            "property_type": property_type_val,
            "accommodates": int(accommodates),
            "bedrooms": int(bedrooms),
            "bathrooms_num": float(bathrooms),
            "minimum_nights": int(minimum_nights),
            "host_listings_count": int(host_listings_count),
            "host_is_superhost": "t" if is_superhost else "f",
            "number_of_reviews": int(n_reviews_val),
            "review_scores_rating": raw_rating,
            "score_sentimiento": raw_sent,
            "has_pool": int(has_pool),
            "has_ac": int(has_ac),
            "has_parking": int(has_parking),
            "has_elevator": int(has_elevator),
            "has_balcony": int(has_balcony),
            "has_workspace": int(has_workspace),
        }
        res = estimate(ARTIFACT, pd.DataFrame([input_row]), level=float(selected_level))
        point_median = res["point_median"]
        lvl_pct = int(round(selected_level * 100))

        m1, m2, m3 = st.columns(3)
        m1.metric("Precio mediano estimado", f"{point_median:.2f} € / noche")
        m2.metric(
            f"Banda {META['interval_method']} ({lvl_pct}%)",
            f"{res['lower']:.0f} € – {res['upper']:.0f} €",
        )
        m3.metric(
            "Cobertura empírica medida",
            f"{res['observed_coverage'] * 100:.2f}%",
        )

        warnings_list = reliability_warnings(
            ARTIFACT, input_row, predicted_price=point_median, level=float(selected_level)
        )
        for w in warnings_list:
            st.warning(
                f"Aviso de cobertura condicional en `{w['dimension']}={w['segment']}` "
                f"(n={w['rows']}, {w['label']}): cobertura observada **{w['coverage_mean']*100:.1f}%** "
                f"(déficit de **{w['shortfall_pp']:.1f} pp** frente al {lvl_pct}% nominal)."
            )

        if listed_price > 0:
            est_80 = estimate(ARTIFACT, pd.DataFrame([input_row]), level=0.80)
            mispricing = assess_mispricing(
                listed_price=float(listed_price),
                point_pred=point_median,
                lower_80=est_80["lower"],
                upper_80=est_80["upper"],
                q_80=est_80["q_split_ref"],
            )
            status_labels = {
                "Underpriced": "Infravalorado (Underpriced)",
                "Fairly Priced": "En mercado (Fairly Priced)",
                "Overpriced": "Sobrevalorado (Overpriced)",
            }
            msg = (
                f"**Diagnóstico de Mispricing (vs. banda 80% {est_80['lower']:.0f} €–{est_80['upper']:.0f} €):** "
                f"{status_labels[mispricing['status']]} · "
                f"Desviación vs. mediana estimada: **{mispricing['mispricing_pct']:+.1f}%** · "
                f"Z-score log: **{mispricing['conformal_z_log']:+.2f}**"
            )
            if mispricing["status"] == "Underpriced":
                st.success(msg)
            elif mispricing["status"] == "Overpriced":
                st.warning(msg)
            else:
                st.info(msg)

        st.divider()
        exp_col, comp_col = st.columns([1, 1], gap="large")

        with exp_col:
            st.subheader("Explicabilidad local (SHAP)")
            local_exp = explain_single_prediction(ARTIFACT, res["feat_df"], top_k=10)
            st.plotly_chart(ut.plot_local_shap(local_exp), width="stretch")

        with comp_col:
            st.subheader("8 Comparables ilustrativos (proper-train)")
            st.caption(
                "Contexto de mercado sobre el índice de entrenamiento; la estimación puntual "
                "proviene del modelo campeón y no de estas filas."
            )
            comp_res = nearest_listings(ARTIFACT, res["feat_df"], k=8)
            display_cols = [
                "neighbourhood_cleansed",
                "room_type",
                "price",
                "accommodates",
                "bedrooms",
                "bathrooms_num",
                "renta_media_ine",
                "distance",
            ]
            st.dataframe(
                comp_res["frame"][display_cols].rename(
                    columns={
                        "neighbourhood_cleansed": "Barrio",
                        "room_type": "Tipo",
                        "price": "Precio (€)",
                        "accommodates": "Huésp.",
                        "bedrooms": "Hab.",
                        "bathrooms_num": "Baños",
                        "renta_media_ine": "Renta INE (€)",
                        "distance": "Distancia",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

# =============================================================================
# TAB 2: INTERACTIVE MARKET EXPLORER
# =============================================================================
with tab2:
    st.header("Explorador interactivo del mercado sevillano")
    st.markdown(
        f"Base limpia de **{len(df_market):,} alojamientos** hasta {MAX_PRICE_SCOPE:.0f} €/noche "
        "con cruce espacial INE por sección censal (`CUSEC`)."
    )

    with st.expander("Filtros de búsqueda", expanded=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            districts = sorted(
                df_market["neighbourhood_group_cleansed"].dropna().unique()
            )
            selected_district = st.selectbox("Distrito", ["Todos los distritos"] + districts)
            price_range = st.slider("Presupuesto por noche (€)", 0, int(MAX_PRICE_SCOPE), (30, 180))
        with f2:
            min_guests = st.number_input("Huéspedes mínimos", min_value=1, max_value=16, value=2)
            min_beds = st.number_input("Dormitorios mínimos", min_value=0, max_value=10, value=1)
        with f3:
            min_baths = st.number_input(
                "Baños mínimos", min_value=0.5, max_value=10.0, value=1.0, step=0.5
            )
            selected_amenities = st.multiselect(
                "Comodidades imprescindibles",
                ["Aire acondicionado", "Piscina", "Parking", "Ascensor"],
            )

    df_filtered = df_market.copy()
    if selected_district != "Todos los distritos":
        df_filtered = df_filtered[
            df_filtered["neighbourhood_group_cleansed"] == selected_district
        ]

    df_filtered = df_filtered[
        (df_filtered["price"].between(price_range[0], price_range[1]))
        & (df_filtered["accommodates"] >= min_guests)
        & (df_filtered["bedrooms"] >= min_beds)
        & (df_filtered["bathrooms_num"] >= min_baths)
    ]

    amenity_col_map = {
        "Aire acondicionado": "has_ac",
        "Piscina": "has_pool",
        "Parking": "has_parking",
        "Ascensor": "has_elevator",
    }
    for label in selected_amenities:
        df_filtered = df_filtered[df_filtered[amenity_col_map[label]] == 1]

    st.divider()
    if not df_filtered.empty:
        st.success(f"Se han encontrado **{len(df_filtered):,} alojamientos** que cumplen los filtros.")
        st.plotly_chart(ut.build_market_map(df_filtered), width="stretch")

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(ut.plot_avg_price_by_district(df_filtered), width="stretch")
        with g2:
            st.plotly_chart(ut.plot_price_distribution(df_filtered), width="stretch")

        g3, g4 = st.columns(2)
        with g3:
            st.plotly_chart(ut.plot_supply_by_district(df_filtered), width="stretch")
        with g4:
            st.plotly_chart(ut.plot_bedrooms_distribution(df_filtered), width="stretch")

        g5, g6 = st.columns(2)
        with g5:
            st.plotly_chart(ut.plot_top_affordable_neighbourhoods(df_filtered), width="stretch")
        with g6:
            st.plotly_chart(ut.plot_capacity_vs_price(df_filtered), width="stretch")
    else:
        st.warning("No hay alojamientos con esos filtros exactos. Amplía el presupuesto o relaja requisitos.")

# =============================================================================
# TAB 3: MODEL RISK, NESTED GROUPKFOLD LADDER, E1-E4, UNCERTAINTY & MODEL CARD
# =============================================================================
with tab3:
    st.header("Riesgo del Modelo, Validación Anidada y Gobierno")
    u = eval_report["universe"]
    st.caption(
        f"Universo: **{u['universe_rows']:,}** viviendas (≤ {u['max_price_scope']:.0f} €) · "
        f"**{u['distinct_hosts']:,}** anfitriones · **{u['multi_host_rows']:,}** filas multi-propiedad · "
        f"Protocolo: `{eval_report['protocol']['outer_cv']}`."
    )

    st.subheader("1. Escalera de modelos (Out-of-Fold: media ± desv. típica)")
    st.info(eval_report["headline_comparison"])
    ladder_rows = []
    for mname, mblock in eval_report["ladder"].items():
        m = mblock["metrics"]
        ladder_rows.append(
            {
                "Modelo": f"{mname} (Campeón)" if mname == eval_report["champion_model"] else mname,
                "MAE (€)": f"{m['mae']['mean']:.2f} ± {m['mae']['std']:.2f}",
                "RMSE (€)": f"{m['rmse']['mean']:.2f} ± {m['rmse']['std']:.2f}",
                "MdAPE (%)": f"{m['mdape']['mean']:.2f} ± {m['mdape']['std']:.2f}",
                "R²": f"{m['r2']['mean']:.3f} ± {m['r2']['std']:.3f}",
            }
        )
    st.dataframe(pd.DataFrame(ladder_rows), width="stretch", hide_index=True)

    col_ab, col_exp = st.columns([1, 1], gap="large")
    with col_ab:
        st.subheader("2. Ablation Study (INE, reseñas y sentimiento mBERT)")
        ab_rows = []
        for vname, vblock in eval_report["ablation"].items():
            vm = vblock["metrics"]
            vd = vblock["delta_vs_core"]
            ab_rows.append(
                {
                    "Variante": vname,
                    "MAE (€)": f"{vm['mae']['mean']:.2f} ± {vm['mae']['std']:.2f}",
                    "Δ MAE (€)": f"{vd['mae']['mean']:+.2f} ± {vd['mae']['std']:.2f}",
                    "MdAPE (%)": f"{vm['mdape']['mean']:.2f}%",
                }
            )
        st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)

    with col_exp:
        st.subheader("3. Experimentos controlados (E1–E4)")
        ex = eval_report["experiments"]
        e1 = ex["E1_shuffled_vs_grouped"]
        e2 = ex["E2_demand_outcomes"]
        e3 = ex["E3_no_trim"]
        e4 = ex["E4_superhost_weight"]["factors"]
        exp_table = [
            {
                "Experimento": "E1: Split aleatorio vs. agrupado host_id",
                "Resultado": f"Delta MAE = {e1['delta_mae_shuffled_minus_grouped']:+.2f} € (anfitriones filtrados: {e1['shared_hosts_per_fold_shuffled']})",
            },
            {
                "Experimento": "E2: Añadir variables de demanda (causalidad inversa)",
                "Resultado": f"MAE = {e2['metrics']['mae']['mean']:.2f} € (delta {e2['delta_vs_champion']['mae_delta']['mean']:+.2f} €) — excluidas",
            },
            {
                "Experimento": f"E3: Sin recorte de cola ({e3['rows']:,} filas hasta {e3['max_price_eur']:.0f} €)",
                "Resultado": f"MAE = {e3['metrics']['mae']['mean']:.2f} ± {e3['metrics']['mae']['std']:.2f} € · RMSE = {e3['metrics']['rmse']['mean']:.2f} €",
            },
            {
                "Experimento": "E4: Peso ×2 Superhost en KNN (k=7)",
                "Resultado": "; ".join(
                    f"w={r['factor']:.0f}: MAE {r['metrics']['mae']['mean']:.2f}€ ({r['same_flag_share_mean_pct']:.1f}% igual flag)"
                    for r in e4
                ),
            },
            {
                "Experimento": "Estrés espacial (GroupKFold por micro-barrio)",
                "Resultado": f"MAE = {ex['spatial_stress']['metrics']['mae']['mean']:.2f} ± {ex['spatial_stress']['metrics']['mae']['std']:.2f} €",
            },
        ]
        st.dataframe(pd.DataFrame(exp_table), width="stretch", hide_index=True)

    st.subheader("4. Comparativa de métodos de intervalo y auditoría U3/U4")
    c_cov_tbl, c_cov_fig = st.columns([1.2, 1], gap="large")
    with c_cov_tbl:
        meth_rows = []
        for mname, mblock in unc_report["methods"].items():
            c80 = mblock["0.80"]["marginal"]
            c90 = mblock["0.90"]["marginal"]
            meth_rows.append(
                {
                    "Método": f"{mname} (Elegido)" if mname == unc_report["chosen_method"] else mname,
                    "Cob. 80%": f"{c80['coverage']['mean']*100:.2f}% ({c80['gap_pp']:+.2f} pp)",
                    "Cob. 90%": f"{c90['coverage']['mean']*100:.2f}% ({c90['gap_pp']:+.2f} pp)",
                    "Anchura 90% (€)": round(c90["mean_width_eur"]["mean"], 2),
                    "Spread quintiles 90%": f"{mblock['0.90']['predicted_quintile_spread_pp']:.2f} pp",
                }
            )
        st.dataframe(pd.DataFrame(meth_rows), width="stretch", hide_index=True)
        u3 = unc_report["U3_inherited_band_audit"]
        u4 = unc_report["U4_exchangeability_host_split"]
        st.caption(
            f"**U3 (Auditoría regla heredada):** cubre **{u3['inherited_pm15_80_coverage']*100:.2f}%** "
            f"(para 80%/90% simétrico harían falta ±{u3['symmetric_pct_needed']['0.80']['pooled_pct']:.1f}% / "
            f"±{u3['symmetric_pct_needed']['0.90']['pooled_pct']:.1f}%). · "
            f"**U4 (Calibración aleatoria vs. host_id):** Split 90% `{u4['comparisons']['split_conformal']['0.90']['random_minus_grouped_pp']:+.2f} pp`, "
            f"Mondrian 90% `{u4['comparisons']['mondrian_conformal']['0.90']['random_minus_grouped_pp']:+.2f} pp`."
        )
    with c_cov_fig:
        st.plotly_chart(ut.plot_interval_coverage(unc_report), width="stretch")

    col_short, col_shap = st.columns([1, 1], gap="large")
    with col_short:
        st.subheader("5. Segmentos con déficit de cobertura (90% nominal)")
        sf_df = pd.DataFrame(META["segment_shortfalls"].get("0.90", []))
        if sf_df.empty:
            st.success("Ningún segmento presenta déficit superior a 5 pp.")
        else:
            sf_df["coverage_pct"] = (sf_df["coverage_mean"] * 100).round(1)
            sf_df["shortfall_pp"] = sf_df["shortfall_pp"].round(1)
            st.dataframe(
                sf_df[["dimension", "segment", "rows", "label", "coverage_pct", "shortfall_pp"]],
                width="stretch",
                hide_index=True,
            )

    with col_shap:
        st.subheader("6. Importancia global SHAP (calibración)")
        st.plotly_chart(ut.plot_global_shap(META["global_shap_top15"], top_n=12), width="stretch")

    if model_card_text:
        with st.expander("Ver Model Card completa (`reports/model_card.md`)", expanded=False):
            st.markdown(model_card_text)

# =============================================================================
# TAB 4: R GALLERY & HONEST PARQUET BIG DATA BENCHMARK
# =============================================================================
with tab4:
    st.header("Análisis Territorial (R) y Benchmark Big Data (Parquet)")
    st.subheader("Visualizaciones estadísticas offline (R + ggplot2)")

    r_paths = ut.get_r_chart_paths(DATA_DIR)
    if r_paths["precios_cajas"].exists():
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(r_paths["precios_cajas"]), width="stretch")
            st.image(str(r_paths["capacidad"]), width="stretch")
            st.image(str(r_paths["ocupacion"]), width="stretch")
        with c2:
            st.image(str(r_paths["precios_barras"]), width="stretch")
            st.image(str(r_paths["renta"]), width="stretch")
            st.image(str(r_paths["nlp"]), width="stretch")
    else:
        st.info("Ejecuta `notebooks/02_graficas.R` para generar las gráficas estáticas de R.")

    st.divider()
    st.subheader("Benchmark de rendimiento sobre Parquet particionado: Pandas vs. Dask")
    calendar_zip = DATA_DIR / "calendar.csv.zip"
    parquet_dir = PROCESSED_DIR / "calendar_parquet"
    if calendar_zip.exists():
        if st.button("Ejecutar Benchmark Pandas vs. Dask (Parquet)", type="primary"):
            with st.spinner("Preparando particiones Parquet y ejecutando benchmark..."):
                ut.ensure_calendar_parquet(calendar_zip, parquet_dir, n_partitions=4)
                res = ut.benchmark_pandas_vs_dask(parquet_dir)

            b1, b2, b3 = st.columns(3)
            b1.metric("Pandas (Parquet)", f"{res['pandas_sec']:.3f} s")
            b2.metric("Dask (Parquet paralelo)", f"{res['dask_sec']:.3f} s")
            b3.metric("Motor más rápido", f"{res['faster_engine']} ({res['speedup']:.2f}x)")

            fig_bench = px.bar(
                x=["Pandas", "Dask"],
                y=[res["pandas_sec"], res["dask_sec"]],
                labels={"x": "Motor", "y": "Segundos (menos es mejor)"},
                title="Tiempo real de lectura + agregación (~3M filas en Parquet)",
                color=["Pandas", "Dask"],
                color_discrete_map={"Pandas": "#3498db", "Dask": "#e67e22"},
            )
            fig_bench.update_layout(showlegend=False)
            st.plotly_chart(fig_bench, width="stretch")
    else:
        st.warning("No se encontró `data/calendar.csv.zip` para ejecutar el benchmark.")
