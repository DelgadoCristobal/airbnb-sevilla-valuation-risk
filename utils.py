"""Visualization helpers, R chart paths, and Parquet Big Data benchmark utilities."""

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_market_map(df: pd.DataFrame) -> go.Figure:
    """Build an interactive geographic scatter map of Seville Airbnb listings."""
    fig = px.scatter_map(
        df,
        lat="latitude",
        lon="longitude",
        color="price",
        size="accommodates",
        hover_name="neighbourhood_cleansed",
        hover_data={
            "price": ":.2f",
            "bedrooms": True,
            "accommodates": True,
            "renta_media_ine": ":,.0f",
            "latitude": False,
            "longitude": False,
        },
        color_continuous_scale=px.colors.sequential.Agsunset,
        zoom=12,
        height=500,
        title="Mapa de alojamientos en Sevilla (precio y capacidad)",
    )
    fig.update_layout(
        map_style="carto-positron",
        margin={"r": 0, "t": 40, "l": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_avg_price_by_district(df: pd.DataFrame) -> go.Figure:
    """Plot average nightly price ranked by administrative district."""
    grouped = (
        df.groupby("neighbourhood_group_cleansed", as_index=False)["price"]
        .mean()
        .sort_values("price")
    )
    fig = px.bar(
        grouped,
        x="price",
        y="neighbourhood_group_cleansed",
        orientation="h",
        title="1. Precio medio por noche según distrito",
        labels={"neighbourhood_group_cleansed": "", "price": "Precio medio (€)"},
        color="price",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_price_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot histogram of nightly prices across filtered listings."""
    fig = px.histogram(
        df,
        x="price",
        nbins=30,
        title="2. Distribución de precios por noche",
        labels={"price": "Precio por noche (€)", "count": "Alojamientos"},
        color_discrete_sequence=["#3498db"],
    )
    fig.update_layout(
        yaxis_title="Cantidad de alojamientos",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_supply_by_district(df: pd.DataFrame) -> go.Figure:
    """Plot share of listings by district."""
    counts = df["neighbourhood_group_cleansed"].value_counts().reset_index()
    counts.columns = ["Distrito", "Alojamientos"]
    fig = px.pie(
        counts,
        values="Alojamientos",
        names="Distrito",
        hole=0.4,
        title="3. Concentración de oferta por distrito",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_capacity_vs_price(df: pd.DataFrame) -> go.Figure:
    """Plot average price progression by guest capacity."""
    grouped = df.groupby("accommodates", as_index=False)["price"].mean()
    fig = px.line(
        grouped,
        x="accommodates",
        y="price",
        markers=True,
        title="4. Precio medio según número de huéspedes",
        labels={"accommodates": "Huéspedes", "price": "Precio medio (€)"},
        color_discrete_sequence=["#e74c3c"],
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_bedrooms_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot share of listings by bedroom count without mutating input DataFrame."""
    bedrooms_series = df["bedrooms"].fillna(1).apply(
        lambda x: f"{int(x)} hab." if x <= 3 else "4+ hab."
    )
    counts = bedrooms_series.value_counts().reset_index()
    counts.columns = ["Tamaño", "Cantidad"]
    fig = px.pie(
        counts,
        values="Cantidad",
        names="Tamaño",
        title="5. Distribución por número de dormitorios",
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_top_affordable_neighbourhoods(df: pd.DataFrame) -> go.Figure:
    """Plot the 10 neighbourhoods with the lowest average nightly price."""
    grouped = (
        df.groupby("neighbourhood_cleansed", as_index=False)["price"]
        .mean()
        .sort_values("price")
        .head(10)
    )
    fig = px.bar(
        grouped,
        x="price",
        y="neighbourhood_cleansed",
        orientation="h",
        title="6. Top 10 barrios más económicos",
        labels={"neighbourhood_cleansed": "Barrio", "price": "Precio medio (€)"},
        color_discrete_sequence=["#2ecc71"],
    )
    fig.update_layout(
        yaxis={"categoryorder": "total descending"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_local_shap(explanation: dict[str, Any]) -> go.Figure:
    """Plot local SHAP feature impacts (%) for a single property valuation."""
    contribs = explanation.get("contributions", [])
    df_shap = pd.DataFrame(contribs)
    if df_shap.empty:
        return go.Figure()

    df_shap = df_shap.iloc[::-1].reset_index(drop=True)
    colors = [
        "#2ecc71" if val >= 0 else "#e74c3c"
        for val in df_shap["approx_pct_impact"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df_shap["approx_pct_impact"],
            y=df_shap["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in df_shap["approx_pct_impact"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Impacto local por variable (SHAP aproximado en % sobre el precio)",
        xaxis_title="Impacto porcentual aproximado (%)",
        yaxis_title="",
        height=380,
        margin={"l": 10, "r": 40, "t": 45, "b": 30},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.add_vline(x=0, line_width=1, line_color="#888888")
    return fig


def plot_global_shap(
    global_shap: list[dict[str, Any]], top_n: int = 12
) -> go.Figure:
    """Plot global mean |SHAP| approximate % impact across the portfolio."""
    df_shap = pd.DataFrame(global_shap[:top_n])
    if df_shap.empty:
        return go.Figure()

    df_shap = df_shap.iloc[::-1].reset_index(drop=True)
    fig = px.bar(
        df_shap,
        x="approx_pct_impact",
        y="feature",
        orientation="h",
        title=f"Top {len(df_shap)} variables explicativas globales (SHAP)",
        labels={
            "feature": "",
            "approx_pct_impact": "Impacto medio absoluto aproximado (%)",
        },
        color="approx_pct_impact",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_interval_coverage(unc_report: dict[str, Any]) -> go.Figure:
    """Plot observed empirical coverage by interval method at 80% and 90% nominal levels."""
    rows: list[dict[str, Any]] = []
    for mname, mblock in unc_report.get("methods", {}).items():
        for lvl_str, lvl_label in (("0.80", "Nominal 80%"), ("0.90", "Nominal 90%")):
            if lvl_str in mblock:
                cov = mblock[lvl_str]["marginal"]["coverage"]["mean"] * 100.0
                rows.append({"Método": mname, "Nivel": lvl_label, "Cobertura (%)": cov})
    df_cov = pd.DataFrame(rows)
    if df_cov.empty:
        return go.Figure()

    fig = px.bar(
        df_cov,
        x="Método",
        y="Cobertura (%)",
        color="Nivel",
        barmode="group",
        title="Cobertura empírica observada por método (Out-of-Fold)",
        text_auto=".1f",
    )
    fig.add_hline(y=80.0, line_dash="dot", line_color="#2ecc71")
    fig.add_hline(y=90.0, line_dash="dot", line_color="#3498db")
    fig.update_layout(
        yaxis_range=[0, 105],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def get_r_chart_paths(data_dir: Path) -> dict[str, Path]:
    """Return filesystem paths for static R ggplot2 charts."""
    return {
        "precios_cajas": data_dir / "r_1_cajas_precios.png",
        "precios_barras": data_dir / "r_2_barras_precios.png",
        "capacidad": data_dir / "r_3_capacidad_precio.png",
        "renta": data_dir / "r_4_renta_vs_precio.png",
        "ocupacion": data_dir / "r_5_ocupacion_tipo.png",
        "nlp": data_dir / "r_6_nlp_vs_estrellas.png",
    }


def ensure_calendar_parquet(
    calendar_zip_path: Path,
    parquet_dir: Path,
    n_partitions: int = 4,
) -> Path:
    """Convert raw zipped calendar CSV to a partitioned Parquet directory once."""
    if parquet_dir.exists() and any(parquet_dir.glob("*.parquet")):
        return parquet_dir

    parquet_dir.mkdir(parents=True, exist_ok=True)
    df_cal = pd.read_csv(
        calendar_zip_path,
        usecols=["listing_id", "date", "available"],
        compression="zip",
        low_memory=False,
    )
    df_cal["available"] = df_cal["available"].map({"t": 1, "f": 0}).astype("int8")

    indices = np.array_split(np.arange(len(df_cal)), n_partitions)
    for idx, chunk_idx in enumerate(indices):
        df_cal.iloc[chunk_idx].to_parquet(
            parquet_dir / f"part_{idx}.parquet", index=False
        )
    return parquet_dir


def benchmark_pandas_vs_dask(parquet_dir: Path) -> dict[str, float | str]:
    """Benchmark Pandas vs. Dask fairly on a partitioned Parquet calendar dataset."""
    import dask.dataframe as dd

    t0 = time.perf_counter()
    df_pd = pd.read_parquet(parquet_dir, columns=["date", "available"])
    df_pd["occupied"] = 1.0 - df_pd["available"].astype("float32")
    _ = df_pd.groupby("date")["occupied"].mean()
    pandas_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    ddf = dd.read_parquet(parquet_dir, columns=["date", "available"])
    ddf["occupied"] = 1.0 - ddf["available"].astype("float32")
    _ = ddf.groupby("date")["occupied"].mean().compute()
    dask_sec = time.perf_counter() - t1

    faster_engine = "Pandas" if pandas_sec <= dask_sec else "Dask"
    fastest = max(min(pandas_sec, dask_sec), 1e-6)
    slowest = max(pandas_sec, dask_sec)

    return {
        "pandas_sec": float(pandas_sec),
        "dask_sec": float(dask_sec),
        "faster_engine": faster_engine,
        "speedup": float(slowest / fastest),
    }
