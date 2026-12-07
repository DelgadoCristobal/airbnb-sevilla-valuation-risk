"""Reproducible raw data ingestion, spatial INE join, and cleaning pipeline."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config import DATA_DIR, PROCESSED_DIR

LISTINGS_USECOLS: list[str] = [
    "id",
    "host_id",
    "host_is_superhost",
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "latitude",
    "longitude",
    "property_type",
    "room_type",
    "accommodates",
    "bathrooms_text",
    "bedrooms",
    "beds",
    "amenities",
    "price",
    "minimum_nights",
    "number_of_reviews",
    "review_scores_rating",
    "availability_365",
    "instant_bookable",
    "calculated_host_listings_count",
    "reviews_per_month",
]


def load_raw_listings(listings_path: Path) -> pd.DataFrame:
    """Load raw InsideAirbnb listings, clean target price, and deduplicate by id."""
    df = pd.read_csv(listings_path, usecols=LISTINGS_USECOLS, low_memory=False)
    df["price"] = (
        df["price"]
        .astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["id", "price", "latitude", "longitude"]).copy()
    df = df[df["price"] > 0].copy()
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    return df


def load_ine_income(ine_path: Path) -> pd.DataFrame:
    """Load INE census-tract net household income for Seville capital (41091).

    Filters to a single income indicator and the latest available year so that
    each 10-digit CUSEC code appears at most once.
    """
    df_raw = pd.read_csv(ine_path, sep=";", encoding="latin-1", decimal=",")
    df_sev = df_raw[
        df_raw["Secciones"].astype(str).str.contains(r"^41091", na=False)
    ].copy()

    indicator_col = "Indicadores de renta media y mediana"
    if indicator_col in df_sev.columns and df_sev[indicator_col].nunique() > 1:
        preferred = "Renta neta media por hogar"
        if preferred in df_sev[indicator_col].values:
            df_sev = df_sev[df_sev[indicator_col] == preferred].copy()
        else:
            first_ind = df_sev[indicator_col].dropna().iloc[0]
            df_sev = df_sev[df_sev[indicator_col] == first_ind].copy()

    if "Periodo" in df_sev.columns:
        latest_year = pd.to_numeric(df_sev["Periodo"], errors="coerce").max()
        df_sev = df_sev[
            pd.to_numeric(df_sev["Periodo"], errors="coerce") == latest_year
        ].copy()

    df_sev["CUSEC"] = df_sev["Secciones"].astype(str).str.extract(r"^(\d{10})")[0]
    df_sev["renta_media_ine"] = pd.to_numeric(
        df_sev["Total"]
        .astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False),
        errors="coerce",
    )
    df_sev = df_sev.dropna(subset=["CUSEC"]).drop_duplicates(subset=["CUSEC"])
    assert df_sev["CUSEC"].is_unique, "INE table must have unique CUSEC rows."
    return df_sev[["CUSEC", "renta_media_ine"]].reset_index(drop=True)


def spatial_join_ine(
    df_listings: pd.DataFrame,
    geojson_path: Path,
    df_ine: pd.DataFrame,
) -> pd.DataFrame:
    """Spatially join listings to Seville census tracts and merge INE income.

    Applies a hierarchical median fallback only for listings whose census tract
    is missing or suppressed in INE: CUSEC -> neighbourhood -> district -> city.
    """
    seville_map = gpd.read_file(geojson_path)
    seville_map["CUSEC"] = seville_map["CUSEC"].astype(str).str.zfill(10)

    gdf_listings = gpd.GeoDataFrame(
        df_listings,
        geometry=gpd.points_from_xy(df_listings["longitude"], df_listings["latitude"]),
        crs="EPSG:4326",
    ).to_crs(seville_map.crs)

    joined = gpd.sjoin(
        gdf_listings,
        seville_map[["CUSEC", "geometry"]],
        how="left",
        predicate="intersects",
    )
    joined = joined.drop(columns=["geometry", "index_right"], errors="ignore")
    joined = joined.drop_duplicates(subset=["id"]).reset_index(drop=True)

    merged = joined.merge(df_ine, on="CUSEC", how="left")

    # Audit match level before applying hierarchical imputation
    match_level = np.where(merged["renta_media_ine"].notna(), "cusec", "missing")

    # Fallback 1: neighbourhood median
    neigh_med = merged.groupby("neighbourhood_cleansed")["renta_media_ine"].transform("median")
    mask_neigh = merged["renta_media_ine"].isna() & neigh_med.notna()
    merged.loc[mask_neigh, "renta_media_ine"] = neigh_med[mask_neigh]
    match_level = np.where(mask_neigh, "neighbourhood", match_level)

    # Fallback 2: district median
    dist_med = merged.groupby("neighbourhood_group_cleansed")["renta_media_ine"].transform("median")
    mask_dist = merged["renta_media_ine"].isna() & dist_med.notna()
    merged.loc[mask_dist, "renta_media_ine"] = dist_med[mask_dist]
    match_level = np.where(mask_dist, "district", match_level)

    # Fallback 3: city-wide median
    city_med = float(merged["renta_media_ine"].median())
    mask_city = merged["renta_media_ine"].isna()
    merged.loc[mask_city, "renta_media_ine"] = city_med
    match_level = np.where(mask_city, "city", match_level)

    merged["ine_match_level"] = match_level
    return pd.DataFrame(merged)


def compute_calendar_occupancy_proxy(calendar_zip_path: Path) -> pd.DataFrame:
    """Compute availability_occupancy_proxy (1 - mean(available)) per listing.

    Note: InsideAirbnb `available=False` conflates booked nights with host-blocked
    dates. This proxy is intended for exploratory analysis only and must not be
    used as a direct price-model feature without leakage review.
    """
    df_cal = pd.read_csv(
        calendar_zip_path,
        usecols=["listing_id", "available"],
        compression="zip",
        low_memory=False,
    )
    df_cal["is_available"] = df_cal["available"].map({"t": 1.0, "f": 0.0})
    df_occ = (
        df_cal.groupby("listing_id", as_index=False)["is_available"]
        .mean()
        .rename(columns={"is_available": "availability_rate"})
    )
    df_occ["availability_occupancy_proxy"] = 1.0 - df_occ["availability_rate"]
    return df_occ[["listing_id", "availability_occupancy_proxy"]]


def build_barrios_reference(df: pd.DataFrame) -> dict[str, dict[str, float | str]]:
    """Build per-neighbourhood reference centroids and median INE income for UI."""
    grouped = (
        df.groupby("neighbourhood_cleansed", as_index=False)
        .agg(
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            renta_media_ine=("renta_media_ine", "median"),
            district=("neighbourhood_group_cleansed", lambda s: s.mode().iloc[0]),
        )
    )
    ref: dict[str, dict[str, float | str]] = {}
    for _, row in grouped.iterrows():
        ref[str(row["neighbourhood_cleansed"])] = {
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "renta_media_ine": float(row["renta_media_ine"]),
            "district": str(row["district"]),
        }
    return ref


def run_data_prep(
    data_dir: Path = DATA_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Execute full raw-to-clean pipeline and persist parquet + neighbourhood index."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    df_listings = load_raw_listings(data_dir / "listings.csv")
    df_ine = load_ine_income(data_dir / "renta_provincia_sevilla.csv")
    df_clean = spatial_join_ine(df_listings, data_dir / "mapa_sevilla.geojson", df_ine)

    calendar_path = data_dir / "calendar.csv.zip"
    if calendar_path.exists():
        df_occ = compute_calendar_occupancy_proxy(calendar_path)
        df_clean = df_clean.merge(
            df_occ, left_on="id", right_on="listing_id", how="left"
        ).drop(columns=["listing_id"], errors="ignore")

    nlp_path = data_dir / "reviews_scores_nlp.csv"
    if nlp_path.exists():
        df_nlp = pd.read_csv(nlp_path).drop_duplicates(subset=["listing_id"])
        df_clean = df_clean.merge(
            df_nlp, left_on="id", right_on="listing_id", how="left"
        ).drop(columns=["listing_id"], errors="ignore")
    else:
        df_clean["score_sentimiento"] = np.nan

    assert df_clean["id"].is_unique, "Output dataset contains duplicate listing IDs."

    out_parquet = processed_dir / "listings_clean.parquet"
    df_clean.to_parquet(out_parquet, index=False)

    barrios_ref = build_barrios_reference(df_clean)
    out_barrios = processed_dir / "barrios_reference.json"
    out_barrios.write_text(
        json.dumps(barrios_ref, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    match_counts = df_clean["ine_match_level"].value_counts().to_dict()
    cusec_rate = match_counts.get("cusec", 0) / len(df_clean) * 100
    print("=== Data Preparation Summary ===")
    print(f"Clean listings: {len(df_clean)} rows (unique IDs: {df_clean['id'].nunique()})")
    print(f"Price range: EUR {df_clean['price'].min():.2f} - {df_clean['price'].max():.2f} "
          f"(median: EUR {df_clean['price'].median():.2f})")
    print(f"INE match levels: {match_counts} (direct CUSEC match: {cusec_rate:.1f}%)")
    print(f"Unique INE income values: {df_clean['renta_media_ine'].nunique()}")
    print(f"NLP sentiment coverage: {df_clean['score_sentimiento'].notna().sum()} / {len(df_clean)}")
    print(f"Saved parquet: {out_parquet}")
    print(f"Saved barrios reference ({len(barrios_ref)} neighbourhoods): {out_barrios}")
    return df_clean


if __name__ == "__main__":
    run_data_prep()
