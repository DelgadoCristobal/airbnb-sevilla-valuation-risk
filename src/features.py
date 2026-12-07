"""Shared feature engineering, preprocessing, and baseline estimators."""

import json
import re
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROPERTY_TYPE_FEATURES,
    SEVILLA_LANDMARKS,
)

AMENITY_PATTERNS: dict[str, str] = {
    "has_pool": r"\bpool\b",
    "has_ac": r"\bair conditioning\b",
    "has_parking": r"\bparking\b",
    "has_elevator": r"\belevator\b",
    "has_balcony": r"\b(?:balcony|patio|terrace)\b",
    "has_workspace": r"\b(?:dedicated workspace|workspace)\b",
}


class ColumnWeighter(BaseEstimator, TransformerMixin):
    """Multiply a single column in a transformed numpy matrix by a constant factor."""

    def __init__(self, feature_index: int = 0, factor: float = 1.0) -> None:
        self.feature_index = feature_index
        self.factor = factor

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "ColumnWeighter":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        if self.factor != 1.0:
            arr[:, self.feature_index] *= self.factor
        return arr


class GroupMedianRegressor(BaseEstimator, RegressorMixin):
    """Non-ML lookup baseline predicting conditional median by district and room type."""

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "GroupMedianRegressor":
        y_series = pd.Series(np.asarray(y, dtype=float), index=X.index)
        frame = pd.DataFrame(
            {
                "district": X["neighbourhood_group_cleansed"].astype(str),
                "room_type": X["room_type"].astype(str),
                "y": y_series,
            }
        )
        self.global_median_: float = float(y_series.median())
        self.district_medians_: dict[str, float] = (
            frame.groupby("district")["y"].median().to_dict()
        )
        self.group_medians_: dict[tuple[str, str], float] = (
            frame.groupby(["district", "room_type"])["y"].median().to_dict()
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds: list[float] = []
        districts = X["neighbourhood_group_cleansed"].astype(str).tolist()
        room_types = X["room_type"].astype(str).tolist()
        for dist, rtype in zip(districts, room_types):
            val = self.group_medians_.get((dist, rtype))
            if val is None:
                val = self.district_medians_.get(dist, self.global_median_)
            preds.append(float(val))
        return np.asarray(preds, dtype=float)


def extract_bathrooms(text: object) -> float:
    """Parse bathroom counts from InsideAirbnb `bathrooms_text` strings.

    Handles numeric strings (e.g., '1.5 baths' -> 1.5), half-bath labels
    ('Half-bath', 'Shared half-bath' -> 0.5), and returns NaN for missing values.
    """
    if pd.isna(text):
        return np.nan
    s = str(text).strip().lower()
    if not s or s == "nan":
        return np.nan
    if "half-bath" in s or "half bath" in s:
        return 0.5
    match = re.search(r"\d+(?:\.\d+)?", s)
    return float(match.group(0)) if match else np.nan


def haversine_km(
    lat: pd.Series | np.ndarray | float,
    lon: pd.Series | np.ndarray | float,
    ref_lat: float,
    ref_lon: float,
) -> np.ndarray:
    """Compute vectorized great-circle distance in kilometers."""
    earth_radius_km = 6371.0
    lat1 = np.radians(np.asarray(lat, dtype=float))
    lon1 = np.radians(np.asarray(lon, dtype=float))
    lat2 = np.radians(ref_lat)
    lon2 = np.radians(ref_lon)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return earth_radius_km * c


def _count_amenities_item(raw: object) -> int:
    """Count amenities in a JSON-encoded list or fallback comma-separated string."""
    if pd.isna(raw):
        return 0
    s = str(raw).strip()
    if not s or s in ("[]", "nan"):
        return 0
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return len(parsed)
    except (ValueError, TypeError):
        pass
    return len([item for item in s.strip("[]").split(",") if item.strip()])


def extract_amenities_features(amenities_series: pd.Series) -> pd.DataFrame:
    """Extract safe binary amenity indicators and total amenity count."""
    lower = amenities_series.fillna("").astype(str).str.lower()
    out = pd.DataFrame(index=amenities_series.index)
    for col_name, pattern in AMENITY_PATTERNS.items():
        out[col_name] = lower.str.contains(pattern, regex=True).astype(int)
    out["amenities_count"] = amenities_series.apply(_count_amenities_item).astype(int)
    return out


def compute_bayesian_sentiment(
    score_series: pd.Series,
    n_reviews_series: pd.Series,
    prior_weight: float = 5.0,
    prior_mean: Optional[float] = None,
) -> tuple[pd.Series, pd.Series, float]:
    """Apply Bayesian shrinkage to review sentiment scores.

    Listings with 0 reviews (or missing NLP scores) shrink toward the global
    prior mean instead of receiving an artificial 0.5 penalty, and are flagged
    explicitly via `has_reviews = 0`.
    """
    valid_scores = pd.to_numeric(score_series, errors="coerce")
    if prior_mean is None:
        observed_mean = valid_scores.dropna().mean()
        prior_mean = float(observed_mean) if pd.notna(observed_mean) else 0.85

    n_reviews = pd.to_numeric(n_reviews_series, errors="coerce").fillna(0.0).clip(lower=0.0)
    has_valid_score = valid_scores.notna()
    has_reviews = (has_valid_score & (n_reviews > 0)).astype(int)

    effective_n = np.where(has_valid_score, np.maximum(n_reviews, 1.0), 0.0)
    filled_scores = valid_scores.fillna(prior_mean)

    bayesian = (effective_n * filled_scores + prior_weight * prior_mean) / (
        effective_n + prior_weight
    )
    return pd.Series(bayesian, index=score_series.index, dtype=float), has_reviews, prior_mean


def engineer_features(
    df: pd.DataFrame,
    sentiment_prior_mean: Optional[float] = None,
) -> pd.DataFrame:
    """Apply deterministic feature engineering for both training and inference."""
    out = df.copy()

    if "bathrooms_num" not in out.columns:
        if "bathrooms_text" in out.columns:
            out["bathrooms_num"] = out["bathrooms_text"].apply(extract_bathrooms)
        elif "bathrooms" in out.columns:
            out["bathrooms_num"] = pd.to_numeric(out["bathrooms"], errors="coerce")
        else:
            out["bathrooms_num"] = np.nan

    if "host_listings_count" not in out.columns:
        if "calculated_host_listings_count" in out.columns:
            out["host_listings_count"] = pd.to_numeric(
                out["calculated_host_listings_count"], errors="coerce"
            )
        else:
            out["host_listings_count"] = np.nan

    for col in (
        "accommodates",
        "bedrooms",
        "bathrooms_num",
        "minimum_nights",
        "review_scores_rating",
        "host_listings_count",
        "renta_media_ine",
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = np.nan

    if "property_type" in out.columns:
        out["property_type"] = out["property_type"].fillna("unknown").astype(str)
    else:
        out["property_type"] = "unknown"

    # Landmark distances in km
    for name, (ref_lat, ref_lon) in SEVILLA_LANDMARKS.items():
        out[f"dist_{name}_km"] = haversine_km(
            out["latitude"], out["longitude"], ref_lat, ref_lon
        )

    # Superhost binary indicator
    if "host_is_superhost_bin" not in out.columns:
        if "host_is_superhost" in out.columns:
            out["host_is_superhost_bin"] = (
                out["host_is_superhost"]
                .map({"t": 1, "f": 0, True: 1, False: 0, 1: 1, 0: 0})
                .fillna(0)
                .astype(int)
            )
        else:
            out["host_is_superhost_bin"] = 0

    # Review count & Bayesian sentiment
    n_reviews = pd.to_numeric(
        out.get("number_of_reviews", pd.Series(0, index=out.index)),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)
    out["log_number_of_reviews"] = np.log1p(n_reviews)

    raw_sent = out.get("score_sentimiento", pd.Series(np.nan, index=out.index))
    sent_bayesian, has_reviews, _ = compute_bayesian_sentiment(
        raw_sent, n_reviews, prior_mean=sentiment_prior_mean
    )
    out["sentiment_bayesian"] = sent_bayesian
    out["has_reviews"] = has_reviews

    # Amenities extraction (supports raw `amenities` column or pre-populated flags)
    if "amenities" in out.columns:
        amenities_df = extract_amenities_features(out["amenities"])
        for col in amenities_df.columns:
            out[col] = amenities_df[col]
    else:
        for col in AMENITY_PATTERNS:
            if col not in out.columns:
                out[col] = 0
            out[col] = out[col].astype(int)
        if "amenities_count" not in out.columns:
            out["amenities_count"] = out[list(AMENITY_PATTERNS.keys())].sum(axis=1)

    return out


def safe_expm1(values: np.ndarray) -> np.ndarray:
    """Invert log1p safely with an upper bound to avoid overflow on linear models."""
    return np.expm1(np.clip(values, -10.0, 10.0))


def build_preprocessor(
    scale_numeric: bool = True,
    numeric_features: Optional[list[str]] = None,
    binary_features: Optional[list[str]] = None,
    categorical_features: Optional[list[str]] = None,
    property_type_features: Optional[list[str]] = None,
) -> ColumnTransformer:
    """Create a leak-free sklearn ColumnTransformer for tabular pricing models."""
    num_cols = list(NUMERIC_FEATURES) if numeric_features is None else list(numeric_features)
    bin_cols = list(BINARY_FEATURES) if binary_features is None else list(binary_features)
    cat_cols = (
        list(CATEGORICAL_FEATURES) if categorical_features is None else list(categorical_features)
    )
    ptype_cols = (
        list(PROPERTY_TYPE_FEATURES)
        if property_type_features is None
        else list(property_type_features)
    )

    transformers: list[tuple[str, object, list[str]]] = []

    if num_cols:
        numeric_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True))
        ]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps=numeric_steps), num_cols))

    if bin_cols:
        bin_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="most_frequent"))
        ]
        if scale_numeric:
            bin_steps.append(("scaler", StandardScaler()))
        transformers.append(("bin", Pipeline(steps=bin_steps), bin_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if ptype_cols:
        ptype_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        max_categories=11,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("ptype", ptype_pipe, ptype_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
