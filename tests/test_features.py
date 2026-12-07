"""Unit and integration tests for features, missing indicators, and baselines."""

import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_DIR, SEVILLA_LANDMARKS
from src.features import (
    ColumnWeighter,
    GroupMedianRegressor,
    build_preprocessor,
    compute_bayesian_sentiment,
    engineer_features,
    extract_amenities_features,
    extract_bathrooms,
    haversine_km,
)


def test_extract_bathrooms_edge_cases():
    assert extract_bathrooms("1.5 baths") == 1.5
    assert extract_bathrooms("2 shared baths") == 2.0
    assert extract_bathrooms("Half-bath") == 0.5
    assert extract_bathrooms("Shared half-bath") == 0.5
    assert extract_bathrooms("Private half-bath") == 0.5
    assert np.isnan(extract_bathrooms(None))
    assert np.isnan(extract_bathrooms(np.nan))


def test_extract_amenities_no_ac_false_positives():
    amenities = pd.Series(
        [
            '["Backyard", "Beach access", "Dedicated workspace", "Wifi"]',
            '["Air conditioning", "Pool", "Free parking on premises", "Elevator"]',
            '["Terrace", "Patio or balcony"]',
            None,
        ]
    )
    df_out = extract_amenities_features(amenities)

    assert df_out["has_ac"].tolist() == [0, 1, 0, 0]
    assert df_out["has_pool"].tolist() == [0, 1, 0, 0]
    assert df_out["has_parking"].tolist() == [0, 1, 0, 0]
    assert df_out["has_elevator"].tolist() == [0, 1, 0, 0]
    assert df_out["has_workspace"].tolist() == [1, 0, 0, 0]
    assert df_out["has_balcony"].tolist() == [0, 0, 1, 0]
    assert df_out["amenities_count"].tolist() == [4, 4, 2, 0]


def test_haversine_km_landmarks():
    cat_lat, cat_lon = SEVILLA_LANDMARKS["catedral"]
    sj_lat, sj_lon = SEVILLA_LANDMARKS["santa_justa"]

    zero_dist = haversine_km(cat_lat, cat_lon, cat_lat, cat_lon)
    assert zero_dist == pytest.approx(0.0, abs=1e-6)

    cat_to_sj = haversine_km(cat_lat, cat_lon, sj_lat, sj_lon)
    assert 1.4 <= cat_to_sj <= 1.9


def test_bayesian_sentiment_shrinkage():
    scores = pd.Series([np.nan, 0.2, 0.9])
    n_reviews = pd.Series([0, 1, 100])
    bayesian, has_rev, prior = compute_bayesian_sentiment(
        scores, n_reviews, prior_weight=5.0, prior_mean=0.85
    )

    assert prior == pytest.approx(0.85)
    assert has_rev.tolist() == [0, 1, 1]
    assert bayesian.iloc[0] == pytest.approx(0.85)
    assert 0.7 < bayesian.iloc[1] < 0.85
    assert bayesian.iloc[2] > 0.89


def test_column_weighter_and_group_median_regressor():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    weighted = ColumnWeighter(feature_index=1, factor=2.5).fit_transform(arr)
    assert np.allclose(weighted, np.array([[1.0, 5.0], [3.0, 10.0]]))

    df_train = pd.DataFrame(
        {
            "neighbourhood_group_cleansed": ["Triana", "Triana", "Triana", "Nervión"],
            "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Entire home/apt"],
        }
    )
    y_train = np.array([100.0, 140.0, 60.0, 200.0])
    reg = GroupMedianRegressor().fit(df_train, y_train)

    df_query = pd.DataFrame(
        {
            "neighbourhood_group_cleansed": ["Triana", "Nervión", "Unknown"],
            "room_type": ["Entire home/apt", "Private room", "Entire home/apt"],
        }
    )
    preds = reg.predict(df_query)
    assert preds[0] == pytest.approx(120.0)  # (district, room_type) median
    assert preds[1] == pytest.approx(200.0)  # district fallback
    assert preds[2] == pytest.approx(120.0)  # global median fallback


def test_preprocessor_missing_indicators_and_ptype_infrequent():
    parquet_path = PROCESSED_DIR / "listings_clean.parquet"
    assert parquet_path.exists(), "Run `python -m src.data_prep` before tests."

    df = pd.read_parquet(parquet_path)
    assert df["id"].is_unique
    assert df["renta_media_ine"].nunique() > 50
    assert (df["ine_match_level"] == "cusec").mean() > 0.80

    df_feat = engineer_features(df)
    preprocessor = build_preprocessor(scale_numeric=True)
    x_matrix = preprocessor.fit_transform(df_feat)
    feat_names = list(preprocessor.get_feature_names_out())

    assert x_matrix.shape[0] == len(df_feat)
    assert not np.isnan(x_matrix).any()
    assert any("missingindicator" in name for name in feat_names)

    # Unseen property_type must map cleanly without NaNs or errors
    df_unseen = df_feat.iloc[[0]].copy()
    df_unseen["property_type"] = "Treehouse Castle Unseen"
    x_unseen = preprocessor.transform(df_unseen)
    assert not np.isnan(x_unseen).any()
