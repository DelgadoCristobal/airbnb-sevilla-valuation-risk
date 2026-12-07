"""Tests for production serving contract, comparables alignment, SHAP additivity, and consistency."""

import json

import pandas as pd
import pytest

from src.config import ARTIFACT_PATH, REPORTS_DIR
from src.explain import explain_single_prediction
from src.serving import estimate, load_artifact, nearest_listings


def _sample_query_df(artifact) -> pd.DataFrame:
    meta = artifact["metadata"]
    return pd.DataFrame(
        [
            {
                "latitude": 37.3861,
                "longitude": -5.9926,
                "renta_media_ine": 36000.0,
                "neighbourhood_group_cleansed": "Casco Antiguo",
                "room_type": "Entire home/apt",
                "property_type": "Entire rental unit",
                "accommodates": 4,
                "bedrooms": 2,
                "bathrooms_num": 1.0,
                "minimum_nights": 2,
                "host_listings_count": 3,
                "host_is_superhost": "t",
                "number_of_reviews": 45,
                "review_scores_rating": 4.85,
                "score_sentimiento": meta["sentiment_prior_mean"],
                "has_pool": 0,
                "has_ac": 1,
                "has_parking": 0,
                "has_elevator": 1,
                "has_balcony": 1,
                "has_workspace": 0,
            }
        ]
    )


def test_artifact_loads_and_metadata_consistent_with_reports():
    assert ARTIFACT_PATH.exists(), "Run `python -m src.production` before tests."
    artifact = load_artifact(ARTIFACT_PATH)
    meta = artifact["metadata"]
    tf = artifact["training_frame"]

    assert tf.index.equals(pd.RangeIndex(len(tf)))
    assert tf["id"].is_unique

    eval_rep = json.loads((REPORTS_DIR / "evaluation" / "results.json").read_text(encoding="utf-8"))
    unc_rep = json.loads((REPORTS_DIR / "uncertainty" / "results.json").read_text(encoding="utf-8"))

    assert meta["champion_model"] == eval_rep["champion_model"] == unc_rep["champion_model"]
    assert meta["universe_rows"] == eval_rep["universe"]["universe_rows"] == unc_rep["universe_rows"]
    assert meta["interval_method"] == unc_rep["chosen_method"]


def test_estimate_comparables_and_shap_additivity():
    artifact = load_artifact(ARTIFACT_PATH)
    query_df = _sample_query_df(artifact)

    res80 = estimate(artifact, query_df, level=0.80)
    res90 = estimate(artifact, query_df, level=0.90)
    assert 20.0 <= res80["point_median"] <= 800.0

    if artifact["interval_method"] in {"split_conformal", "mondrian_conformal"}:
        assert res80["lower"] <= res80["point_median"] <= res80["upper"]
        assert res90["lower"] <= res90["point_median"] <= res90["upper"]
    else:
        assert res80["lower"] <= res80["upper"]
        assert res90["lower"] <= res90["upper"]

    comp = nearest_listings(artifact, res80["feat_df"], k=8)
    tf = artifact["training_frame"]
    assert len(comp["frame"]) == 8
    assert comp["frame"]["id"].tolist() == tf.iloc[comp["indices"]]["id"].tolist()

    explanation = explain_single_prediction(artifact, res80["feat_df"], top_k=10)
    reconstructed = explanation["base_value_log"] + explanation["all_shap_sum_log"]
    assert reconstructed == pytest.approx(explanation["pred_log"], abs=1e-3)
