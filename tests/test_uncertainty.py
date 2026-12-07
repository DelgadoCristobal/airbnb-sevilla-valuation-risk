"""Tests for conformal quantiles, Mondrian binning, CQR intervals, and uncertainty report."""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import REPORTS_DIR
from src.features import engineer_features
from src.uncertainty import (
    assess_mispricing,
    fit_cqr_calibrator,
    fit_log_conformal_quantiles,
    fit_mondrian_calibrator,
    predict_conformal_intervals,
    predict_cqr_intervals,
    predict_mondrian_intervals,
)


def test_finite_sample_quantile_and_monotonic_intervals():
    y_cal = np.array([100.0, 120.0, 150.0, 200.0, 80.0, 90.0, 110.0, 130.0, 140.0, 160.0])
    y_pred = np.array([105.0, 115.0, 140.0, 180.0, 85.0, 95.0, 108.0, 125.0, 135.0, 155.0])
    qs = fit_log_conformal_quantiles(y_cal, y_pred, alphas=(0.20, 0.10))
    assert qs["q_80"] <= qs["q_90"]

    lo80, hi80 = predict_conformal_intervals(np.array([120.0]), qs["q_80"])
    lo90, hi90 = predict_conformal_intervals(np.array([120.0]), qs["q_90"])
    assert 0.0 <= lo90[0] <= lo80[0] <= 120.0 <= hi80[0] <= hi90[0]


def test_mondrian_edges_monotonic_and_fallback():
    rng = np.random.default_rng(42)
    y_proper_pred = rng.uniform(50.0, 300.0, size=200)
    y_cal_pred = rng.uniform(50.0, 300.0, size=100)
    y_cal_true = y_cal_pred * rng.uniform(0.7, 1.4, size=100)

    # Small min_bin triggers fallback cleanly when bins hold < min_bin_size
    cal = fit_mondrian_calibrator(
        y_proper_pred, y_cal_true, y_cal_pred, alphas=(0.20, 0.10), n_bins=10, min_bin_size=30
    )
    edges = cal["interior_edges"]
    assert all(edges[i] <= edges[i + 1] for i in range(len(edges) - 1))
    assert cal["levels"]["q_90"]["fallbacks"] > 0

    lo, hi = predict_mondrian_intervals(np.array([60.0, 150.0, 290.0]), cal, "q_90")
    assert (lo <= hi).all()


def test_cqr_intervals_enforce_lo_le_hi():
    rng = np.random.default_rng(7)
    n = 120
    df_raw = pd.DataFrame(
        {
            "latitude": rng.uniform(37.36, 37.41, size=n),
            "longitude": rng.uniform(-6.02, -5.96, size=n),
            "accommodates": rng.integers(1, 7, size=n),
            "bedrooms": rng.integers(1, 4, size=n),
            "bathrooms_num": rng.choice([1.0, 1.5, 2.0], size=n),
            "minimum_nights": rng.integers(1, 5, size=n),
            "renta_media_ine": rng.uniform(20000, 45000, size=n),
            "host_listings_count": rng.integers(1, 10, size=n),
            "number_of_reviews": rng.integers(0, 100, size=n),
            "review_scores_rating": rng.uniform(4.2, 5.0, size=n),
            "score_sentimiento": rng.uniform(0.7, 0.98, size=n),
            "room_type": rng.choice(["Entire home/apt", "Private room"], size=n),
            "neighbourhood_group_cleansed": rng.choice(["Casco Antiguo", "Triana"], size=n),
            "property_type": rng.choice(["Entire rental unit", "Entire home"], size=n),
            "host_is_superhost": rng.choice(["t", "f"], size=n),
        }
    )
    df_feat = engineer_features(df_raw, sentiment_prior_mean=0.85)
    y = 40.0 + 25.0 * df_feat["accommodates"].to_numpy() + rng.normal(0, 15, size=n)
    y = np.maximum(y, 20.0)

    cqr = fit_cqr_calibrator(
        df_feat.iloc[:80], y[:80], df_feat.iloc[80:], y[80:],
        champion_params={"learning_rate": 0.05, "max_leaf_nodes": 15},
        alphas=(0.20, 0.10),
    )
    lo, hi = predict_cqr_intervals(df_feat.iloc[:10], cqr, "q_90")
    assert (lo <= hi).all()


def test_assess_mispricing_labels():
    assert assess_mispricing(60.0, 120.0, 80.0, 170.0, 0.4)["status"] == "Underpriced"
    assert assess_mispricing(125.0, 120.0, 80.0, 170.0, 0.4)["status"] == "Fairly Priced"
    assert assess_mispricing(240.0, 120.0, 80.0, 170.0, 0.4)["status"] == "Overpriced"


def test_uncertainty_report_coverage_and_inherited_audit():
    rep_path = REPORTS_DIR / "uncertainty" / "results.json"
    assert rep_path.exists(), "Run `python -m src.uncertainty` before tests."
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    chosen = rep["chosen_method"]
    assert chosen in {"split_conformal", "mondrian_conformal", "cqr"}

    cov80 = rep["methods"][chosen]["0.80"]["marginal"]["coverage"]["mean"]
    cov90 = rep["methods"][chosen]["0.90"]["marginal"]["coverage"]["mean"]
    assert 0.75 <= cov80 <= 0.85
    assert 0.85 <= cov90 <= 0.95

    inherited_cov = rep["methods"]["inherited_pm15"]["0.90"]["marginal"]["coverage"]["mean"]
    assert inherited_cov < 0.60
