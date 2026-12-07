"""Tests for metrics, host-grouped CV isolation, and evaluation results schema."""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import (
    CALIBRATION_HOST_FRACTION,
    HOST_COL,
    MAX_PRICE_SCOPE,
    N_OUTER_SPLITS,
    PROCESSED_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.evaluate import (
    compute_regression_metrics,
    count_shared_hosts,
    host_calibration_split,
    outer_group_folds,
)


def test_compute_regression_metrics_exact_including_mdape():
    y_true = np.array([100.0, 200.0, 400.0])
    y_pred = np.array([110.0, 180.0, 400.0])
    metrics = compute_regression_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(10.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt((10.0**2 + 20.0**2) / 3.0))
    # Relative errors: 10%, 10%, 0% -> MAPE = 20/3%, MdAPE = 10%
    assert metrics["mape"] == pytest.approx(20.0 / 3.0)
    assert metrics["mdape"] == pytest.approx(10.0)


def test_zero_host_overlap_on_outer_folds_and_calibration_split():
    df_all = pd.read_parquet(PROCESSED_DIR / "listings_clean.parquet").dropna(subset=["price"])
    df = df_all[df_all["price"] <= MAX_PRICE_SCOPE].copy().reset_index(drop=True)

    splits = outer_group_folds(df, n_splits=N_OUTER_SPLITS, group_col=HOST_COL)
    assert len(splits) == N_OUTER_SPLITS
    for tr_idx, te_idx in splits:
        assert count_shared_hosts(df, tr_idx, te_idx, HOST_COL) == 0

    proper_idx, cal_idx = host_calibration_split(
        df, frac=CALIBRATION_HOST_FRACTION, seed=RANDOM_STATE, group_col=HOST_COL
    )
    assert count_shared_hosts(df, proper_idx, cal_idx, HOST_COL) == 0


def test_evaluation_report_contains_all_models_experiments_and_ablation():
    rep_path = REPORTS_DIR / "evaluation" / "results.json"
    assert rep_path.exists(), "Run `python -m src.train` before tests."
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    expected_ladder = {
        "GlobalMedian",
        "GroupMedian",
        "KNN_Inherited_Replica",
        "Ridge_Log",
        "KNN_Log_Tuned",
        "RandomForest_Log",
        "HistGBDT_Log",
    }
    assert expected_ladder == set(rep["ladder"].keys())
    assert rep["champion_model"] in expected_ladder

    expected_experiments = {
        "spatial_stress",
        "E1_shuffled_vs_grouped",
        "E2_demand_outcomes",
        "E3_no_trim",
        "E4_superhost_weight",
    }
    assert expected_experiments == set(rep["experiments"].keys())

    expected_ablation = {
        "core_only",
        "core_plus_ine",
        "core_plus_reviews",
        "core_plus_reviews_plus_sentiment",
        "full_model",
    }
    assert expected_ablation == set(rep["ablation"].keys())
