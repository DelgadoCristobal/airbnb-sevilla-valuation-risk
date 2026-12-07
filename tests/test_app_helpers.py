"""Tests for refactored utils helpers and Streamlit AppTest smoke verification."""

import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

import utils as ut
from src.config import BASE_DIR


def test_utils_does_not_import_tensorflow():
    assert "tensorflow" not in sys.modules
    assert "tf_keras" not in sys.modules


def test_shap_and_coverage_plot_helpers_return_figures():
    local_exp = {
        "contributions": [
            {"feature": "accommodates", "approx_pct_impact": 18.5},
            {"feature": "dist_catedral_km", "approx_pct_impact": -9.2},
        ]
    }
    global_shap = [
        {"feature": "accommodates", "approx_pct_impact": 15.9},
        {"feature": "dist_catedral_km", "approx_pct_impact": 11.7},
    ]
    unc_mock = {
        "methods": {
            "split_conformal": {
                "0.80": {"marginal": {"coverage": {"mean": 0.79}}},
                "0.90": {"marginal": {"coverage": {"mean": 0.89}}},
            }
        }
    }
    assert isinstance(ut.plot_local_shap(local_exp), go.Figure)
    assert isinstance(ut.plot_global_shap(global_shap, top_n=2), go.Figure)
    assert isinstance(ut.plot_interval_coverage(unc_mock), go.Figure)


def test_benchmark_pandas_vs_dask_on_synthetic_parquet(tmp_path):
    parquet_dir = tmp_path / "calendar_parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    for part in range(2):
        df = pd.DataFrame(
            {
                "date": ["2026-01-01", "2026-01-02"] * 50,
                "available": np.tile(np.array([1, 0], dtype="int8"), 50),
            }
        )
        df.to_parquet(parquet_dir / f"part_{part}.parquet", index=False)

    res = ut.benchmark_pandas_vs_dask(parquet_dir)
    assert res["faster_engine"] in {"Pandas", "Dask"}
    assert res["pandas_sec"] > 0
    assert res["dask_sec"] > 0
    assert res["speedup"] >= 1.0


def test_streamlit_app_renders_and_values_without_exceptions():
    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0

    calc_btn = [b for b in at.button if "Calcular" in b.label][0]
    calc_btn.click().run()
    assert len(at.exception) == 0
    assert len(at.metric) >= 3
