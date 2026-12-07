"""Global and local SHAP explainability plus aligned KNN comparables lookup."""

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.config import RANDOM_STATE


def get_clean_feature_names(preprocessor: Any) -> list[str]:
    """Return human-readable feature names without ColumnTransformer prefixes."""
    raw_names = preprocessor.get_feature_names_out()
    cleaned: list[str] = []
    for name in raw_names:
        s = str(name)
        for prefix in ("num__", "bin__", "cat__", "ptype__"):
            if s.startswith(prefix):
                s = s[len(prefix) :]
                break
        cleaned.append(s)
    return cleaned


def _extract_pipeline_parts(artifact: dict[str, Any]) -> tuple[Any, Any]:
    """Extract fitted preprocessor and core model from a TransformedTargetRegressor."""
    model_obj = artifact["model"]
    pipeline = getattr(model_obj, "regressor_", model_obj)
    return pipeline.named_steps["preprocessor"], pipeline.named_steps["model"]


def compute_global_shap(
    champion_artifact: dict[str, Any],
    df_feat: pd.DataFrame,
    max_samples: int = 500,
) -> list[dict[str, float | str]]:
    """Compute mean absolute SHAP importance in log-price space and approx % impact."""
    preprocessor, model = _extract_pipeline_parts(champion_artifact)
    sample_df = (
        df_feat.sample(n=max_samples, random_state=RANDOM_STATE)
        if len(df_feat) > max_samples
        else df_feat
    )
    x_trans = preprocessor.transform(sample_df)
    feature_names = get_clean_feature_names(preprocessor)

    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(x_trans), dtype=float)
    mean_abs = np.mean(np.abs(shap_values), axis=0)

    rows = [
        {
            "feature": feature_names[i],
            "mean_abs_shap_log": float(mean_abs[i]),
            "approx_pct_impact": float(np.expm1(mean_abs[i]) * 100.0),
        }
        for i in range(len(feature_names))
    ]
    rows.sort(key=lambda r: r["mean_abs_shap_log"], reverse=True)
    return rows


def explain_single_prediction(
    champion_artifact: dict[str, Any],
    df_single_feat: pd.DataFrame,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute local SHAP contributions for a single listing prediction."""
    preprocessor, model = _extract_pipeline_parts(champion_artifact)
    x_trans = preprocessor.transform(df_single_feat)
    feature_names = get_clean_feature_names(preprocessor)

    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(x_trans), dtype=float)[0]
    base_value_log = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    all_shap_sum_log = float(np.sum(shap_values))

    pred_eur = float(champion_artifact["model"].predict(df_single_feat)[0])
    pred_log = float(np.log1p(max(pred_eur, 0.0)))

    contributions = [
        {
            "feature": feature_names[i],
            "shap_log": float(shap_values[i]),
            "approx_pct_impact": float(np.expm1(shap_values[i]) * 100.0),
        }
        for i in range(len(feature_names))
    ]
    contributions.sort(key=lambda r: abs(r["shap_log"]), reverse=True)

    return {
        "base_value_log": base_value_log,
        "all_shap_sum_log": all_shap_sum_log,
        "pred_log": pred_log,
        "pred_eur": pred_eur,
        "contributions": contributions[:top_k],
    }
