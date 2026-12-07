"""Read-only serving contract for `models/tasador.joblib`."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_PATH
from src.features import engineer_features
from src.uncertainty import (
    predict_conformal_intervals,
    predict_cqr_intervals,
    predict_mondrian_intervals,
)

POINT_ESTIMATE_KIND: str = "conditional_median"


def load_artifact(path: Path = ARTIFACT_PATH) -> dict[str, Any]:
    """Load and structurally validate the production valuation artifact."""
    artifact = joblib.load(path)
    training_frame: pd.DataFrame = artifact["training_frame"]
    neighbour_index = artifact["neighbour_index"]
    metadata = artifact["metadata"]

    if not training_frame.index.equals(pd.RangeIndex(len(training_frame))):
        raise ValueError("training_frame must carry a 0..N-1 RangeIndex.")
    if int(neighbour_index.n_samples_fit_) != len(training_frame):
        raise ValueError(
            f"neighbour_index size ({neighbour_index.n_samples_fit_}) does not match "
            f"training_frame ({len(training_frame)})."
        )
    if metadata.get("point_estimate_kind") != POINT_ESTIMATE_KIND:
        raise ValueError(
            f"Unexpected point_estimate_kind: {metadata.get('point_estimate_kind')}"
        )
    return artifact


def available_levels(artifact: dict[str, Any]) -> list[float]:
    """Return sorted nominal coverage levels supported by the artifact."""
    return sorted(float(lvl) for lvl in artifact["metadata"]["nominal_levels"])


def estimate(
    artifact: dict[str, Any],
    raw_input_df: pd.DataFrame,
    level: float = 0.80,
) -> dict[str, Any]:
    """Predict conditional median nightly price and calibrated conformal interval."""
    metadata = artifact["metadata"]
    lvl_str = f"{level:.2f}"
    lkey = f"q_{int(round(level * 100))}"
    if lvl_str not in metadata["observed_coverage"]:
        raise ValueError(f"Unsupported nominal coverage level: {level}")

    feat_df = engineer_features(
        raw_input_df, sentiment_prior_mean=float(metadata["sentiment_prior_mean"])
    )
    point_median = float(artifact["model"].predict(feat_df)[0])
    pred_arr = np.array([point_median], dtype=float)

    method = artifact["interval_method"]
    if method == "mondrian_conformal":
        lo, hi = predict_mondrian_intervals(pred_arr, artifact["calibrator"], lkey)
    elif method == "cqr":
        lo, hi = predict_cqr_intervals(feat_df, artifact["calibrator"], lkey)
    else:
        lo, hi = predict_conformal_intervals(pred_arr, artifact["split_quantiles"][lkey])

    return {
        "point_median": point_median,
        "lower": float(lo[0]),
        "upper": float(hi[0]),
        "nominal": float(level),
        "observed_coverage": float(metadata["observed_coverage"][lvl_str]),
        "q_split_ref": float(artifact["split_quantiles"][lkey]),
        "point_estimate_kind": POINT_ESTIMATE_KIND,
        "feat_df": feat_df,
    }


def nearest_listings(
    artifact: dict[str, Any],
    feat_df: pd.DataFrame,
    k: int = 8,
) -> dict[str, Any]:
    """Retrieve the k nearest listings from training_frame as market context."""
    pipeline = artifact["model"].regressor_
    preprocessor = pipeline.named_steps["preprocessor"]
    query_matrix = np.asarray(preprocessor.transform(feat_df), dtype="float64")

    n_query = min(k, len(artifact["training_frame"]))
    distances, indices = artifact["neighbour_index"].kneighbors(
        query_matrix, n_neighbors=n_query
    )
    pos_list = [int(idx) for idx in indices[0]]
    dist_list = [float(d) for d in distances[0]]

    frame = artifact["training_frame"].iloc[pos_list].copy()
    frame["distance"] = dist_list
    return {
        "indices": pos_list,
        "distances": dist_list,
        "frame": frame,
    }


def reliability_warnings(
    artifact: dict[str, Any],
    inputs: dict[str, Any],
    predicted_price: float,
    level: float = 0.80,
) -> list[dict[str, Any]]:
    """Return measured conditional-coverage shortfall warnings matching query inputs."""
    metadata = artifact["metadata"]
    lvl_str = f"{level:.2f}"
    shortfalls = metadata["segment_shortfalls"].get(lvl_str, [])

    matched_quintile = None
    q_bounds = metadata.get("predicted_quintile_bounds", [])
    for idx, qb in enumerate(q_bounds):
        is_last = idx == len(q_bounds) - 1
        if (idx == 0 and predicted_price < qb["high"]) or (
            is_last and predicted_price >= qb["low"]
        ) or (qb["low"] <= predicted_price < qb["high"]):
            matched_quintile = qb["segment"]
            break

    room_type = str(inputs.get("room_type", ""))
    district = str(inputs.get("neighbourhood_group_cleansed", ""))

    warnings_out: list[dict[str, Any]] = []
    for entry in shortfalls:
        dim = entry["dimension"]
        seg = entry["segment"]
        if (
            (dim == "room_type" and seg == room_type)
            or (dim == "district" and seg == district)
            or (dim == "predicted_quintile" and seg == matched_quintile)
        ):
            warnings_out.append(entry)
    return warnings_out
