"""Build, verify, and persist the single production artifact `models/tasador.joblib`."""

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import NearestNeighbors

from src.config import (
    ARTIFACT_PATH,
    CALIBRATION_HOST_FRACTION,
    HOST_COL,
    MAX_PRICE_SCOPE,
    MODELS_DIR,
    MONDRIAN_BINS,
    MONDRIAN_MIN_BIN,
    N_INNER_SPLITS,
    NOMINAL_LEVELS,
    PROCESSED_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SEGMENT_WARNING_PP,
    TARGET_COL,
)
from src.evaluate import host_calibration_split
from src.explain import compute_global_shap
from src.features import engineer_features
from src.train import _build_candidates, strip_model_prefix
from src.uncertainty import (
    fit_cqr_calibrator,
    fit_log_conformal_quantiles,
    fit_mondrian_calibrator,
)

TRAINING_FRAME_COLS: list[str] = [
    "id",
    "host_id",
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "room_type",
    "property_type",
    "price",
    "accommodates",
    "bedrooms",
    "bathrooms_num",
    "minimum_nights",
    "renta_media_ine",
    "host_listings_count",
    "number_of_reviews",
    "review_scores_rating",
    "sentiment_bayesian",
    "latitude",
    "longitude",
]

DOMAIN_NUMERIC_COLS: list[str] = [
    "accommodates",
    "bedrooms",
    "bathrooms_num",
    "minimum_nights",
    "review_scores_rating",
    "host_listings_count",
    "number_of_reviews",
    "score_sentimiento",
]


def _build_input_domain(df_proper: pd.DataFrame) -> dict[str, Any]:
    """Summarize valid training-time input ranges and categories for serving UI."""
    numeric_bounds: dict[str, dict[str, float]] = {}
    for col in DOMAIN_NUMERIC_COLS:
        series = pd.to_numeric(df_proper[col], errors="coerce").dropna()
        if series.empty:
            numeric_bounds[col] = {"min": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
        else:
            numeric_bounds[col] = {
                "min": float(series.min()),
                "p50": float(series.median()),
                "p90": float(series.quantile(0.90)),
                "max": float(series.max()),
            }

    top_ptypes = (
        df_proper["property_type"]
        .astype(str)
        .value_counts()
        .head(10)
        .index.tolist()
    )
    return {
        "numeric": numeric_bounds,
        "room_types": sorted(df_proper["room_type"].astype(str).unique().tolist()),
        "districts": sorted(
            df_proper["neighbourhood_group_cleansed"].astype(str).unique().tolist()
        ),
        "property_types": top_ptypes,
        "property_type_other": "Other",
    }


def _extract_shortfalls(unc_report: dict[str, Any], chosen_method: str) -> dict[str, list[dict[str, Any]]]:
    """Collect segments whose conditional coverage lags nominal by > SEGMENT_WARNING_PP."""
    shortfalls: dict[str, list[dict[str, Any]]] = {}
    method_block = unc_report["methods"][chosen_method]
    for lvl in NOMINAL_LEVELS:
        lvl_str = f"{lvl:.2f}"
        cond = method_block[lvl_str]["conditional"]
        entries: list[dict[str, Any]] = []
        for group_key, dim_name in (
            ("by_room_type", "room_type"),
            ("by_district", "district"),
            ("by_predicted_quintile", "predicted_quintile"),
        ):
            for row in cond[group_key]:
                if float(row["shortfall_pp"]) > SEGMENT_WARNING_PP:
                    entries.append(
                        {
                            "dimension": dim_name,
                            "segment": row["segment"],
                            "rows": int(row["rows"]),
                            "label": row["label"],
                            "coverage_mean": float(row["coverage_mean"]),
                            "shortfall_pp": float(row["shortfall_pp"]),
                        }
                    )
        shortfalls[lvl_str] = entries
    return shortfalls


def _extract_quintile_bounds(unc_report: dict[str, Any], chosen_method: str) -> list[dict[str, Any]]:
    """Parse predicted-price quintile labels into numeric bounds for runtime matching."""
    rows = unc_report["methods"][chosen_method]["0.90"]["conditional"]["by_predicted_quintile"]
    bounds: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: r["segment"]):
        seg = str(row["segment"])
        inside = seg.split("(")[1].split("EUR")[0].strip()
        lo_str, hi_str = inside.split("-")
        bounds.append(
            {
                "segment": seg,
                "low": float(lo_str),
                "high": float(hi_str),
            }
        )
    return bounds


def build_production_artifact(
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
    artifact_path: Path = ARTIFACT_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Fit proper-train-only Champion model, calibrate interval method, and save artifact."""
    eval_report = json.loads(
        (reports_dir / "evaluation" / "results.json").read_text(encoding="utf-8")
    )
    unc_report = json.loads(
        (reports_dir / "uncertainty" / "results.json").read_text(encoding="utf-8")
    )
    barrios_ref = json.loads(
        (processed_dir / "barrios_reference.json").read_text(encoding="utf-8")
    )

    df_all = pd.read_parquet(processed_dir / "listings_clean.parquet").dropna(
        subset=[TARGET_COL]
    )
    df_universe = (
        df_all[df_all[TARGET_COL] <= MAX_PRICE_SCOPE].copy().reset_index(drop=True)
    )

    champion_name = str(eval_report["champion_model"])
    chosen_method = str(unc_report["chosen_method"])

    # Consistency gate before fitting/saving
    failures: list[str] = []
    if champion_name != unc_report["champion_model"]:
        failures.append(
            f"Champion mismatch: eval={champion_name} vs unc={unc_report['champion_model']}"
        )
    if len(df_universe) != int(eval_report["universe"]["universe_rows"]):
        failures.append(
            f"Universe mismatch vs eval: {len(df_universe)} vs {eval_report['universe']['universe_rows']}"
        )
    if len(df_universe) != int(unc_report["universe_rows"]):
        failures.append(
            f"Universe mismatch vs unc: {len(df_universe)} vs {unc_report['universe_rows']}"
        )
    if chosen_method not in {"split_conformal", "mondrian_conformal", "cqr"}:
        failures.append(f"Invalid chosen interval method: {chosen_method}")
    if failures:
        for msg in failures:
            print(f"CONSISTENCY CHECK FAILED: {msg}", file=sys.stderr)
        sys.exit(1)

    # Host-grouped 75/25 proper-train / calibration split (never refit on 100%)
    proper_idx, cal_idx = host_calibration_split(
        df_universe,
        frac=CALIBRATION_HOST_FRACTION,
        seed=RANDOM_STATE,
        group_col=HOST_COL,
    )
    proper_raw = df_universe.iloc[proper_idx].reset_index(drop=True)
    cal_raw = df_universe.iloc[cal_idx].reset_index(drop=True)

    prior = float(proper_raw["score_sentimiento"].dropna().mean())
    df_proper = engineer_features(proper_raw, sentiment_prior_mean=prior)
    df_cal = engineer_features(cal_raw, sentiment_prior_mean=prior)
    y_proper = df_proper[TARGET_COL].to_numpy(dtype=float)
    y_cal = df_cal[TARGET_COL].to_numpy(dtype=float)

    print(
        f"Tuning {champion_name} on proper-train ({len(df_proper)} rows; "
        f"calibration={len(df_cal)} rows)...",
        flush=True,
    )
    candidates = _build_candidates()
    base_est, param_grid, n_jobs = candidates[champion_name]
    if param_grid:
        search = GridSearchCV(
            estimator=clone(base_est),
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=N_INNER_SPLITS),
            n_jobs=n_jobs,
            refit=True,
        )
        search.fit(df_proper, y_proper, groups=df_proper[HOST_COL])
        best_est = search.best_estimator_
        tuned_params = strip_model_prefix(search.best_params_)
    else:
        best_est = clone(base_est)
        best_est.fit(df_proper, y_proper)
        tuned_params = {}

    proper_preds = best_est.predict(df_proper)
    cal_preds = best_est.predict(df_cal)

    alphas = tuple(round(1.0 - lvl, 4) for lvl in NOMINAL_LEVELS)
    split_quantiles = fit_log_conformal_quantiles(y_cal, cal_preds, alphas=alphas)

    if chosen_method == "mondrian_conformal":
        calibrator: Any = fit_mondrian_calibrator(
            proper_preds,
            y_cal,
            cal_preds,
            alphas=alphas,
            n_bins=MONDRIAN_BINS,
            min_bin_size=MONDRIAN_MIN_BIN,
        )
    elif chosen_method == "cqr":
        calibrator = fit_cqr_calibrator(
            df_proper,
            y_proper,
            df_cal,
            y_cal,
            tuned_params,
            alphas=alphas,
        )
    else:
        calibrator = dict(split_quantiles)

    # Aligned comparables index built strictly from proper-train preprocessor output
    training_frame = df_proper[TRAINING_FRAME_COLS].copy().reset_index(drop=True)
    preprocessor = best_est.regressor_.named_steps["preprocessor"]
    train_matrix = np.asarray(preprocessor.transform(df_proper), dtype="float64")
    neighbour_index = NearestNeighbors(n_neighbors=8, metric="euclidean")
    neighbour_index.fit(train_matrix)

    global_shap_top15 = compute_global_shap({"model": best_est}, df_cal, max_samples=500)[:15]

    observed_coverage = {
        f"{lvl:.2f}": float(
            unc_report["methods"][chosen_method][f"{lvl:.2f}"]["marginal"]["coverage"]["mean"]
        )
        for lvl in NOMINAL_LEVELS
    }
    observed_coverage_std = {
        f"{lvl:.2f}": float(
            unc_report["methods"][chosen_method][f"{lvl:.2f}"]["marginal"]["coverage"]["std"]
        )
        for lvl in NOMINAL_LEVELS
    }

    metadata: dict[str, Any] = {
        "version": "2.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": RANDOM_STATE,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "universe_rows": int(len(df_universe)),
        "proper_train_rows": int(len(df_proper)),
        "calibration_rows": int(len(df_cal)),
        "max_price_scope": MAX_PRICE_SCOPE,
        "min_price_scope": float(df_universe[TARGET_COL].min()),
        "champion_model": champion_name,
        "tuned_params": tuned_params,
        "point_estimate_kind": "conditional_median",
        "sentiment_prior_mean": prior,
        "interval_method": chosen_method,
        "nominal_levels": list(NOMINAL_LEVELS),
        "observed_coverage": observed_coverage,
        "observed_coverage_std": observed_coverage_std,
        "segment_shortfalls": _extract_shortfalls(unc_report, chosen_method),
        "predicted_quintile_bounds": _extract_quintile_bounds(unc_report, chosen_method),
        "oof_accuracy": eval_report["ladder"][champion_name]["metrics"],
        "input_domain": _build_input_domain(df_proper),
        "global_shap_top15": global_shap_top15,
    }

    artifact: dict[str, Any] = {
        "model": best_est,
        "interval_method": chosen_method,
        "calibrator": calibrator,
        "split_quantiles": split_quantiles,
        "training_frame": training_frame,
        "neighbour_index": neighbour_index,
        "barrios_reference": barrios_ref,
        "metadata": metadata,
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)

    # Remove obsolete single-model phase-2 artifacts
    for old_file in ("champion_pipeline.joblib", "knn_comparables.joblib"):
        old_path = models_dir / old_file
        if old_path.exists():
            old_path.unlink()

    print(
        f"Saved production artifact {artifact_path} | champion={champion_name} | "
        f"interval={chosen_method} | proper={len(df_proper)} | cal={len(df_cal)}",
        flush=True,
    )
    return artifact


if __name__ == "__main__":
    build_production_artifact()
