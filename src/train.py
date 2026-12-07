"""Nested host-grouped evaluation harness, baseline ladder, and controlled experiments."""

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    DEMAND_OUTCOME_COLS,
    HOST_COL,
    INE_FEATURES,
    MAX_PRICE_SCOPE,
    MIN_SEGMENT_ROWS_PER_FOLD,
    MODELS_DIR,
    N_INNER_SPLITS,
    N_OUTER_SPLITS,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    PROPERTY_TYPE_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
    REVIEW_FEATURES,
    SENTIMENT_FEATURES,
    TARGET_COL,
)
from src.evaluate import (
    aggregate_folds,
    compute_regression_metrics,
    count_shared_hosts,
    outer_group_folds,
    segment_metrics_by_fold,
)
from src.features import (
    ColumnWeighter,
    GroupMedianRegressor,
    build_preprocessor,
    engineer_features,
    safe_expm1,
)


def make_log_ttr(
    model: Any,
    scale_numeric: bool,
    numeric_features: list[str] | None = None,
    binary_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    property_type_features: list[str] | None = None,
) -> TransformedTargetRegressor:
    """Wrap a preprocessor + estimator pipeline with log1p/safe_expm1 target transform."""
    pipe = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    scale_numeric=scale_numeric,
                    numeric_features=numeric_features,
                    binary_features=binary_features,
                    categorical_features=categorical_features,
                    property_type_features=property_type_features,
                ),
            ),
            ("model", model),
        ]
    )
    return TransformedTargetRegressor(
        regressor=pipe,
        func=np.log1p,
        inverse_func=safe_expm1,
        check_inverse=False,
    )


def strip_model_prefix(params: dict[str, Any], prefix: str = "regressor__model__") -> dict[str, Any]:
    """Strip TransformedTargetRegressor/Pipeline prefix from GridSearchCV params."""
    return {
        k[len(prefix) :] if k.startswith(prefix) else k: v
        for k, v in params.items()
    }


def _mode_params(param_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the modal hyperparameter combination across outer folds."""
    if not param_dicts:
        return {}
    keys = sorted(param_dicts[0].keys())
    serialized = [
        tuple((k, repr(d[k])) for k in keys) for d in param_dicts
    ]
    most_common_tuple, _ = Counter(serialized).most_common(1)[0]
    idx = serialized.index(most_common_tuple)
    return dict(param_dicts[idx])


def build_estimator_from_name(
    model_name: str,
    clean_params: dict[str, Any],
    numeric_features: list[str] | None = None,
    binary_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    property_type_features: list[str] | None = None,
) -> Any:
    """Instantiate a clean estimator matching a ladder model name and clean params."""
    if model_name == "HistGBDT_Log":
        model = HistGradientBoostingRegressor(
            early_stopping=False,
            min_samples_leaf=10,
            max_iter=400,
            random_state=RANDOM_STATE,
            **clean_params,
        )
        return make_log_ttr(
            model,
            scale_numeric=False,
            numeric_features=numeric_features,
            binary_features=binary_features,
            categorical_features=categorical_features,
            property_type_features=property_type_features,
        )
    if model_name == "RandomForest_Log":
        model = RandomForestRegressor(
            n_estimators=150,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **clean_params,
        )
        return make_log_ttr(
            model,
            scale_numeric=False,
            numeric_features=numeric_features,
            binary_features=binary_features,
            categorical_features=categorical_features,
            property_type_features=property_type_features,
        )
    if model_name == "KNN_Log_Tuned":
        return make_log_ttr(
            KNeighborsRegressor(**clean_params),
            scale_numeric=True,
            numeric_features=numeric_features,
            binary_features=binary_features,
            categorical_features=categorical_features,
            property_type_features=property_type_features,
        )
    if model_name == "Ridge_Log":
        return make_log_ttr(
            Ridge(**clean_params),
            scale_numeric=True,
            numeric_features=numeric_features,
            binary_features=binary_features,
            categorical_features=categorical_features,
            property_type_features=property_type_features,
        )
    if model_name == "GroupMedian":
        return GroupMedianRegressor()
    return DummyRegressor(strategy="median")


def _resolve_superhost_index(df_tr: pd.DataFrame) -> int:
    """Resolve bin__host_is_superhost_bin index dynamically after add_indicator."""
    prep_probe = build_preprocessor(scale_numeric=True)
    prep_probe.fit(df_tr)
    names = list(prep_probe.get_feature_names_out())
    return names.index("bin__host_is_superhost_bin")


def _build_candidates() -> dict[str, tuple[Any, dict[str, list[Any]], int]]:
    """Define the 7-rung evaluation ladder (estimator, param_grid, n_jobs)."""
    return {
        "GlobalMedian": (DummyRegressor(strategy="median"), {}, 1),
        "GroupMedian": (GroupMedianRegressor(), {}, 1),
        "KNN_Inherited_Replica": (None, {}, 1),
        "Ridge_Log": (
            make_log_ttr(Ridge(), scale_numeric=True),
            {"regressor__model__alpha": [1.0, 10.0, 100.0, 1000.0]},
            -1,
        ),
        "KNN_Log_Tuned": (
            make_log_ttr(KNeighborsRegressor(), scale_numeric=True),
            {
                "regressor__model__n_neighbors": [7, 15, 25, 40],
                "regressor__model__weights": ["uniform", "distance"],
            },
            -1,
        ),
        "RandomForest_Log": (
            make_log_ttr(
                RandomForestRegressor(
                    n_estimators=150, random_state=RANDOM_STATE, n_jobs=1
                ),
                scale_numeric=False,
            ),
            {
                "regressor__model__max_depth": [12, None],
                "regressor__model__min_samples_leaf": [2, 5],
            },
            -1,
        ),
        "HistGBDT_Log": (
            make_log_ttr(
                HistGradientBoostingRegressor(
                    early_stopping=False,
                    min_samples_leaf=10,
                    max_iter=400,
                    random_state=RANDOM_STATE,
                ),
                scale_numeric=False,
            ),
            {
                "regressor__model__learning_rate": [0.03, 0.06],
                "regressor__model__max_leaf_nodes": [31, 63],
            },
            1,
        ),
    }


def _evaluate_fixed_on_splits(
    model_name: str,
    clean_params: dict[str, Any],
    df_raw: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    numeric_features: list[str] | None = None,
    binary_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    property_type_features: list[str] | None = None,
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Evaluate a fixed estimator configuration across splits with per-fold priors."""
    oof_preds = np.full(len(df_raw), np.nan, dtype=float)
    fold_metrics: list[dict[str, float]] = []

    for tr_idx, te_idx in splits:
        tr_raw = df_raw.iloc[tr_idx].reset_index(drop=True)
        te_raw = df_raw.iloc[te_idx].reset_index(drop=True)
        prior = float(tr_raw["score_sentimiento"].dropna().mean())
        df_tr = engineer_features(tr_raw, sentiment_prior_mean=prior)
        df_te = engineer_features(te_raw, sentiment_prior_mean=prior)

        est = build_estimator_from_name(
            model_name=model_name,
            clean_params=clean_params,
            numeric_features=numeric_features,
            binary_features=binary_features,
            categorical_features=categorical_features,
            property_type_features=property_type_features,
        )
        est.fit(df_tr, df_tr[TARGET_COL].astype(float))
        preds = est.predict(df_te)
        oof_preds[te_idx] = preds
        fold_metrics.append(
            compute_regression_metrics(df_te[TARGET_COL].astype(float), preds)
        )

    return fold_metrics, oof_preds


def _run_e4_superhost_weight(
    df_universe: pd.DataFrame,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """E4: Measure MAE and retrieved neighbour flag concentration for weight 0/1/2."""
    factors = [0.0, 1.0, 2.0]
    results_by_factor: list[dict[str, Any]] = []

    for factor in factors:
        fold_metrics: list[dict[str, float]] = []
        fold_same_flag_shares: list[float] = []
        fold_baseline_shares: list[float] = []

        for tr_idx, te_idx in outer_splits:
            tr_raw = df_universe.iloc[tr_idx].reset_index(drop=True)
            te_raw = df_universe.iloc[te_idx].reset_index(drop=True)
            prior = float(tr_raw["score_sentimiento"].dropna().mean())
            df_tr = engineer_features(tr_raw, sentiment_prior_mean=prior)
            df_te = engineer_features(te_raw, sentiment_prior_mean=prior)

            super_idx = _resolve_superhost_index(df_tr)
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    ("weighter", ColumnWeighter(feature_index=super_idx, factor=factor)),
                    ("model", KNeighborsRegressor(n_neighbors=7, weights="distance")),
                ]
            )
            est = TransformedTargetRegressor(
                regressor=pipe, func=np.log1p, inverse_func=safe_expm1, check_inverse=False
            )
            est.fit(df_tr, df_tr[TARGET_COL].astype(float))
            preds = est.predict(df_te)
            fold_metrics.append(
                compute_regression_metrics(df_te[TARGET_COL].astype(float), preds)
            )

            # Query 7 neighbours to measure superhost flag filtering effect
            fitted_pipe = est.regressor_
            x_te_trans = fitted_pipe.named_steps["weighter"].transform(
                fitted_pipe.named_steps["preprocessor"].transform(df_te)
            )
            _, nbr_idx = fitted_pipe.named_steps["model"].kneighbors(x_te_trans, n_neighbors=7)
            tr_flags = df_tr["host_is_superhost_bin"].to_numpy()
            te_flags = df_te["host_is_superhost_bin"].to_numpy()
            same_shares = (tr_flags[nbr_idx] == te_flags[:, None]).mean(axis=1)
            fold_same_flag_shares.append(float(np.mean(same_shares) * 100.0))

            p_super = float(np.mean(tr_flags))
            te_super_rate = float(np.mean(te_flags))
            baseline_share = te_super_rate * p_super + (1.0 - te_super_rate) * (1.0 - p_super)
            fold_baseline_shares.append(baseline_share * 100.0)

        agg = aggregate_folds(fold_metrics)
        results_by_factor.append(
            {
                "factor": factor,
                "metrics": agg,
                "same_flag_share_mean_pct": float(np.mean(fold_same_flag_shares)),
                "same_flag_share_std_pct": float(np.std(fold_same_flag_shares, ddof=1)),
                "indifferent_baseline_pct": float(np.mean(fold_baseline_shares)),
            }
        )

    return {"factors": results_by_factor}


def run_evaluation_harness(
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Execute the full nested GroupKFold evaluation harness and experiments."""
    t_start = time.perf_counter()
    eval_dir = reports_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_parquet(processed_dir / "listings_clean.parquet")
    df_all = df_all.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    df_universe = df_all[df_all[TARGET_COL] <= MAX_PRICE_SCOPE].copy().reset_index(drop=True)

    host_counts = df_universe.groupby(HOST_COL)["id"].transform("count")
    multi_host_rows = int((host_counts > 1).sum())
    max_host_listings = int(df_universe.groupby(HOST_COL).size().max())

    print(
        f"Universe (price <= {MAX_PRICE_SCOPE:.0f}): {len(df_universe)}/{len(df_all)} rows | "
        f"distinct hosts={df_universe[HOST_COL].nunique()} | multi-host rows={multi_host_rows}",
        flush=True,
    )

    outer_splits = outer_group_folds(df_universe, n_splits=N_OUTER_SPLITS, group_col=HOST_COL)
    inner_gkf = GroupKFold(n_splits=N_INNER_SPLITS)

    candidates = _build_candidates()
    ladder_fold_metrics: dict[str, list[dict[str, float]]] = {k: [] for k in candidates}
    ladder_chosen_params: dict[str, list[dict[str, Any]]] = {k: [] for k in candidates}
    ladder_oof_preds: dict[str, np.ndarray] = {
        k: np.full(len(df_universe), np.nan, dtype=float) for k in candidates
    }

    for fold_id, (tr_idx, te_idx) in enumerate(outer_splits):
        print(f"Outer fold {fold_id + 1}/{N_OUTER_SPLITS}...", flush=True)
        tr_raw = df_universe.iloc[tr_idx].reset_index(drop=True)
        te_raw = df_universe.iloc[te_idx].reset_index(drop=True)

        prior = float(tr_raw["score_sentimiento"].dropna().mean())
        df_tr = engineer_features(tr_raw, sentiment_prior_mean=prior)
        df_te = engineer_features(te_raw, sentiment_prior_mean=prior)
        y_tr = df_tr[TARGET_COL].astype(float)
        y_te = df_te[TARGET_COL].astype(float)

        for name, (base_est, param_grid, n_jobs) in candidates.items():
            if name == "KNN_Inherited_Replica":
                super_idx = _resolve_superhost_index(df_tr)
                est = Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor(scale_numeric=True)),
                        ("weighter", ColumnWeighter(feature_index=super_idx, factor=2.0)),
                        ("model", KNeighborsRegressor(n_neighbors=7, weights="distance")),
                    ]
                )
                est.fit(df_tr, y_tr)
                preds = est.predict(df_te)
                chosen = {"n_neighbors": 7, "weights": "distance", "superhost_factor": 2.0}
            elif param_grid:
                search = GridSearchCV(
                    estimator=clone(base_est),
                    param_grid=param_grid,
                    scoring="neg_mean_absolute_error",
                    cv=inner_gkf,
                    n_jobs=n_jobs,
                    refit=True,
                )
                search.fit(df_tr, y_tr, groups=df_tr[HOST_COL])
                preds = search.best_estimator_.predict(df_te)
                chosen = strip_model_prefix(search.best_params_)
            else:
                est = clone(base_est)
                est.fit(df_tr, y_tr)
                preds = est.predict(df_te)
                chosen = {}

            ladder_oof_preds[name][te_idx] = preds
            ladder_fold_metrics[name].append(compute_regression_metrics(y_te, preds))
            ladder_chosen_params[name].append(chosen)

    ladder_summary: dict[str, dict[str, Any]] = {}
    for name in candidates:
        ladder_summary[name] = {
            "metrics": aggregate_folds(ladder_fold_metrics[name]),
            "chosen_params_per_fold": ladder_chosen_params[name],
            "modal_params": _mode_params(ladder_chosen_params[name]),
        }

    ranked = sorted(
        ladder_summary.keys(), key=lambda m: ladder_summary[m]["metrics"]["mae"]["mean"]
    )
    champion_name = ranked[0]
    runner_up_name = ranked[1]
    champ_mae = ladder_summary[champion_name]["metrics"]["mae"]["mean"]
    champ_std = ladder_summary[champion_name]["metrics"]["mae"]["std"]
    runner_mae = ladder_summary[runner_up_name]["metrics"]["mae"]["mean"]
    gap_to_runner = runner_mae - champ_mae
    headline_comparison = (
        f"{champion_name} achieves the lowest mean MAE ({champ_mae:.2f} ± {champ_std:.2f} EUR) vs. "
        f"{runner_up_name} ({runner_mae:.2f} EUR); gap of {gap_to_runner:.2f} EUR is "
        + (
            "smaller than one fold-level std, so the two are not statistically distinguishable on MAE alone."
            if gap_to_runner < champ_std
            else "larger than one fold-level std."
        )
    )

    champ_params = ladder_summary[champion_name]["modal_params"]
    print(f"Champion: {champion_name} | fixed params: {champ_params}", flush=True)

    # Spatial stress test: GroupKFold(5) on neighbourhood_cleansed
    print("Running spatial stress & experiments E1-E4...", flush=True)
    spatial_splits = outer_group_folds(
        df_universe, n_splits=N_OUTER_SPLITS, group_col="neighbourhood_cleansed"
    )
    spatial_folds, _ = _evaluate_fixed_on_splits(
        champion_name, champ_params, df_universe, spatial_splits
    )

    # E1: Shuffled KFold vs grouped host_id KFold
    kf_shuf = KFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    shuffled_splits = list(kf_shuf.split(df_universe))
    shared_hosts_per_fold = [
        count_shared_hosts(df_universe, tr, te, HOST_COL) for tr, te in shuffled_splits
    ]
    champ_grouped_folds, _ = _evaluate_fixed_on_splits(
        champion_name, champ_params, df_universe, outer_splits
    )
    champ_shuffled_folds, _ = _evaluate_fixed_on_splits(
        champion_name, champ_params, df_universe, shuffled_splits
    )
    grouped_agg = aggregate_folds(champ_grouped_folds)
    shuffled_agg = aggregate_folds(champ_shuffled_folds)
    e1_delta_mae = shuffled_agg["mae"]["mean"] - grouped_agg["mae"]["mean"]

    # E2: Demand-outcome features added (reverse causality check)
    e2_folds, _ = _evaluate_fixed_on_splits(
        champion_name,
        champ_params,
        df_universe,
        outer_splits,
        numeric_features=list(NUMERIC_FEATURES) + list(DEMAND_OUTCOME_COLS),
    )
    e2_paired_deltas = [
        {"mae_delta": e2["mae"] - base["mae"]}
        for e2, base in zip(e2_folds, champ_grouped_folds)
    ]

    # E3: Untrimmed universe (including > 1000 EUR/night)
    untrimmed_splits = outer_group_folds(
        df_all, n_splits=N_OUTER_SPLITS, group_col=HOST_COL
    )
    e3_folds, _ = _evaluate_fixed_on_splits(
        champion_name, champ_params, df_all, untrimmed_splits
    )

    # E4: Superhost weight experiment
    e4_res = _run_e4_superhost_weight(df_universe, outer_splits)

    # 5-variant Ablation Study
    print("Running 5-variant ablation study...", flush=True)
    ablation_specs: dict[str, tuple[list[str], list[str]]] = {
        "core_only": (
            [
                c
                for c in NUMERIC_FEATURES
                if c not in INE_FEATURES + REVIEW_FEATURES + SENTIMENT_FEATURES
            ],
            [c for c in BINARY_FEATURES if c not in REVIEW_FEATURES],
        ),
        "core_plus_ine": (
            [
                c
                for c in NUMERIC_FEATURES
                if c not in REVIEW_FEATURES + SENTIMENT_FEATURES
            ],
            [c for c in BINARY_FEATURES if c not in REVIEW_FEATURES],
        ),
        "core_plus_reviews": (
            [
                c
                for c in NUMERIC_FEATURES
                if c not in INE_FEATURES + SENTIMENT_FEATURES
            ],
            list(BINARY_FEATURES),
        ),
        "core_plus_reviews_plus_sentiment": (
            [c for c in NUMERIC_FEATURES if c not in INE_FEATURES],
            list(BINARY_FEATURES),
        ),
        "full_model": (
            list(NUMERIC_FEATURES),
            list(BINARY_FEATURES),
        ),
    }

    ablation_fold_data: dict[str, list[dict[str, float]]] = {}
    for vname, (num_cols, bin_cols) in ablation_specs.items():
        v_folds, _ = _evaluate_fixed_on_splits(
            champion_name,
            champ_params,
            df_universe,
            outer_splits,
            numeric_features=num_cols,
            binary_features=bin_cols,
            categorical_features=list(CATEGORICAL_FEATURES),
            property_type_features=list(PROPERTY_TYPE_FEATURES),
        )
        ablation_fold_data[vname] = v_folds

    core_folds = ablation_fold_data["core_only"]
    ablation_results: dict[str, Any] = {}
    for vname, v_folds in ablation_fold_data.items():
        paired = [
            {"mae": vf["mae"] - cf["mae"], "mdape": vf["mdape"] - cf["mdape"]}
            for vf, cf in zip(v_folds, core_folds)
        ]
        ablation_results[vname] = {
            "metrics": aggregate_folds(v_folds),
            "delta_vs_core": aggregate_folds(paired),
        }

    # Segment breakdown on Champion OOF predictions
    champ_oof = ladder_oof_preds[champion_name]
    y_univ = df_universe[TARGET_COL].to_numpy(dtype=float)
    fold_test_indices = [te for _, te in outer_splits]

    q_edges = np.quantile(y_univ, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    q_labels = [
        f"Q{i + 1} ({q_edges[i]:.0f}-{q_edges[i + 1]:.0f} EUR)" for i in range(5)
    ]
    df_seg = df_universe.copy()
    df_seg["price_quintile"] = pd.qcut(y_univ, q=5, labels=q_labels).astype(str)

    segments = {
        "by_district": segment_metrics_by_fold(
            df_seg, y_univ, champ_oof, fold_test_indices, "neighbourhood_group_cleansed",
            min_rows_per_fold=MIN_SEGMENT_ROWS_PER_FOLD,
        ),
        "by_room_type": segment_metrics_by_fold(
            df_seg, y_univ, champ_oof, fold_test_indices, "room_type",
            min_rows_per_fold=MIN_SEGMENT_ROWS_PER_FOLD,
        ),
        "by_price_quintile": segment_metrics_by_fold(
            df_seg, y_univ, champ_oof, fold_test_indices, "price_quintile",
            min_rows_per_fold=MIN_SEGMENT_ROWS_PER_FOLD,
        ),
    }

    runtime_sec = float(time.perf_counter() - t_start)
    payload: dict[str, Any] = {
        "universe": {
            "total_clean_rows": int(len(df_all)),
            "max_price_scope": MAX_PRICE_SCOPE,
            "excluded_tail_rows": int(len(df_all) - len(df_universe)),
            "universe_rows": int(len(df_universe)),
            "min_price_eur": float(df_universe[TARGET_COL].min()),
            "max_price_eur": float(df_universe[TARGET_COL].max()),
            "distinct_hosts": int(df_universe[HOST_COL].nunique()),
            "multi_host_rows": multi_host_rows,
            "max_listings_per_host": max_host_listings,
        },
        "protocol": {
            "outer_cv": f"GroupKFold({N_OUTER_SPLITS}) on {HOST_COL}",
            "inner_cv": f"GroupKFold({N_INNER_SPLITS}) on {HOST_COL}",
            "target_transform": "log1p / safe_expm1 (conditional median)",
            "seed": RANDOM_STATE,
        },
        "ladder": ladder_summary,
        "champion_model": champion_name,
        "champion_fixed_params": champ_params,
        "runner_up_model": runner_up_name,
        "headline_comparison": headline_comparison,
        "experiments": {
            "spatial_stress": {
                "protocol": f"GroupKFold({N_OUTER_SPLITS}) on neighbourhood_cleansed",
                "metrics": aggregate_folds(spatial_folds),
            },
            "E1_shuffled_vs_grouped": {
                "grouped": grouped_agg,
                "shuffled": shuffled_agg,
                "delta_mae_shuffled_minus_grouped": float(e1_delta_mae),
                "shared_hosts_per_fold_shuffled": shared_hosts_per_fold,
            },
            "E2_demand_outcomes": {
                "excluded_cols": DEMAND_OUTCOME_COLS,
                "metrics": aggregate_folds(e2_folds),
                "delta_vs_champion": aggregate_folds(e2_paired_deltas),
                "note": "Reverse causality shortcut — excluded from production features.",
            },
            "E3_no_trim": {
                "rows": int(len(df_all)),
                "max_price_eur": float(df_all[TARGET_COL].max()),
                "metrics": aggregate_folds(e3_folds),
            },
            "E4_superhost_weight": e4_res,
        },
        "ablation": ablation_results,
        "segments": segments,
        "runtime_seconds": runtime_sec,
    }

    out_path = eval_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Remove obsolete benchmark/ablation JSON files from models/
    for old_file in ("benchmark_results.json", "ablation_results.json"):
        old_path = models_dir / old_file
        if old_path.exists():
            old_path.unlink()

    print("\n=== Nested GroupKFold(host_id) Ladder ===")
    for name in candidates:
        m = ladder_summary[name]["metrics"]
        tag = "*" if name == champion_name else " "
        print(
            f"{tag}{name:<22} | MAE={m['mae']['mean']:.2f}±{m['mae']['std']:.2f} | "
            f"MdAPE={m['mdape']['mean']:.2f}% | R2={m['r2']['mean']:.3f}"
        )
    print(f"\nSaved evaluation report to {out_path} in {runtime_sec:.1f}s", flush=True)
    return payload


if __name__ == "__main__":
    run_evaluation_harness()
