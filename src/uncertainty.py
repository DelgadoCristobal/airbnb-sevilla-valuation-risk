"""Conformal uncertainty evaluation: Inherited +-15%, Split, Mondrian, and CQR."""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CALIBRATION_HOST_FRACTION,
    HOST_COL,
    MAX_PRICE_SCOPE,
    MIN_SEGMENT_ROWS_PER_FOLD,
    MODELS_DIR,
    MONDRIAN_BINS,
    MONDRIAN_MIN_BIN,
    N_OUTER_SPLITS,
    NOMINAL_LEVELS,
    PROCESSED_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from src.evaluate import aggregate_folds, count_shared_hosts, host_calibration_split, outer_group_folds
from src.features import build_preprocessor, engineer_features, safe_expm1
from src.train import build_estimator_from_name

# Inherited heuristic band factors live ONLY here for benchmarking against conformal methods
INHERITED_LOWER_FACTOR: float = 0.85
INHERITED_UPPER_FACTOR: float = 1.15

PRICE_TIER_BINS: list[float] = [0.0, 80.0, 150.0, 300.0, float("inf")]
PRICE_TIER_LABELS: list[str] = ["<80 EUR", "80-150 EUR", "150-300 EUR", ">300 EUR"]


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample conformal quantile ceil((n+1)*(1-alpha))/n."""
    n = len(scores)
    if n == 0:
        return 0.0
    rank_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / n)
    return float(np.quantile(scores, rank_level, method="higher"))


def fit_log_conformal_quantiles(
    y_cal_true: np.ndarray | pd.Series,
    y_cal_pred: np.ndarray | pd.Series,
    alphas: tuple[float, ...] = (0.20, 0.10),
) -> dict[str, float]:
    """Fit finite-sample Split Conformal quantiles on log1p absolute residuals."""
    yt = np.log1p(np.maximum(np.asarray(y_cal_true, dtype=float), 0.0))
    yp = np.log1p(np.maximum(np.asarray(y_cal_pred, dtype=float), 0.0))
    scores = np.abs(yt - yp)

    quantiles: dict[str, float] = {}
    for alpha in alphas:
        level_pct = int(round((1.0 - alpha) * 100))
        quantiles[f"q_{level_pct}"] = _finite_sample_quantile(scores, alpha)
    return quantiles


def predict_conformal_intervals(
    y_pred: np.ndarray | pd.Series | float,
    q_log: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert point EUR predictions and a log-space conformal radius to EUR bounds."""
    pred_arr = np.asarray(y_pred, dtype=float)
    pred_log = np.log1p(np.maximum(pred_arr, 0.0))
    lower = np.maximum(0.0, safe_expm1(pred_log - q_log))
    upper = safe_expm1(pred_log + q_log)
    return lower, upper


def fit_mondrian_calibrator(
    y_proper_pred: np.ndarray,
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    alphas: tuple[float, ...] = (0.20, 0.10),
    n_bins: int = MONDRIAN_BINS,
    min_bin_size: int = MONDRIAN_MIN_BIN,
) -> dict[str, Any]:
    """Fit Mondrian conformal quantiles binned by predicted-price deciles."""
    interior_edges = np.quantile(
        np.asarray(y_proper_pred, dtype=float),
        np.linspace(0.0, 1.0, n_bins + 1)[1:-1],
    )
    # Deduplicate identical edges while keeping monotonicity
    interior_edges = np.unique(interior_edges)
    cal_bins = np.digitize(np.asarray(y_cal_pred, dtype=float), interior_edges)

    yt = np.log1p(np.maximum(np.asarray(y_cal_true, dtype=float), 0.0))
    yp = np.log1p(np.maximum(np.asarray(y_cal_pred, dtype=float), 0.0))
    scores = np.abs(yt - yp)

    n_actual_bins = len(interior_edges) + 1
    levels_data: dict[str, dict[str, Any]] = {}
    for alpha in alphas:
        level_pct = int(round((1.0 - alpha) * 100))
        pooled_q = _finite_sample_quantile(scores, alpha)
        bin_quantiles: list[float] = []
        fallbacks = 0
        for b in range(n_actual_bins):
            b_scores = scores[cal_bins == b]
            n_b = len(b_scores)
            needed_k = int(np.ceil((n_b + 1) * (1.0 - alpha)))
            if n_b >= min_bin_size and 1 <= needed_k <= n_b:
                bin_quantiles.append(_finite_sample_quantile(b_scores, alpha))
            else:
                bin_quantiles.append(pooled_q)
                fallbacks += 1
        levels_data[f"q_{level_pct}"] = {
            "pooled_q": pooled_q,
            "bin_quantiles": bin_quantiles,
            "fallbacks": fallbacks,
        }

    return {
        "interior_edges": interior_edges.tolist(),
        "n_bins": n_actual_bins,
        "levels": levels_data,
    }


def predict_mondrian_intervals(
    y_pred: np.ndarray | float,
    calibrator: dict[str, Any],
    level_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict multiplicative EUR intervals using Mondrian per-bin quantiles."""
    pred_arr = np.atleast_1d(np.asarray(y_pred, dtype=float))
    edges = np.asarray(calibrator["interior_edges"], dtype=float)
    bins = np.digitize(pred_arr, edges)
    bin_qs = np.asarray(calibrator["levels"][level_key]["bin_quantiles"], dtype=float)
    q_per_row = bin_qs[bins]

    pred_log = np.log1p(np.maximum(pred_arr, 0.0))
    lower = np.maximum(0.0, safe_expm1(pred_log - q_per_row))
    upper = safe_expm1(pred_log + q_per_row)
    return lower, upper


def fit_cqr_calibrator(
    df_proper: pd.DataFrame,
    y_proper: np.ndarray,
    df_cal: pd.DataFrame,
    y_cal: np.ndarray,
    champion_params: dict[str, Any],
    alphas: tuple[float, ...] = (0.20, 0.10),
) -> dict[str, Any]:
    """Fit log-space Conformalized Quantile Regression (CQR) for each nominal level."""
    y_proper_log = np.log1p(np.maximum(np.asarray(y_proper, dtype=float), 0.0))
    y_cal_log = np.log1p(np.maximum(np.asarray(y_cal, dtype=float), 0.0))

    hgb_base = {
        k: v
        for k, v in champion_params.items()
        if k in {"learning_rate", "max_leaf_nodes", "min_samples_leaf", "max_iter", "l2_regularization"}
    }
    hgb_base.setdefault("min_samples_leaf", 10)
    hgb_base.setdefault("max_iter", 400)

    cqr_models: dict[str, dict[str, Any]] = {}
    for alpha in alphas:
        level_pct = int(round((1.0 - alpha) * 100))
        q_low = alpha / 2.0
        q_high = 1.0 - alpha / 2.0

        pipe_lo = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=q_low,
                        early_stopping=False,
                        random_state=RANDOM_STATE,
                        **hgb_base,
                    ),
                ),
            ]
        )
        pipe_hi = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=q_high,
                        early_stopping=False,
                        random_state=RANDOM_STATE,
                        **hgb_base,
                    ),
                ),
            ]
        )
        pipe_lo.fit(df_proper, y_proper_log)
        pipe_hi.fit(df_proper, y_proper_log)

        raw_lo = pipe_lo.predict(df_cal)
        raw_hi = pipe_hi.predict(df_cal)
        cal_lo = np.minimum(raw_lo, raw_hi)
        cal_hi = np.maximum(raw_lo, raw_hi)

        scores = np.maximum(cal_lo - y_cal_log, y_cal_log - cal_hi)
        q_corr = _finite_sample_quantile(scores, alpha)
        cqr_models[f"q_{level_pct}"] = {
            "pipe_lo": pipe_lo,
            "pipe_hi": pipe_hi,
            "q_corr": q_corr,
        }

    return cqr_models


def predict_cqr_intervals(
    df_query: pd.DataFrame,
    cqr_models: dict[str, Any],
    level_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict EUR CQR intervals enforcing lo <= hi."""
    entry = cqr_models[level_key]
    raw_lo = entry["pipe_lo"].predict(df_query)
    raw_hi = entry["pipe_hi"].predict(df_query)
    lo_log = np.minimum(raw_lo, raw_hi) - entry["q_corr"]
    hi_log = np.maximum(raw_lo, raw_hi) + entry["q_corr"]

    lower = np.maximum(0.0, safe_expm1(lo_log))
    upper = safe_expm1(hi_log)
    upper = np.maximum(lower, upper)
    return lower, upper


def _interval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    """Compute empirical coverage, width stats, and width/prediction ratio."""
    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower
    safe_pred = np.where(y_pred > 0, y_pred, np.nan)
    return {
        "coverage": float(np.mean(covered)),
        "mean_width_eur": float(np.mean(widths)),
        "median_width_eur": float(np.median(widths)),
        "width_over_pred_pct": float(np.nanmean((widths / safe_pred) * 100.0)),
    }


def _segment_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    seg_values: pd.Series | np.ndarray,
    fold_test_indices: list[np.ndarray],
    nominal: float,
    min_rows_per_fold: int = MIN_SEGMENT_ROWS_PER_FOLD,
) -> list[dict[str, Any]]:
    """Compute fold-averaged conditional coverage and shortfall pp per segment."""
    covered = (y_true >= lower) & (y_true <= upper)
    seg_arr = pd.Series(seg_values).astype(str).reset_index(drop=True)
    rows_out: list[dict[str, Any]] = []

    for seg in sorted(seg_arr.unique()):
        seg_mask = (seg_arr == seg).to_numpy()
        total_rows = int(np.sum(seg_mask))
        pooled_cov = float(np.mean(covered[seg_mask]))

        fold_covs: list[float] = []
        for f_idx in fold_test_indices:
            f_mask = np.zeros(len(y_true), dtype=bool)
            f_mask[f_idx] = True
            comb = seg_mask & f_mask
            if int(np.sum(comb)) >= min_rows_per_fold:
                fold_covs.append(float(np.mean(covered[comb])))

        if fold_covs:
            cov_mean = float(np.mean(fold_covs))
            cov_std = float(np.std(fold_covs, ddof=1)) if len(fold_covs) > 1 else 0.0
            label = "fold_mean"
        else:
            cov_mean = pooled_cov
            cov_std = 0.0
            label = "pooled"

        shortfall_pp = float((nominal - cov_mean) * 100.0)
        rows_out.append(
            {
                "segment": seg,
                "rows": total_rows,
                "folds_scored": len(fold_covs),
                "label": label,
                "coverage_mean": cov_mean,
                "coverage_std": cov_std,
                "pooled_coverage": pooled_cov,
                "shortfall_pp": shortfall_pp,
            }
        )

    rows_out.sort(key=lambda r: r["shortfall_pp"], reverse=True)
    return rows_out


def assess_mispricing(
    listed_price: float,
    point_pred: float,
    lower_80: float,
    upper_80: float,
    q_80: float,
) -> dict[str, Any]:
    """Classify a listing's asked price against its calibrated 80% conformal band."""
    if listed_price < lower_80:
        status = "Underpriced"
    elif listed_price > upper_80:
        status = "Overpriced"
    else:
        status = "Fairly Priced"

    mispricing_pct = (
        ((listed_price - point_pred) / point_pred) * 100.0 if point_pred > 0 else 0.0
    )
    conformal_z_log = (
        (np.log1p(max(listed_price, 0.0)) - np.log1p(max(point_pred, 0.0))) / q_80
        if q_80 > 0
        else 0.0
    )

    return {
        "status": status,
        "listed_price": float(listed_price),
        "point_pred": float(point_pred),
        "lower_80": float(lower_80),
        "upper_80": float(upper_80),
        "mispricing_pct": float(mispricing_pct),
        "conformal_z_log": float(conformal_z_log),
    }


def _select_interval_method(methods_summary: dict[str, Any]) -> tuple[str, str]:
    """Select best conformal method by marginal calibration and conditional spread."""
    conformal_names = [m for m in methods_summary if m != "inherited_pm15"]
    qualifying: list[tuple[str, float, float]] = []

    for m in conformal_names:
        g80 = abs(methods_summary[m]["0.80"]["marginal"]["gap_pp"])
        g90 = abs(methods_summary[m]["0.90"]["marginal"]["gap_pp"])
        if g80 <= 1.5 and g90 <= 1.5:
            spread90 = methods_summary[m]["0.90"]["predicted_quintile_spread_pp"]
            width90 = methods_summary[m]["0.90"]["marginal"]["mean_width_eur"]["mean"]
            qualifying.append((m, spread90, width90))

    if qualifying:
        qualifying.sort(key=lambda item: (item[1], item[2]))
        chosen = qualifying[0][0]
        rationale = (
            f"Selected {chosen}: meets |gap| <= 1.5 pp at both nominal levels "
            f"with smallest 90% predicted-quintile coverage spread ({qualifying[0][1]:.2f} pp)."
        )
        return chosen, rationale

    fallback = sorted(
        conformal_names,
        key=lambda m: max(
            abs(methods_summary[m]["0.80"]["marginal"]["gap_pp"]),
            abs(methods_summary[m]["0.90"]["marginal"]["gap_pp"]),
        ),
    )[0]
    rationale = (
        f"Selected {fallback}: smallest worst-case marginal calibration gap across 80%/90%."
    )
    return fallback, rationale


def run_uncertainty_evaluation(
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Run out-of-fold uncertainty comparison (Inherited, Split, Mondrian, CQR) and U1-U4."""
    t_start = time.perf_counter()
    unc_dir = reports_dir / "uncertainty"
    unc_dir.mkdir(parents=True, exist_ok=True)

    eval_report = json.loads(
        (reports_dir / "evaluation" / "results.json").read_text(encoding="utf-8")
    )
    champion_name = str(eval_report["champion_model"])
    champion_params = dict(eval_report["champion_fixed_params"])

    df_all = pd.read_parquet(processed_dir / "listings_clean.parquet").dropna(
        subset=[TARGET_COL]
    )
    df_universe = (
        df_all[df_all[TARGET_COL] <= MAX_PRICE_SCOPE].copy().reset_index(drop=True)
    )
    outer_splits = outer_group_folds(
        df_universe, n_splits=N_OUTER_SPLITS, group_col=HOST_COL
    )
    fold_test_indices = [te for _, te in outer_splits]

    alphas = tuple(round(1.0 - lvl, 4) for lvl in NOMINAL_LEVELS)
    level_keys = {lvl: f"q_{int(round(lvl * 100))}" for lvl in NOMINAL_LEVELS}
    method_names = ["inherited_pm15", "split_conformal", "mondrian_conformal", "cqr"]

    oof_point_preds = np.full(len(df_universe), np.nan, dtype=float)
    oof_intervals: dict[str, dict[float, tuple[np.ndarray, np.ndarray]]] = {
        m: {
            lvl: (
                np.full(len(df_universe), np.nan, dtype=float),
                np.full(len(df_universe), np.nan, dtype=float),
            )
            for lvl in NOMINAL_LEVELS
        }
        for m in method_names
    }
    fold_metrics: dict[str, dict[float, list[dict[str, float]]]] = {
        m: {lvl: [] for lvl in NOMINAL_LEVELS} for m in method_names
    }
    mondrian_fallbacks_total = {lvl: 0 for lvl in NOMINAL_LEVELS}

    # U4 tracking: random calibration split vs host-grouped calibration split
    u4_random_metrics: dict[str, dict[float, list[dict[str, float]]]] = {
        m: {lvl: [] for lvl in NOMINAL_LEVELS}
        for m in ("split_conformal", "mondrian_conformal")
    }
    u4_random_shared_hosts: list[int] = []
    u4_grouped_shared_hosts: list[int] = []
    u3_band_needed: dict[float, list[float]] = {lvl: [] for lvl in NOMINAL_LEVELS}

    for fold_id, (tr_idx, te_idx) in enumerate(outer_splits):
        print(f"Uncertainty fold {fold_id + 1}/{N_OUTER_SPLITS}...", flush=True)
        outer_tr_raw = df_universe.iloc[tr_idx].reset_index(drop=True)
        outer_te_raw = df_universe.iloc[te_idx].reset_index(drop=True)

        proper_sub, cal_sub = host_calibration_split(
            outer_tr_raw,
            frac=CALIBRATION_HOST_FRACTION,
            seed=RANDOM_STATE + fold_id,
            group_col=HOST_COL,
        )
        u4_grouped_shared_hosts.append(
            count_shared_hosts(outer_tr_raw, proper_sub, cal_sub, HOST_COL)
        )

        proper_raw = outer_tr_raw.iloc[proper_sub].reset_index(drop=True)
        cal_raw = outer_tr_raw.iloc[cal_sub].reset_index(drop=True)

        prior = float(proper_raw["score_sentimiento"].dropna().mean())
        df_proper = engineer_features(proper_raw, sentiment_prior_mean=prior)
        df_cal = engineer_features(cal_raw, sentiment_prior_mean=prior)
        df_te = engineer_features(outer_te_raw, sentiment_prior_mean=prior)

        y_proper = df_proper[TARGET_COL].to_numpy(dtype=float)
        y_cal = df_cal[TARGET_COL].to_numpy(dtype=float)
        y_te = df_te[TARGET_COL].to_numpy(dtype=float)

        base_est = build_estimator_from_name(champion_name, champion_params)
        base_est.fit(df_proper, y_proper)
        proper_preds = base_est.predict(df_proper)
        cal_preds = base_est.predict(df_cal)
        te_preds = base_est.predict(df_te)
        oof_point_preds[te_idx] = te_preds

        # Fit Split, Mondrian, and CQR on proper/cal
        split_qs = fit_log_conformal_quantiles(y_cal, cal_preds, alphas=alphas)
        mondrian_cal = fit_mondrian_calibrator(
            proper_preds, y_cal, cal_preds, alphas=alphas
        )
        cqr_cal = fit_cqr_calibrator(
            df_proper, y_proper, df_cal, y_cal, champion_params, alphas=alphas
        )

        # U3 symmetric relative band needed on this fold
        rel_err = np.abs(y_te - te_preds) / np.maximum(te_preds, 1e-6)
        for lvl in NOMINAL_LEVELS:
            u3_band_needed[lvl].append(float(np.quantile(rel_err, lvl) * 100.0))

        for lvl in NOMINAL_LEVELS:
            lkey = level_keys[lvl]
            mondrian_fallbacks_total[lvl] += mondrian_cal["levels"][lkey]["fallbacks"]

            lo_inh = te_preds * INHERITED_LOWER_FACTOR
            hi_inh = te_preds * INHERITED_UPPER_FACTOR
            lo_sp, hi_sp = predict_conformal_intervals(te_preds, split_qs[lkey])
            lo_mo, hi_mo = predict_mondrian_intervals(te_preds, mondrian_cal, lkey)
            lo_cq, hi_cq = predict_cqr_intervals(df_te, cqr_cal, lkey)

            pairs = {
                "inherited_pm15": (lo_inh, hi_inh),
                "split_conformal": (lo_sp, hi_sp),
                "mondrian_conformal": (lo_mo, hi_mo),
                "cqr": (lo_cq, hi_cq),
            }
            for mname, (lo, hi) in pairs.items():
                oof_intervals[mname][lvl][0][te_idx] = lo
                oof_intervals[mname][lvl][1][te_idx] = hi
                fold_metrics[mname][lvl].append(_interval_metrics(y_te, te_preds, lo, hi))

        # U4: random (non-grouped) calibration split inside outer_tr_raw
        r_prop_idx, r_cal_idx = train_test_split(
            np.arange(len(outer_tr_raw)),
            test_size=CALIBRATION_HOST_FRACTION,
            random_state=RANDOM_STATE + fold_id,
        )
        u4_random_shared_hosts.append(
            count_shared_hosts(outer_tr_raw, r_prop_idx, r_cal_idx, HOST_COL)
        )
        r_prop_raw = outer_tr_raw.iloc[r_prop_idx].reset_index(drop=True)
        r_cal_raw = outer_tr_raw.iloc[r_cal_idx].reset_index(drop=True)
        r_prior = float(r_prop_raw["score_sentimiento"].dropna().mean())
        df_r_prop = engineer_features(r_prop_raw, sentiment_prior_mean=r_prior)
        df_r_cal = engineer_features(r_cal_raw, sentiment_prior_mean=r_prior)
        df_r_te = engineer_features(outer_te_raw, sentiment_prior_mean=r_prior)

        r_est = build_estimator_from_name(champion_name, champion_params)
        r_est.fit(df_r_prop, df_r_prop[TARGET_COL].to_numpy(dtype=float))
        r_prop_preds = r_est.predict(df_r_prop)
        r_cal_preds = r_est.predict(df_r_cal)
        r_te_preds = r_est.predict(df_r_te)
        r_y_cal = df_r_cal[TARGET_COL].to_numpy(dtype=float)

        r_split_qs = fit_log_conformal_quantiles(r_y_cal, r_cal_preds, alphas=alphas)
        r_mondrian = fit_mondrian_calibrator(
            r_prop_preds, r_y_cal, r_cal_preds, alphas=alphas
        )
        for lvl in NOMINAL_LEVELS:
            lkey = level_keys[lvl]
            lo_r_sp, hi_r_sp = predict_conformal_intervals(r_te_preds, r_split_qs[lkey])
            lo_r_mo, hi_r_mo = predict_mondrian_intervals(r_te_preds, r_mondrian, lkey)
            u4_random_metrics["split_conformal"][lvl].append(
                _interval_metrics(y_te, r_te_preds, lo_r_sp, hi_r_sp)
            )
            u4_random_metrics["mondrian_conformal"][lvl].append(
                _interval_metrics(y_te, r_te_preds, lo_r_mo, hi_r_mo)
            )

    y_univ = df_universe[TARGET_COL].to_numpy(dtype=float)
    pq_edges = np.quantile(oof_point_preds, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    pq_labels = [
        f"P{i + 1} ({pq_edges[i]:.0f}-{pq_edges[i + 1]:.0f} EUR)" for i in range(5)
    ]
    pred_quintile_col = pd.qcut(oof_point_preds, q=5, labels=pq_labels).astype(str)
    true_tier_col = pd.cut(
        y_univ, bins=PRICE_TIER_BINS, labels=PRICE_TIER_LABELS, right=False
    ).astype(str)

    methods_summary: dict[str, Any] = {}
    for mname in method_names:
        methods_summary[mname] = {}
        for lvl in NOMINAL_LEVELS:
            lvl_str = f"{lvl:.2f}"
            agg = aggregate_folds(fold_metrics[mname][lvl])
            cov_mean = agg["coverage"]["mean"]
            gap_pp = (cov_mean - lvl) * 100.0
            lo_all, hi_all = oof_intervals[mname][lvl]

            by_pred_q = _segment_coverage(
                y_univ, lo_all, hi_all, pred_quintile_col, fold_test_indices, lvl
            )
            q_covs = [r["coverage_mean"] for r in by_pred_q]
            spread_pp = (max(q_covs) - min(q_covs)) * 100.0 if q_covs else 0.0

            methods_summary[mname][lvl_str] = {
                "marginal": {
                    **agg,
                    "gap_pp": float(gap_pp),
                },
                "predicted_quintile_spread_pp": float(spread_pp),
                "conditional": {
                    "by_predicted_quintile": by_pred_q,
                    "by_room_type": _segment_coverage(
                        y_univ, lo_all, hi_all, df_universe["room_type"], fold_test_indices, lvl
                    ),
                    "by_district": _segment_coverage(
                        y_univ,
                        lo_all,
                        hi_all,
                        df_universe["neighbourhood_group_cleansed"],
                        fold_test_indices,
                        lvl,
                    ),
                    "by_true_price_tier": _segment_coverage(
                        y_univ, lo_all, hi_all, true_tier_col, fold_test_indices, lvl
                    ),
                },
            }

    chosen_method, selection_rationale = _select_interval_method(methods_summary)

    # U3 summary
    rel_all = np.abs(y_univ - oof_point_preds) / np.maximum(oof_point_preds, 1e-6)
    u3_summary = {
        "inherited_pm15_80_coverage": methods_summary["inherited_pm15"]["0.80"]["marginal"]["coverage"]["mean"],
        "inherited_pm15_90_coverage": methods_summary["inherited_pm15"]["0.90"]["marginal"]["coverage"]["mean"],
        "inherited_mean_width_eur": methods_summary["inherited_pm15"]["0.80"]["marginal"]["mean_width_eur"]["mean"],
        "symmetric_pct_needed": {
            f"{lvl:.2f}": {
                "pooled_pct": float(np.quantile(rel_all, lvl) * 100.0),
                "fold_mean_pct": float(np.mean(u3_band_needed[lvl])),
                "fold_std_pct": float(np.std(u3_band_needed[lvl], ddof=1)),
            }
            for lvl in NOMINAL_LEVELS
        },
    }

    # U4 summary
    u4_summary: dict[str, Any] = {
        "grouped_shared_hosts_per_fold": u4_grouped_shared_hosts,
        "random_shared_hosts_per_fold": u4_random_shared_hosts,
        "comparisons": {},
    }
    for mname in ("split_conformal", "mondrian_conformal"):
        u4_summary["comparisons"][mname] = {}
        for lvl in NOMINAL_LEVELS:
            lvl_str = f"{lvl:.2f}"
            grouped_cov = methods_summary[mname][lvl_str]["marginal"]["coverage"]["mean"]
            rand_agg = aggregate_folds(u4_random_metrics[mname][lvl])
            rand_cov = rand_agg["coverage"]["mean"]
            u4_summary["comparisons"][mname][lvl_str] = {
                "grouped_coverage": grouped_cov,
                "random_coverage": rand_cov,
                "random_minus_grouped_pp": float((rand_cov - grouped_cov) * 100.0),
            }

    runtime_sec = float(time.perf_counter() - t_start)
    payload: dict[str, Any] = {
        "champion_model": champion_name,
        "universe_rows": int(len(df_universe)),
        "calibration_host_fraction": CALIBRATION_HOST_FRACTION,
        "mondrian_bins": MONDRIAN_BINS,
        "mondrian_min_bin": MONDRIAN_MIN_BIN,
        "mondrian_fallbacks_across_folds": {
            f"{lvl:.2f}": int(mondrian_fallbacks_total[lvl]) for lvl in NOMINAL_LEVELS
        },
        "methods": methods_summary,
        "chosen_method": chosen_method,
        "selection_rationale": selection_rationale,
        "U3_inherited_band_audit": u3_summary,
        "U4_exchangeability_host_split": u4_summary,
        "runtime_seconds": runtime_sec,
    }

    out_path = unc_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Remove obsolete phase-3 artifacts in models/
    for old_file in ("conformal_calibrator.joblib", "risk_report.json"):
        old_path = models_dir / old_file
        if old_path.exists():
            old_path.unlink()

    print("\n=== Conformal Uncertainty Summary ===", flush=True)
    for mname in method_names:
        c80 = methods_summary[mname]["0.80"]["marginal"]["coverage"]["mean"] * 100
        c90 = methods_summary[mname]["0.90"]["marginal"]["coverage"]["mean"] * 100
        sp90 = methods_summary[mname]["0.90"]["predicted_quintile_spread_pp"]
        print(
            f"  {mname:<20} | 80%: {c80:5.2f}% | 90%: {c90:5.2f}% | Q-spread@90: {sp90:4.2f} pp",
            flush=True,
        )
    print(f"Chosen method: {chosen_method} ({selection_rationale})", flush=True)
    print(f"Saved uncertainty report to {out_path} in {runtime_sec:.1f}s", flush=True)
    return payload


if __name__ == "__main__":
    run_uncertainty_evaluation()
