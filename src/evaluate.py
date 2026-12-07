"""Model evaluation metrics, host-grouped CV splitters, and segment error analysis."""

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.config import HOST_COL, MIN_SEGMENT_ROWS_PER_FOLD, RANDOM_STATE


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute point-prediction and tail-risk regression metrics in EUR."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(yt - yp)

    safe_denom = np.where(yt > 0, yt, np.nan)
    rel_pct = (abs_err / safe_denom) * 100.0

    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "mape": float(np.nanmean(rel_pct)),
        "mdape": float(np.nanmedian(rel_pct)),
        "r2": float(r2_score(yt, yp)),
        "p90_ae": float(np.percentile(abs_err, 90)),
        "p95_ae": float(np.percentile(abs_err, 95)),
    }


def aggregate_folds(
    fold_metrics: list[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Aggregate per-fold metrics into sample mean and sample std (ddof=1)."""
    if not fold_metrics:
        return {}
    keys = list(fold_metrics[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = np.asarray([float(m[key]) for m in fold_metrics], dtype=float)
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[key] = {"mean": float(np.mean(vals)), "std": std}
    return summary


def count_shared_hosts(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    group_col: str = HOST_COL,
) -> int:
    """Count distinct groups appearing on both sides of a split boundary."""
    train_groups = set(df.iloc[train_idx][group_col].dropna().tolist())
    test_groups = set(df.iloc[test_idx][group_col].dropna().tolist())
    return len(train_groups & test_groups)


def outer_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = HOST_COL,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate GroupKFold splits and assert zero group overlap in every fold."""
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(df, groups=df[group_col]))
    for fold_id, (tr_idx, te_idx) in enumerate(splits):
        shared = count_shared_hosts(df, tr_idx, te_idx, group_col=group_col)
        assert shared == 0, f"Fold {fold_id} leaked {shared} groups on {group_col}."
    return splits


def host_calibration_split(
    df: pd.DataFrame,
    frac: float = 0.25,
    seed: int = RANDOM_STATE,
    group_col: str = HOST_COL,
) -> tuple[np.ndarray, np.ndarray]:
    """Split df into proper-train and calibration indices grouped by host_id."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    proper_idx, cal_idx = next(gss.split(df, groups=df[group_col]))
    shared = count_shared_hosts(df, proper_idx, cal_idx, group_col=group_col)
    assert shared == 0, f"Calibration split leaked {shared} groups on {group_col}."
    return proper_idx, cal_idx


def make_price_strata(y: pd.Series | np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Bin continuous target prices into quantile strata for stratified splitting."""
    strata = pd.qcut(pd.Series(y), q=n_bins, labels=False, duplicates="drop")
    return strata.to_numpy()


def cross_validate_model(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Evaluate an estimator using precomputed CV splits and out-of-fold predictions."""
    splits = list(cv_splits)
    oof_preds = np.empty(len(y), dtype=float)
    oof_preds[:] = np.nan
    fold_maes: list[float] = []

    for train_idx, val_idx in splits:
        est = clone(estimator)
        est.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = est.predict(X.iloc[val_idx])
        oof_preds[val_idx] = preds
        fold_maes.append(float(mean_absolute_error(y.iloc[val_idx], preds)))

    metrics = compute_regression_metrics(y.to_numpy(), oof_preds)
    metrics["fold_mae_mean"] = float(np.mean(fold_maes))
    metrics["fold_mae_std"] = float(np.std(fold_maes, ddof=1)) if len(fold_maes) > 1 else 0.0
    return metrics


def segment_metrics_by_fold(
    df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    fold_test_indices: list[np.ndarray],
    segment_col: str,
    min_rows_per_fold: int = MIN_SEGMENT_ROWS_PER_FOLD,
) -> list[dict[str, Any]]:
    """Compute segment accuracy per fold (when >= min_rows) and pooled fallback."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    seg_series = df[segment_col].astype(str).reset_index(drop=True)

    rows_out: list[dict[str, Any]] = []
    for seg_val in sorted(seg_series.unique()):
        seg_mask = (seg_series == seg_val).to_numpy()
        total_rows = int(np.sum(seg_mask))
        pooled = compute_regression_metrics(yt[seg_mask], yp[seg_mask])
        median_price = float(np.median(yt[seg_mask]))

        per_fold: list[dict[str, float]] = []
        for f_idx in fold_test_indices:
            in_fold_mask = np.zeros(len(yt), dtype=bool)
            in_fold_mask[f_idx] = True
            combined = seg_mask & in_fold_mask
            if int(np.sum(combined)) >= min_rows_per_fold:
                per_fold.append(compute_regression_metrics(yt[combined], yp[combined]))

        folds_scored = len(per_fold)
        if folds_scored > 0:
            agg = aggregate_folds(per_fold)
            rows_out.append(
                {
                    "segment": seg_val,
                    "rows": total_rows,
                    "median_price": median_price,
                    "folds_scored": folds_scored,
                    "label": "fold_mean",
                    "mae_mean": agg["mae"]["mean"],
                    "mae_std": agg["mae"]["std"],
                    "rmse_mean": agg["rmse"]["mean"],
                    "mdape_mean": agg["mdape"]["mean"],
                    "mdape_std": agg["mdape"]["std"],
                    "pooled_mae": pooled["mae"],
                    "pooled_mdape": pooled["mdape"],
                }
            )
        else:
            rows_out.append(
                {
                    "segment": seg_val,
                    "rows": total_rows,
                    "median_price": median_price,
                    "folds_scored": 0,
                    "label": "pooled",
                    "mae_mean": pooled["mae"],
                    "mae_std": 0.0,
                    "rmse_mean": pooled["rmse"],
                    "mdape_mean": pooled["mdape"],
                    "mdape_std": 0.0,
                    "pooled_mae": pooled["mae"],
                    "pooled_mdape": pooled["mdape"],
                }
            )

    rows_out.sort(key=lambda r: r["rows"], reverse=True)
    return rows_out


def compute_segment_errors(
    df_eval: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, list[dict[str, float | int | str]]]:
    """Break down errors by district and price tier for model risk review."""
    eval_df = df_eval.copy()
    eval_df["y_true"] = np.asarray(y_true, dtype=float)
    eval_df["y_pred"] = np.asarray(y_pred, dtype=float)
    eval_df["abs_err"] = np.abs(eval_df["y_true"] - eval_df["y_pred"])
    eval_df["pct_err"] = eval_df["abs_err"] / np.where(
        eval_df["y_true"] > 0, eval_df["y_true"], np.nan
    ) * 100.0

    by_district: list[dict[str, float | int | str]] = []
    for district, grp in eval_df.groupby("neighbourhood_group_cleansed"):
        by_district.append(
            {
                "segment": str(district),
                "count": int(len(grp)),
                "mae": float(grp["abs_err"].mean()),
                "mape": float(grp["pct_err"].mean()),
                "mdape": float(grp["pct_err"].median()),
                "p90_ae": float(np.percentile(grp["abs_err"], 90)),
            }
        )
    by_district.sort(key=lambda row: row["mae"], reverse=True)

    bins = [0.0, 80.0, 150.0, 300.0, float("inf")]
    labels = ["<80 EUR", "80-150 EUR", "150-300 EUR", ">300 EUR"]
    eval_df["price_tier"] = pd.cut(eval_df["y_true"], bins=bins, labels=labels, right=False)

    by_price_tier: list[dict[str, float | int | str]] = []
    for tier in labels:
        grp = eval_df[eval_df["price_tier"] == tier]
        if grp.empty:
            continue
        by_price_tier.append(
            {
                "segment": tier,
                "count": int(len(grp)),
                "mae": float(grp["abs_err"].mean()),
                "mape": float(grp["pct_err"].mean()),
                "mdape": float(grp["pct_err"].median()),
                "p90_ae": float(np.percentile(grp["abs_err"], 90)),
            }
        )

    return {"by_district": by_district, "by_price_tier": by_price_tier}
