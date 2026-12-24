"""Model evaluation metrics, probability calibration, leak-free threshold tuning,
statistical comparison, lift analysis, subgroup slicing, and diagnostic plots.

Supports scikit-learn Pipelines (Package E), imbalanced-learn Pipelines (Package H),
and SearchCV wrappers (unwrapping best_estimator_ cleanly).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.baseline_models import build_baseline_pipelines
from src.preprocess import TELCO_COLUMNS, build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"

RANDOM_STATE = 42
N_SPLITS = 5
TARGET_COL = "Churn"
EXPECTED_FEATURE_COLUMNS = list(TELCO_COLUMNS[1:-1])
ERROR_GROUP_ORDER = ("TP", "FN", "FP", "TN")
DEFAULT_DISPLAY_THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)
DEFAULT_SEARCH_THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)

# Locked final hyperparameters handed off by TV3 (origin/Huy: tables/rf_cau_hinh_cuoi.csv)
# and TV4 (origin/dat: reports/results/xgboost_best_params.json)
FINAL_RF_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "max_depth": 12,
    "min_samples_leaf": 16,
    "min_samples_split": 5,
    "max_features": 0.3,
    "class_weight": None,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

FINAL_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "max_depth": 2,
    "learning_rate": 0.02,
    "min_child_weight": 15,
    "subsample": 0.6,
    "colsample_bytree": 1.0,
    "gamma": 0.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "scale_pos_weight": 1.0,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": 2,
}


def _load_rf_params_if_available() -> dict[str, Any]:
    """Load TV3's final RF hyperparameters from tables/rf_cau_hinh_cuoi.csv when present."""
    params = dict(FINAL_RF_PARAMS)
    rf_csv = PROJECT_ROOT / "tables" / "rf_cau_hinh_cuoi.csv"
    if rf_csv.exists():
        try:
            df = pd.read_csv(rf_csv)
            raw = ast.literal_eval(str(df.iloc[0]["best_params"]))
            for k, v in raw.items():
                clean_k = k.removeprefix("model__")
                params[clean_k] = v
        except Exception:
            pass
    return params


def _load_xgb_params_if_available() -> dict[str, Any]:
    """Load TV4's final XGBoost hyperparameters from reports/results/xgboost_best_params.json when present."""
    params = dict(FINAL_XGB_PARAMS)
    xgb_json = RESULTS_DIR / "xgboost_best_params.json"
    if xgb_json.exists():
        try:
            payload = json.loads(xgb_json.read_text(encoding="utf-8"))
            best_p = payload.get("overall_best", {}).get("params", {})
            params.update(best_p)
        except Exception:
            pass
    return params


def build_final_team_pipelines(
    *,
    include_xgb_weighted: bool = False,
    y_train: pd.Series | np.ndarray | None = None,
) -> dict[str, Pipeline]:
    """Build unfitted pipelines matching the locked final configs of TV2, TV3, and TV4.

    Automatically reads TV3's tables/rf_cau_hinh_cuoi.csv and TV4's
    reports/results/xgboost_best_params.json when present on disk, falling back to
    the locked constants from origin/Huy and origin/dat.
    """
    baselines = build_baseline_pipelines()
    rf_params = _load_rf_params_if_available()
    xgb_params = _load_xgb_params_if_available()

    pipelines: dict[str, Pipeline] = {
        "logistic_regression": baselines["logistic_regression"],
        "decision_tree": baselines["decision_tree"],
        "random_forest": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(**rf_params)),
        ]),
        "xgboost": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", XGBClassifier(**xgb_params)),
        ]),
    }
    if include_xgb_weighted:
        if y_train is not None:
            y_arr = np.asarray(y_train, dtype=int)
            spw = float(np.sum(y_arr == 0) / max(int(np.sum(y_arr == 1)), 1))
        else:
            spw = 4139.0 / 1495.0
        weighted_params = {**xgb_params, "scale_pos_weight": spw}
        pipelines["xgboost_class_weight"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", XGBClassifier(**weighted_params)),
        ])
    return pipelines


def unwrap_estimator(estimator: BaseEstimator) -> BaseEstimator:
    """Return best_estimator_ when given a fitted SearchCV wrapper, else return estimator.

    Prevents accidentally running costly nested GridSearchCV/RandomizedSearchCV inside
    out-of-fold probability generation.
    """
    if hasattr(estimator, "best_estimator_"):
        return estimator.best_estimator_
    if hasattr(estimator, "param_grid") or hasattr(estimator, "param_distributions"):
        raise ValueError(
            "Received an unfitted SearchCV object. Pass a fitted SearchCV "
            "(to unwrap best_estimator_) or pass the Pipeline directly."
        )
    return estimator


def load_train_split(
    train_path: Path = TRAIN_DATA_PATH,
    target_col: str = TARGET_COL,
    *,
    strict_schema: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the shared processed training split without touching the holdout test file.

    Args:
        train_path: Path to processed training CSV.
        target_col: Name of binary target column.
        strict_schema: If True, validate that customerID is absent and all 19 Telco
            feature columns are present.

    Returns:
        Tuple of (X_train, y_train).
    """
    train_df = pd.read_csv(train_path)
    if "customerID" in train_df.columns:
        raise ValueError("Processed split must not contain 'customerID'.")
    if target_col not in train_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {train_path}")
    y_train = train_df[target_col]
    if not y_train.isin([0, 1]).all():
        raise ValueError(f"Target column '{target_col}' must contain only 0 and 1.")

    X_train = train_df.drop(columns=[target_col])
    if strict_schema:
        missing = [c for c in EXPECTED_FEATURE_COLUMNS if c not in X_train.columns]
        if missing:
            raise ValueError(f"Missing expected Telco feature columns: {missing}")
    return X_train, y_train.astype("int64")


def load_split_data(
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
    target_col: str = TARGET_COL,
    *,
    strict_schema: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load the fixed stratified train and test splits shared across the team.

    Args:
        train_path: Path to processed training CSV.
        test_path: Path to processed test CSV.
        target_col: Name of binary target column.
        strict_schema: If True, enforce standard 19 Telco columns without customerID.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, y_train = load_train_split(
        train_path=train_path, target_col=target_col, strict_schema=strict_schema
    )
    X_test, y_test = load_train_split(
        train_path=test_path, target_col=target_col, strict_schema=strict_schema
    )
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test feature columns do not match.")
    return X_train, X_test, y_train, y_test


def _validate_binary_inputs(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert and validate ground-truth binary labels and predicted probabilities."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    if y_true_arr.ndim != 1 or y_proba_arr.ndim != 1:
        raise ValueError("y_true and y_proba must be 1D arrays.")
    if len(y_true_arr) != len(y_proba_arr):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true_arr)} != len(y_proba)={len(y_proba_arr)}"
        )
    if len(y_true_arr) == 0:
        raise ValueError("Input arrays must not be empty.")
    if not set(np.unique(y_true_arr)).issubset({0, 1}):
        raise ValueError("y_true must contain only binary values 0 and 1.")
    if not np.isfinite(y_proba_arr).all():
        raise ValueError("y_proba must contain only finite probabilities.")
    if (y_proba_arr < 0.0).any() or (y_proba_arr > 1.0).any():
        raise ValueError("y_proba values must lie in [0, 1].")
    return y_true_arr, y_proba_arr


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute classification, ranking, and probability calibration metrics.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_proba: Predicted probabilities for the positive class (Churn=1).
        threshold: Decision threshold in [0, 1].

    Returns:
        Dictionary with threshold, precision, recall, f1, f2, roc_auc, pr_auc,
        brier_score, log_loss, accuracy, confusion counts (tp, fp, fn, tn),
        n_flagged, and flagged_rate.
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    y_true_arr, y_proba_arr = _validate_binary_inputs(y_true, y_proba)
    y_pred = (y_proba_arr >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    has_both_classes = len(np.unique(y_true_arr)) == 2
    roc_auc = float(roc_auc_score(y_true_arr, y_proba_arr)) if has_both_classes else float("nan")
    pr_auc = (
        float(average_precision_score(y_true_arr, y_proba_arr))
        if has_both_classes
        else float("nan")
    )
    brier = float(brier_score_loss(y_true_arr, y_proba_arr))
    ll = float(log_loss(y_true_arr, np.clip(y_proba_arr, 1e-15, 1.0 - 1e-15), labels=[0, 1]))

    n_flagged = int(y_pred.sum())
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true_arr, y_pred, beta=2.0, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": ll,
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "n_flagged": n_flagged,
        "flagged_rate": float(n_flagged / len(y_true_arr)),
    }


def compute_calibration_summary(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
    strategy: str = "quantile",
) -> tuple[pd.DataFrame, dict[str, float | bool]]:
    """Assess probability calibration (Brier score, Log-loss, ECE, calibration ratio).

    Essential when comparing baseline models against class_weight or SMOTE models,
    which systematically inflate predicted probabilities.

    Args:
        y_true: Ground-truth binary labels.
        y_proba: Predicted probabilities for Churn=1.
        n_bins: Number of reliability bins.
        strategy: 'quantile' (equal-sized bins) or 'uniform'.

    Returns:
        Tuple of (per-bin calibration DataFrame, summary dictionary).
    """
    y_arr, proba_arr = _validate_binary_inputs(y_true, y_proba)
    if strategy == "quantile":
        edges = np.quantile(proba_arr, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = -1e-9
        edges[-1] = 1.0 + 1e-9
        edges = np.unique(edges)
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        edges[0] = -1e-9
        edges[-1] = 1.0 + 1e-9
    else:
        raise ValueError(f"Unknown binning strategy: '{strategy}'. Use 'quantile' or 'uniform'.")

    bin_ids = np.digitize(proba_arr, edges[1:-1], right=False)
    n_total = len(y_arr)
    rows = []
    ece = 0.0
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(proba_arr[mask].mean())
        frac_pos = float(y_arr[mask].mean())
        gap = abs(mean_pred - frac_pos)
        ece += (count / n_total) * gap
        rows.append(
            {
                "bin": len(rows) + 1,
                "n_samples": count,
                "mean_pred_proba": mean_pred,
                "actual_churn_rate": frac_pos,
                "abs_calibration_gap": gap,
            }
        )

    actual_rate = float(y_arr.mean())
    mean_pred_overall = float(proba_arr.mean())
    cal_ratio = (mean_pred_overall / actual_rate) if actual_rate > 0 else float("nan")
    brier = float(brier_score_loss(y_arr, proba_arr))
    ll = float(log_loss(y_arr, np.clip(proba_arr, 1e-15, 1.0 - 1e-15), labels=[0, 1]))
    # Flag probabilities as reasonably calibrated when ECE <= 0.05 and mean ratio within +/-20%
    is_well_calibrated = bool(ece <= 0.05 and (0.80 <= cal_ratio <= 1.20))

    summary = {
        "brier_score": brier,
        "log_loss": ll,
        "ece": float(ece),
        "mean_pred_proba": mean_pred_overall,
        "actual_churn_rate": actual_rate,
        "calibration_ratio": float(cal_ratio),
        "is_well_calibrated": is_well_calibrated,
    }
    return pd.DataFrame(rows), summary


def calibrate_pipeline(
    pipeline: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    *,
    method: str = "sigmoid",
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> CalibratedClassifierCV:
    """Wrap and fit a pipeline with cross-validated probability calibration on train data.

    Useful when a model trained with class_weight or SMOTE achieves high PR-AUC
    but produces distorted probabilities unsuitable for fixed risk-tier cutoffs.

    Args:
        pipeline: Unfitted or fitted pipeline (cloned internally).
        X_train: Training features.
        y_train: Training binary target.
        method: 'sigmoid' (Platt scaling) or 'isotonic'.
        n_splits: Stratified CV fold count.
        random_state: Random seed for CV splits.

    Returns:
        Fitted CalibratedClassifierCV estimator.
    """
    base = clone(unwrap_estimator(pipeline))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    calibrator = CalibratedClassifierCV(estimator=base, method=method, cv=cv)
    calibrator.fit(X_train, y_train)
    return calibrator


def get_oof_proba(
    pipeline: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    *,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    n_jobs: int = 1,
) -> np.ndarray:
    """Generate leak-free out-of-fold predicted probabilities on training data.

    Always clones the unwrapped pipeline so each fold fits preprocessing, resampling,
    and the classifier strictly on its training indices.

    Args:
        pipeline: Unfitted or fitted scikit-learn / imblearn Pipeline (or fitted SearchCV).
        X_train: Training features.
        y_train: Training binary target.
        n_splits: Number of stratified CV folds.
        random_state: Random seed for fold splitting.
        n_jobs: Parallel jobs for cross_val_predict.

    Returns:
        1D numpy array of out-of-fold probabilities for Churn=1.
    """
    y_arr = np.asarray(y_train, dtype=int)
    if not set(np.unique(y_arr)).issubset({0, 1}):
        raise ValueError("y_train must contain only binary values 0 and 1.")
    counts = pd.Series(y_arr).value_counts().reindex([0, 1], fill_value=0)
    if (counts < n_splits).any():
        raise ValueError(f"Each Churn class must have at least {n_splits} rows for {n_splits}-fold CV.")

    base_pipe = clone(unwrap_estimator(pipeline))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    proba = cross_val_predict(
        base_pipe,
        X_train,
        y_arr,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )
    return np.asarray(proba[:, 1], dtype=float)


def compute_oof_fold_metrics(
    y_train: pd.Series | np.ndarray,
    oof_proba: np.ndarray,
    *,
    threshold: float = 0.5,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute per-fold metrics from out-of-fold probabilities using the shared CV splitter."""
    y_arr, proba_arr = _validate_binary_inputs(y_train, oof_proba)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dummy_x = np.zeros((len(y_arr), 1))

    rows = []
    for fold_idx, (_, val_idx) in enumerate(cv.split(dummy_x, y_arr), start=1):
        m = compute_metrics(y_arr[val_idx], proba_arr[val_idx], threshold=threshold)
        m["fold"] = fold_idx
        rows.append(m)
    return pd.DataFrame(rows)


def threshold_table(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    thresholds: np.ndarray | list[float] | None = None,
    *,
    value_tp: float = 300.0,
    save_rate: float = 0.30,
    cost_contact: float = 25.0,
) -> pd.DataFrame:
    """Evaluate classification metrics, alert volume, and expected net benefit across thresholds.

    Expected net benefit accounting for realistic retention campaign success rate:
        net_benefit = tp * (save_rate * value_tp - cost_contact) - fp * cost_contact
    where value_tp is retained customer value if saved ($), save_rate is the probability
    an intervention succeeds in retaining a true churner in (0, 1], and cost_contact is
    outreach/offer cost per flagged customer ($).
    """
    if not (0.0 < save_rate <= 1.0):
        raise ValueError(f"save_rate must be in (0, 1], got {save_rate}")
    effective_value_tp = value_tp * save_rate
    y_true_arr, y_proba_arr = _validate_binary_inputs(y_true, y_proba)
    if thresholds is None:
        thresholds_arr = DEFAULT_DISPLAY_THRESHOLDS
    else:
        thresholds_arr = np.asarray(thresholds, dtype=float)
    if (thresholds_arr < 0.0).any() or (thresholds_arr > 1.0).any():
        raise ValueError("All thresholds must lie in [0, 1].")

    # Compute threshold-invariant ranking & calibration metrics once (not inside the loop)
    has_both = len(np.unique(y_true_arr)) == 2
    roc_auc = float(roc_auc_score(y_true_arr, y_proba_arr)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true_arr, y_proba_arr)) if has_both else float("nan")
    brier = float(brier_score_loss(y_true_arr, y_proba_arr))
    ll = float(log_loss(y_true_arr, np.clip(y_proba_arr, 1e-15, 1.0 - 1e-15), labels=[0, 1]))

    n_total = len(y_true_arr)
    pos_mask = y_true_arr == 1
    neg_mask = ~pos_mask
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())

    rows = []
    for thr in thresholds_arr:
        pred_pos = y_proba_arr >= float(thr)
        tp = int(np.sum(pred_pos & pos_mask))
        fp = int(np.sum(pred_pos & neg_mask))
        fn = n_pos - tp
        tn = n_neg - fp
        n_flagged = tp + fp
        prec = (tp / n_flagged) if n_flagged > 0 else 0.0
        rec = (tp / n_pos) if n_pos > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) > 0 else 0.0
        acc = (tp + tn) / n_total
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "f2": float(f2),
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "brier_score": brier,
                "log_loss": ll,
                "accuracy": float(acc),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "n_flagged": n_flagged,
                "flagged_rate": float(n_flagged / n_total),
                "expected_net_benefit": float(
                    tp * (effective_value_tp - cost_contact) - fp * cost_contact
                ),
            }
        )
    return pd.DataFrame(rows)


def find_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    strategy: str = "max_f1",
    min_recall: float = 0.80,
    thresholds: np.ndarray | list[float] | None = None,
    *,
    beta: float = 2.0,
    value_tp: float = 300.0,
    save_rate: float = 0.30,
    cost_contact: float = 25.0,
) -> float:
    """Select an optimal probability threshold on a fine grid (default step=0.01).

    Important: Always pass out-of-fold training labels and probabilities here,
    never holdout test data, to avoid threshold selection leakage.
    """
    grid = DEFAULT_SEARCH_THRESHOLDS if thresholds is None else np.asarray(thresholds, dtype=float)
    tbl = threshold_table(
        y_true,
        y_proba,
        thresholds=grid,
        value_tp=value_tp,
        save_rate=save_rate,
        cost_contact=cost_contact,
    )

    if strategy == "max_f1":
        ordered = tbl.sort_values(["f1", "recall", "threshold"], ascending=[False, False, False])
        return float(ordered.iloc[0]["threshold"])

    if strategy == "max_fbeta":
        if beta <= 0:
            raise ValueError(f"beta must be positive, got {beta}")
        b2 = beta * beta
        prec = tbl["precision"].to_numpy(dtype=float)
        rec = tbl["recall"].to_numpy(dtype=float)
        denom = b2 * prec + rec
        tbl = tbl.copy()
        tbl["fbeta"] = np.divide(
            (1.0 + b2) * prec * rec,
            denom,
            out=np.zeros_like(denom, dtype=float),
            where=denom > 0.0,
        )
        ordered = tbl.sort_values(["fbeta", "recall", "threshold"], ascending=[False, False, False])
        return float(ordered.iloc[0]["threshold"])

    if strategy == "min_recall":
        if not (0.0 < min_recall <= 1.0):
            raise ValueError(f"min_recall must be in (0, 1], got {min_recall}")
        eligible = tbl[tbl["recall"] >= min_recall]
        if eligible.empty:
            ordered = tbl.sort_values(
                ["recall", "precision", "threshold"],
                ascending=[False, False, False],
            )
            return float(ordered.iloc[0]["threshold"])
        ordered = eligible.sort_values(
            ["precision", "f1", "threshold"],
            ascending=[False, False, False],
        )
        return float(ordered.iloc[0]["threshold"])

    if strategy == "max_expected_profit":
        ordered = tbl.sort_values(
            ["expected_net_benefit", "f1", "threshold"],
            ascending=[False, False, False],
        )
        return float(ordered.iloc[0]["threshold"])

    raise ValueError(
        f"Unknown threshold strategy: '{strategy}'. "
        "Use 'max_f1', 'max_fbeta', 'min_recall', or 'max_expected_profit'."
    )


def evaluate_nested_oof_thresholds(
    y_train: pd.Series | np.ndarray,
    oof_proba: np.ndarray,
    *,
    strategy: str = "max_f1",
    min_recall: float = 0.80,
    thresholds: np.ndarray | list[float] | None = None,
    beta: float = 2.0,
    value_tp: float = 300.0,
    save_rate: float = 0.30,
    cost_contact: float = 25.0,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Eliminate threshold selection optimism bias in OOF evaluation via leave-one-fold-out tuning.

    For each fold k, selects the optimal threshold strictly on the other (K - 1) folds'
    OOF predictions, then applies that threshold to fold k. Also measures threshold
    stability across folds.

    Returns:
        Dictionary with unbiased overall nested_metrics, per-fold fold_df,
        fold_thresholds, threshold_mean, and threshold_std.
    """
    y_arr, proba_arr = _validate_binary_inputs(y_train, oof_proba)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dummy_x = np.zeros((len(y_arr), 1))

    nested_preds = np.zeros(len(y_arr), dtype=int)
    fold_rows = []
    fold_thresholds: list[float] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(dummy_x, y_arr), start=1):
        thr_k = find_optimal_threshold(
            y_arr[tr_idx],
            proba_arr[tr_idx],
            strategy=strategy,
            min_recall=min_recall,
            thresholds=thresholds,
            beta=beta,
            value_tp=value_tp,
            save_rate=save_rate,
            cost_contact=cost_contact,
        )
        fold_thresholds.append(thr_k)
        nested_preds[val_idx] = (proba_arr[val_idx] >= thr_k).astype(int)
        m = compute_metrics(y_arr[val_idx], proba_arr[val_idx], threshold=thr_k)
        m["fold"] = fold_idx
        fold_rows.append(m)

    tn, fp, fn, tp = confusion_matrix(y_arr, nested_preds, labels=[0, 1]).ravel()
    nested_metrics = {
        "threshold_mean": float(np.mean(fold_thresholds)),
        "threshold_std": float(np.std(fold_thresholds, ddof=1)) if len(fold_thresholds) > 1 else 0.0,
        "precision": float(precision_score(y_arr, nested_preds, zero_division=0)),
        "recall": float(recall_score(y_arr, nested_preds, zero_division=0)),
        "f1": float(f1_score(y_arr, nested_preds, zero_division=0)),
        "f2": float(fbeta_score(y_arr, nested_preds, beta=2.0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_arr, proba_arr)),
        "pr_auc": float(average_precision_score(y_arr, proba_arr)),
        "brier_score": float(brier_score_loss(y_arr, proba_arr)),
        "log_loss": float(log_loss(y_arr, np.clip(proba_arr, 1e-15, 1.0 - 1e-15), labels=[0, 1])),
        "accuracy": float(accuracy_score(y_arr, nested_preds)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "n_flagged": int(nested_preds.sum()),
        "flagged_rate": float(nested_preds.mean()),
    }

    return {
        "strategy": strategy,
        "fold_thresholds": fold_thresholds,
        "threshold_mean": nested_metrics["threshold_mean"],
        "threshold_std": nested_metrics["threshold_std"],
        "nested_preds": nested_preds,
        "nested_metrics": nested_metrics,
        "fold_df": pd.DataFrame(fold_rows),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    *,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Estimate stratified bootstrap confidence intervals for key evaluation metrics.

    Preserves class counts in every bootstrap replicate so PR-AUC and Recall are
    always well-defined even on smaller holdout splits.

    Args:
        y_true: Ground-truth binary labels.
        y_proba: Predicted probabilities for Churn=1.
        threshold: Decision threshold for binary metrics.
        n_bootstrap: Number of bootstrap resamples.
        ci: Confidence level (e.g., 0.95 for 95% CI).
        random_state: Random seed for reproducibility.

    Returns:
        DataFrame with metric, point_estimate, ci_lower, ci_upper, and std_error.
    """
    y_arr, proba_arr = _validate_binary_inputs(y_true, y_proba)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both classes 0 and 1 must be present for stratified bootstrap.")

    rng = np.random.default_rng(random_state)
    point = compute_metrics(y_arr, proba_arr, threshold=threshold)
    tracked = ("pr_auc", "roc_auc", "brier_score", "precision", "recall", "f1", "f2")
    samples: dict[str, np.ndarray] = {k: np.empty(n_bootstrap, dtype=float) for k in tracked}

    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    for i in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        b_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([b_pos, b_neg])
        yb = y_arr[idx]
        pb = proba_arr[idx]

        # Vectorized NumPy calculation avoids per-replicate sklearn overhead (~4x faster)
        pred_pos = pb >= threshold
        tp = float(np.sum(pred_pos[:n_pos]))
        fp = float(np.sum(pred_pos[n_pos:]))
        flagged = tp + fp
        prec = (tp / flagged) if flagged > 0.0 else 0.0
        rec = tp / n_pos
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) > 0.0 else 0.0

        samples["pr_auc"][i] = average_precision_score(yb, pb)
        samples["roc_auc"][i] = roc_auc_score(yb, pb)
        samples["brier_score"][i] = float(np.mean((pb - yb) ** 2))
        samples["precision"][i] = prec
        samples["recall"][i] = rec
        samples["f1"][i] = f1
        samples["f2"][i] = f2

    alpha = (1.0 - ci) / 2.0
    rows = []
    for k in tracked:
        arr = samples[k]
        rows.append(
            {
                "metric": k,
                "point_estimate": float(point[k]),
                "ci_lower": float(np.quantile(arr, alpha)),
                "ci_upper": float(np.quantile(arr, 1.0 - alpha)),
                "std_error": float(np.std(arr, ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def holm_bonferroni_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down multiple-testing adjustment to p-values.

    Controls family-wise error rate across pairwise model comparisons.
    """
    p_arr = np.asarray(p_values, dtype=float)
    m = len(p_arr)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_arr)
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_arr[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted_sorted[rank] = running_max
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def compare_models_statistical(
    y_true: np.ndarray | pd.Series,
    proba_a: np.ndarray | pd.Series,
    proba_b: np.ndarray | pd.Series,
    *,
    name_a: str = "model_a",
    name_b: str = "model_b",
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Statistically compare two models on the same dataset (paired bootstrap + exact McNemar).

    Args:
        y_true: Shared ground-truth labels.
        proba_a: Predicted probabilities from model A.
        proba_b: Predicted probabilities from model B.
        name_a: Label for model A.
        name_b: Label for model B.
        threshold_a: Decision threshold for model A (for McNemar test).
        threshold_b: Decision threshold for model B (for McNemar test).
        n_bootstrap: Number of paired stratified bootstrap replicates.
        ci: Confidence level for difference intervals.
        random_state: Random seed.

    Returns:
        Dictionary containing paired bootstrap deltas, CIs, two-sided p-values for
        PR-AUC/ROC-AUC/Brier, and exact McNemar's test p-value.
    """
    y_arr, pa = _validate_binary_inputs(y_true, proba_a)
    _, pb = _validate_binary_inputs(y_true, proba_b)

    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    rng = np.random.default_rng(random_state)

    point_pr_diff = float(average_precision_score(y_arr, pa) - average_precision_score(y_arr, pb))
    point_roc_diff = float(roc_auc_score(y_arr, pa) - roc_auc_score(y_arr, pb))
    point_brier_diff = float(brier_score_loss(y_arr, pa) - brier_score_loss(y_arr, pb))

    pr_diffs = np.empty(n_bootstrap, dtype=float)
    roc_diffs = np.empty(n_bootstrap, dtype=float)
    brier_diffs = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        pr_diffs[i] = average_precision_score(y_arr[idx], pa[idx]) - average_precision_score(
            y_arr[idx], pb[idx]
        )
        roc_diffs[i] = roc_auc_score(y_arr[idx], pa[idx]) - roc_auc_score(y_arr[idx], pb[idx])
        brier_diffs[i] = brier_score_loss(y_arr[idx], pa[idx]) - brier_score_loss(
            y_arr[idx], pb[idx]
        )

    def _two_sided_boot_p(diffs: np.ndarray) -> float:
        p_pos = float(np.mean(diffs >= 0.0))
        p_neg = float(np.mean(diffs <= 0.0))
        return float(min(1.0, 2.0 * min(p_pos, p_neg)))

    alpha = (1.0 - ci) / 2.0

    # Exact McNemar's test on discordant classification outcomes
    correct_a = (pa >= threshold_a).astype(int) == y_arr
    correct_b = (pb >= threshold_b).astype(int) == y_arr
    n_a_only = int(np.sum(correct_a & ~correct_b))
    n_b_only = int(np.sum(~correct_a & correct_b))
    n_discordant = n_a_only + n_b_only
    mcnemar_p = (
        float(binomtest(min(n_a_only, n_b_only), n_discordant, 0.5).pvalue)
        if n_discordant > 0
        else 1.0
    )

    return {
        "model_a": name_a,
        "model_b": name_b,
        "pr_auc_diff": point_pr_diff,
        "pr_auc_diff_ci": (
            float(np.quantile(pr_diffs, alpha)),
            float(np.quantile(pr_diffs, 1.0 - alpha)),
        ),
        "pr_auc_p_value": _two_sided_boot_p(pr_diffs),
        "roc_auc_diff": point_roc_diff,
        "roc_auc_diff_ci": (
            float(np.quantile(roc_diffs, alpha)),
            float(np.quantile(roc_diffs, 1.0 - alpha)),
        ),
        "roc_auc_p_value": _two_sided_boot_p(roc_diffs),
        "brier_diff": point_brier_diff,
        "brier_diff_ci": (
            float(np.quantile(brier_diffs, alpha)),
            float(np.quantile(brier_diffs, 1.0 - alpha)),
        ),
        "brier_p_value": _two_sided_boot_p(brier_diffs),
        "mcnemar_a_only_correct": n_a_only,
        "mcnemar_b_only_correct": n_b_only,
        "mcnemar_p_value": mcnemar_p,
    }


def compute_lift_table(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Build a decile-level Cumulative Gain and Lift table ranked by predicted churn risk.

    Args:
        y_true: Ground-truth binary labels.
        y_proba: Predicted probabilities for Churn=1.
        n_bins: Number of risk quantiles (default 10 for deciles).

    Returns:
        DataFrame with one row per decile (1 = highest predicted risk).
    """
    y_arr, proba_arr = _validate_binary_inputs(y_true, y_proba)
    order = np.argsort(-proba_arr, kind="mergesort")
    y_sorted = y_arr[order]
    p_sorted = proba_arr[order]

    total_n = len(y_arr)
    total_pos = int(y_arr.sum())
    base_rate = total_pos / total_n if total_n > 0 else 0.0

    indices = np.array_split(np.arange(total_n), n_bins)
    rows = []
    cum_n = 0
    cum_pos = 0
    for decile, idx in enumerate(indices, start=1):
        if len(idx) == 0:
            continue
        n_bin = int(len(idx))
        pos_bin = int(y_sorted[idx].sum())
        cum_n += n_bin
        cum_pos += pos_bin

        bin_rate = pos_bin / n_bin
        cum_cust_share = cum_n / total_n
        bin_capture = (pos_bin / total_pos) if total_pos > 0 else 0.0
        cum_capture = (cum_pos / total_pos) if total_pos > 0 else 0.0
        lift = (bin_rate / base_rate) if base_rate > 0 else 0.0
        cum_lift = (cum_capture / cum_cust_share) if cum_cust_share > 0 else 0.0

        rows.append(
            {
                "decile": decile,
                "n_customers": n_bin,
                "cum_customer_share": float(cum_cust_share),
                "min_pred_proba": float(p_sorted[idx].min()),
                "max_pred_proba": float(p_sorted[idx].max()),
                "n_actual_churn": pos_bin,
                "churn_rate": float(bin_rate),
                "churn_capture": float(bin_capture),
                "cum_churn_capture": float(cum_capture),
                "lift": float(lift),
                "cum_lift": float(cum_lift),
            }
        )
    return pd.DataFrame(rows)


def classify_predictions(
    X: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Attach predicted probabilities, labels, and TP/TN/FP/FN tags to customer records."""
    y_true_arr, y_proba_arr = _validate_binary_inputs(y_true, y_proba)
    if len(X) != len(y_true_arr):
        raise ValueError(f"X has {len(X)} rows but y_true has {len(y_true_arr)} rows.")

    y_pred = (y_proba_arr >= threshold).astype(int)
    error_type = np.select(
        [
            (y_true_arr == 1) & (y_pred == 1),
            (y_true_arr == 1) & (y_pred == 0),
            (y_true_arr == 0) & (y_pred == 1),
            (y_true_arr == 0) & (y_pred == 0),
        ],
        list(ERROR_GROUP_ORDER),
        default="TN",
    )

    out = X.copy()
    out["actual_churn"] = y_true_arr
    out["pred_proba"] = y_proba_arr
    out["pred_churn"] = y_pred
    out["error_type"] = pd.Categorical(
        error_type, categories=list(ERROR_GROUP_ORDER), ordered=True
    )
    return out


def summarize_error_groups(error_df: pd.DataFrame) -> pd.DataFrame:
    """Profile TP, FN, FP, and TN groups to diagnose model errors."""
    if "error_type" not in error_df.columns or "pred_proba" not in error_df.columns:
        raise ValueError("error_df must come from classify_predictions().")

    total = len(error_df)
    rows: list[dict[str, Any]] = []
    for label in ERROR_GROUP_ORDER:
        sub = error_df[error_df["error_type"] == label]
        if sub.empty:
            continue
        row: dict[str, Any] = {
            "error_type": label,
            "n_customers": int(len(sub)),
            "share": float(len(sub) / total),
            "mean_pred_proba": float(sub["pred_proba"].mean()),
        }
        if "tenure" in sub.columns:
            row["mean_tenure"] = float(sub["tenure"].mean())
            row["median_tenure"] = float(sub["tenure"].median())
        if "MonthlyCharges" in sub.columns:
            row["mean_monthly_charges"] = float(sub["MonthlyCharges"].mean())
        if "Contract" in sub.columns:
            row["pct_month_to_month"] = float((sub["Contract"] == "Month-to-month").mean())
        if "InternetService" in sub.columns:
            row["pct_fiber_optic"] = float((sub["InternetService"] == "Fiber optic").mean())
        if "PaymentMethod" in sub.columns:
            row["pct_electronic_check"] = float((sub["PaymentMethod"] == "Electronic check").mean())
        if "TechSupport" in sub.columns:
            row["pct_no_tech_support"] = float((sub["TechSupport"] == "No").mean())
        if "OnlineSecurity" in sub.columns:
            row["pct_no_online_security"] = float((sub["OnlineSecurity"] == "No").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_subgroups(
    X: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    *,
    threshold: float = 0.5,
    slice_columns: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Evaluate classification performance across key business subgroups (Error Slicing).

    Detects blind spots where overall PR-AUC/Recall hides poor performance on specific
    customer cohorts (e.g., long-tenure customers or annual contract holders).

    Args:
        X: Feature DataFrame.
        y_true: Ground-truth binary Churn labels.
        y_proba: Predicted probabilities for Churn=1.
        threshold: Decision threshold.
        slice_columns: Optional columns to slice by; defaults to tenure_band, Contract,
            InternetService, and SeniorCitizen (whichever are available).

    Returns:
        DataFrame with one row per (slice_feature, subgroup) combination.
    """
    y_arr, proba_arr = _validate_binary_inputs(y_true, y_proba)
    work = X.copy()
    if "tenure" in work.columns and "tenure_band" not in work.columns:
        work["tenure_band"] = pd.cut(
            work["tenure"],
            bins=[-1, 12, 24, 48, 120],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        ).astype(str)

    if slice_columns is None:
        candidate_cols = ("tenure_band", "Contract", "InternetService", "SeniorCitizen")
        slice_cols = [c for c in candidate_cols if c in work.columns]
    else:
        slice_cols = [c for c in slice_columns if c in work.columns]

    total = len(work)
    rows: list[dict[str, Any]] = []
    for col in slice_cols:
        for val, idx in work.groupby(col, observed=False).groups.items():
            pos = work.index.get_indexer(idx)
            m = compute_metrics(y_arr[pos], proba_arr[pos], threshold=threshold)
            rows.append(
                {
                    "slice_feature": col,
                    "subgroup": str(val),
                    "n_customers": int(len(pos)),
                    "share": float(len(pos) / total),
                    "actual_churn_rate": float(y_arr[pos].mean()),
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "fn": m["fn"],
                    "fp": m["fp"],
                }
            )
    return pd.DataFrame(rows)


def evaluate_oof(
    pipeline: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    *,
    model_name: str = "model",
    threshold_strategy: str = "max_f1",
    min_recall: float = 0.80,
    beta: float = 2.0,
    value_tp: float = 300.0,
    save_rate: float = 0.30,
    cost_contact: float = 25.0,
    thresholds: np.ndarray | list[float] | None = None,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Evaluate a pipeline strictly on training out-of-fold predictions (no test leakage).

    Includes both full-OOF threshold tuning (for locking thresholds to apply to test)
    and leave-one-fold-out Nested OOF threshold evaluation (eliminating threshold
    selection optimism bias during Weeks 1-3 model comparisons), plus calibration
    diagnostics, decile lift, and subgroup error slicing.
    """
    y_train_arr = np.asarray(y_train, dtype=int)
    oof_proba = get_oof_proba(
        pipeline,
        X_train,
        y_train_arr,
        n_splits=n_splits,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    search_grid = DEFAULT_SEARCH_THRESHOLDS if thresholds is None else np.asarray(thresholds, dtype=float)
    display_grid = DEFAULT_DISPLAY_THRESHOLDS if thresholds is None else np.asarray(thresholds, dtype=float)

    thr_tbl_display = threshold_table(
        y_train_arr,
        oof_proba,
        thresholds=display_grid,
        value_tp=value_tp,
        save_rate=save_rate,
        cost_contact=cost_contact,
    )
    thr_max_f1 = find_optimal_threshold(
        y_train_arr, oof_proba, strategy="max_f1", thresholds=search_grid
    )
    thr_max_f2 = find_optimal_threshold(
        y_train_arr, oof_proba, strategy="max_fbeta", beta=beta, thresholds=search_grid
    )
    thr_min_recall = find_optimal_threshold(
        y_train_arr,
        oof_proba,
        strategy="min_recall",
        min_recall=min_recall,
        thresholds=search_grid,
    )
    thr_profit = find_optimal_threshold(
        y_train_arr,
        oof_proba,
        strategy="max_expected_profit",
        thresholds=search_grid,
        value_tp=value_tp,
        save_rate=save_rate,
        cost_contact=cost_contact,
    )
    optimal_thresholds = {
        "default": 0.50,
        "max_f1": thr_max_f1,
        "max_fbeta": thr_max_f2,
        "min_recall": thr_min_recall,
        "max_expected_profit": thr_profit,
    }
    if threshold_strategy not in ("max_f1", "max_fbeta", "min_recall", "max_expected_profit"):
        raise ValueError(f"Unknown threshold strategy: '{threshold_strategy}'.")
    selected_threshold = optimal_thresholds[threshold_strategy]

    # Unbiased leave-one-fold-out nested OOF threshold evaluations
    nested_max_f1 = evaluate_nested_oof_thresholds(
        y_train_arr,
        oof_proba,
        strategy="max_f1",
        thresholds=search_grid,
        n_splits=n_splits,
        random_state=random_state,
    )
    nested_min_recall = evaluate_nested_oof_thresholds(
        y_train_arr,
        oof_proba,
        strategy="min_recall",
        min_recall=min_recall,
        thresholds=search_grid,
        n_splits=n_splits,
        random_state=random_state,
    )
    nested_selected = (
        nested_max_f1
        if threshold_strategy == "max_f1"
        else nested_min_recall
        if threshold_strategy == "min_recall"
        else evaluate_nested_oof_thresholds(
            y_train_arr,
            oof_proba,
            strategy=threshold_strategy,
            min_recall=min_recall,
            beta=beta,
            value_tp=value_tp,
            save_rate=save_rate,
            cost_contact=cost_contact,
            thresholds=search_grid,
            n_splits=n_splits,
            random_state=random_state,
        )
    )

    metrics_default = compute_metrics(y_train_arr, oof_proba, threshold=0.50)
    metrics_max_f1 = compute_metrics(y_train_arr, oof_proba, threshold=thr_max_f1)
    metrics_max_f2 = compute_metrics(y_train_arr, oof_proba, threshold=thr_max_f2)
    metrics_min_recall = compute_metrics(y_train_arr, oof_proba, threshold=thr_min_recall)
    metrics_profit = compute_metrics(y_train_arr, oof_proba, threshold=thr_profit)
    metrics_selected = {
        "max_f1": metrics_max_f1,
        "max_fbeta": metrics_max_f2,
        "min_recall": metrics_min_recall,
        "max_expected_profit": metrics_profit,
    }[threshold_strategy]

    cal_bins, cal_summary = compute_calibration_summary(y_train_arr, oof_proba)
    lift_df = compute_lift_table(y_train_arr, oof_proba)
    fold_metrics = compute_oof_fold_metrics(
        y_train_arr,
        oof_proba,
        threshold=0.50,
        n_splits=n_splits,
        random_state=random_state,
    )
    error_df = classify_predictions(X_train, y_train_arr, oof_proba, threshold=selected_threshold)
    error_summary = summarize_error_groups(error_df)
    subgroup_df = evaluate_subgroups(X_train, y_train_arr, oof_proba, threshold=selected_threshold)

    metrics_rows = []
    for setting, m in (
        ("default_0.50", metrics_default),
        ("oof_max_f1", metrics_max_f1),
        (f"oof_max_f{beta:g}", metrics_max_f2),
        (f"oof_min_recall_{min_recall:.2f}", metrics_min_recall),
        ("oof_max_profit", metrics_profit),
    ):
        metrics_rows.append(
            {
                "model": model_name,
                "eval_split": "train_oof",
                "threshold_setting": setting,
                **m,
            }
        )

    return {
        "model": model_name,
        "eval_split": "train_oof",
        "oof_proba": oof_proba,
        "optimal_thresholds": optimal_thresholds,
        "selected_strategy": threshold_strategy,
        "selected_threshold": selected_threshold,
        "oof_metrics_default": metrics_default,
        "oof_metrics_max_f1": metrics_max_f1,
        "oof_metrics_max_fbeta": metrics_max_f2,
        "oof_metrics_min_recall": metrics_min_recall,
        "oof_metrics_profit": metrics_profit,
        "oof_metrics_selected": metrics_selected,
        "nested_oof_max_f1": nested_max_f1,
        "nested_oof_min_recall": nested_min_recall,
        "nested_oof_selected": nested_selected,
        "calibration_bins": cal_bins,
        "calibration_summary": cal_summary,
        "lift_table": lift_df,
        "fold_metrics": fold_metrics,
        "threshold_table_oof": thr_tbl_display,
        "metrics_rows": metrics_rows,
        "error_df": error_df,
        "error_summary": error_summary,
        "subgroup_metrics": subgroup_df,
    }


def evaluate(
    pipeline: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    *,
    model_name: str = "model",
    threshold_strategy: str = "max_f1",
    min_recall: float = 0.80,
    beta: float = 2.0,
    value_tp: float = 300.0,
    save_rate: float = 0.30,
    cost_contact: float = 25.0,
    thresholds: np.ndarray | list[float] | None = None,
    refit: bool = True,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run full leak-free evaluation: select thresholds on train OOF, evaluate on holdout test.

    Workflow:
      1. Unwrap fitted SearchCV if provided, and generate OOF probabilities on train.
      2. Select optimal thresholds ('max_f1', 'max_fbeta', 'min_recall', 'max_expected_profit')
         strictly on training OOF predictions (zero test leakage).
      3. Fit a fresh clone of the unwrapped pipeline on full train when refit=True.
      4. Evaluate holdout test metrics, calibration, decile lift, error profile, and
         subgroup error slicing at OOF-locked thresholds.
    """
    base_pipe = unwrap_estimator(pipeline)
    oof_result = evaluate_oof(
        base_pipe,
        X_train,
        y_train,
        model_name=model_name,
        threshold_strategy=threshold_strategy,
        min_recall=min_recall,
        beta=beta,
        value_tp=value_tp,
        save_rate=save_rate,
        cost_contact=cost_contact,
        thresholds=thresholds,
        n_splits=n_splits,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    fitted_pipeline = clone(base_pipe).fit(X_train, y_train) if refit else base_pipe
    y_test_arr = np.asarray(y_test, dtype=int)
    test_proba = np.asarray(fitted_pipeline.predict_proba(X_test)[:, 1], dtype=float)

    opt_thrs = oof_result["optimal_thresholds"]
    selected_threshold = oof_result["selected_threshold"]

    test_default = compute_metrics(y_test_arr, test_proba, threshold=0.50)
    test_max_f1 = compute_metrics(y_test_arr, test_proba, threshold=opt_thrs["max_f1"])
    test_max_f2 = compute_metrics(y_test_arr, test_proba, threshold=opt_thrs["max_fbeta"])
    test_min_recall = compute_metrics(y_test_arr, test_proba, threshold=opt_thrs["min_recall"])
    test_profit = compute_metrics(y_test_arr, test_proba, threshold=opt_thrs["max_expected_profit"])
    test_selected = {
        "max_f1": test_max_f1,
        "max_fbeta": test_max_f2,
        "min_recall": test_min_recall,
        "max_expected_profit": test_profit,
    }[threshold_strategy]

    cal_bins, cal_summary = compute_calibration_summary(y_test_arr, test_proba)
    lift_df = compute_lift_table(y_test_arr, test_proba)
    error_df = classify_predictions(X_test, y_test_arr, test_proba, threshold=selected_threshold)
    error_summary = summarize_error_groups(error_df)
    subgroup_df = evaluate_subgroups(X_test, y_test_arr, test_proba, threshold=selected_threshold)

    metrics_rows = []
    for setting, m in (
        ("default_0.50", test_default),
        ("oof_max_f1", test_max_f1),
        (f"oof_max_f{beta:g}", test_max_f2),
        (f"oof_min_recall_{min_recall:.2f}", test_min_recall),
        ("oof_max_profit", test_profit),
    ):
        metrics_rows.append(
            {
                "model": model_name,
                "eval_split": "holdout_test",
                "threshold_setting": setting,
                **m,
            }
        )

    display_grid = DEFAULT_DISPLAY_THRESHOLDS if thresholds is None else np.asarray(thresholds, dtype=float)
    return {
        "model": model_name,
        "eval_split": "holdout_test",
        "fitted_pipeline": fitted_pipeline,
        "oof_proba": oof_result["oof_proba"],
        "test_proba": test_proba,
        "optimal_thresholds": opt_thrs,
        "selected_strategy": threshold_strategy,
        "selected_threshold": selected_threshold,
        "oof_metrics_default": oof_result["oof_metrics_default"],
        "oof_metrics_selected": oof_result["oof_metrics_selected"],
        "nested_oof_max_f1": oof_result["nested_oof_max_f1"],
        "nested_oof_min_recall": oof_result["nested_oof_min_recall"],
        "nested_oof_selected": oof_result["nested_oof_selected"],
        "test_metrics_default": test_default,
        "test_metrics_max_f1": test_max_f1,
        "test_metrics_max_fbeta": test_max_f2,
        "test_metrics_min_recall": test_min_recall,
        "test_metrics_profit": test_profit,
        "test_metrics_selected": test_selected,
        "calibration_bins": cal_bins,
        "calibration_summary": cal_summary,
        "lift_table": lift_df,
        "fold_metrics": oof_result["fold_metrics"],
        "threshold_table_oof": oof_result["threshold_table_oof"],
        # Diagnostic only — never use test thresholds to retune!
        "threshold_table_test_diagnostic": threshold_table(
            y_test_arr,
            test_proba,
            thresholds=display_grid,
            value_tp=value_tp,
            save_rate=save_rate,
            cost_contact=cost_contact,
        ),
        "metrics_rows": metrics_rows,
        "error_df": error_df,
        "error_summary": error_summary,
        "subgroup_metrics": subgroup_df,
    }


def evaluate_models(
    pipelines: dict[str, BaseEstimator],
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | np.ndarray | None = None,
    *,
    threshold_strategy: str = "max_f1",
    min_recall: float = 0.80,
    beta: float = 2.0,
    value_tp: float = 300.0,
    save_rate: float = 0.30,
    cost_contact: float = 25.0,
    thresholds: np.ndarray | list[float] | None = None,
    refit: bool = True,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evaluate and rank multiple candidate pipelines using the shared evaluation protocol."""
    if not pipelines:
        raise ValueError("pipelines mapping must not be empty.")
    if (X_test is None) != (y_test is None):
        raise ValueError("Provide both X_test and y_test, or omit both for OOF-only mode.")

    details: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    for name, pipe in pipelines.items():
        if X_test is None:
            res = evaluate_oof(
                pipe,
                X_train,
                y_train,
                model_name=name,
                threshold_strategy=threshold_strategy,
                min_recall=min_recall,
                beta=beta,
                value_tp=value_tp,
                save_rate=save_rate,
                cost_contact=cost_contact,
                thresholds=thresholds,
                n_splits=n_splits,
                random_state=random_state,
                n_jobs=n_jobs,
            )
        else:
            res = evaluate(
                pipe,
                X_train,
                y_train,
                X_test,
                y_test,
                model_name=name,
                threshold_strategy=threshold_strategy,
                min_recall=min_recall,
                beta=beta,
                value_tp=value_tp,
                save_rate=save_rate,
                cost_contact=cost_contact,
                thresholds=thresholds,
                refit=refit,
                n_splits=n_splits,
                random_state=random_state,
                n_jobs=n_jobs,
            )
        details[name] = res
        all_rows.extend(res["metrics_rows"])

    summary_df = (
        pd.DataFrame(all_rows)
        .sort_values(["pr_auc", "f1", "recall"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    return summary_df, details


def _maybe_save_figure(fig: plt.Figure, save_path: Path | None, dpi: int = 300) -> None:
    """Save figure to disk at 300 DPI when save_path is specified."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")


def plot_confusion_matrix(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    title: str = "Confusion Matrix",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot a formatted confusion matrix with counts and row-wise percentages."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

    row_sums = cm.sum(axis=1, keepdims=True)
    for (i, j), text in np.ndenumerate(disp.text_):
        pct = (cm[i, j] / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
        text.set_text(f"{cm[i, j]:,}\n({pct:.1f}%)")

    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_roc_pr_curves(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    title_prefix: str = "",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot ROC and Precision-Recall curves side by side for multiple models."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.5, 5))

    prevalence: float | None = None
    for name, (y_true, y_proba) in results.items():
        y_arr, proba_arr = _validate_binary_inputs(y_true, y_proba)
        if prevalence is None:
            prevalence = float(y_arr.mean())

        fpr, tpr, _ = roc_curve(y_arr, proba_arr)
        roc_auc = roc_auc_score(y_arr, proba_arr)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_arr, proba_arr)
        pr_auc = average_precision_score(y_arr, proba_arr)
        ax_pr.plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC = 0.500)")
    ax_roc.set_title(f"{title_prefix}ROC Curve")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.grid(True, alpha=0.25)
    ax_roc.legend(loc="lower right")

    if prevalence is not None:
        ax_pr.axhline(
            prevalence,
            color="gray",
            linestyle="--",
            alpha=0.7,
            label=f"Baseline Churn Rate ({prevalence:.3f})",
        )
    ax_pr.set_title(f"{title_prefix}Precision-Recall Curve")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.grid(True, alpha=0.25)
    ax_pr.legend(loc="upper right")

    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_calibration_curve(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_bins: int = 10,
    title_prefix: str = "",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot reliability diagram and predicted probability distributions side by side."""
    fig, (ax_cal, ax_hist) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for name, (y_true, y_proba) in results.items():
        y_arr, proba_arr = _validate_binary_inputs(y_true, y_proba)
        prob_true, prob_pred = calibration_curve(y_arr, proba_arr, n_bins=n_bins, strategy="quantile")
        brier = brier_score_loss(y_arr, proba_arr)
        _, cal_sum = compute_calibration_summary(y_arr, proba_arr, n_bins=n_bins)
        ax_cal.plot(
            prob_pred,
            prob_true,
            marker="o",
            linewidth=2,
            label=f"{name} (Brier={brier:.3f}, ECE={cal_sum['ece']:.3f})",
        )
        ax_hist.hist(
            proba_arr,
            bins=20,
            range=(0.0, 1.0),
            alpha=0.45,
            density=True,
            label=f"{name} (mean={proba_arr.mean():.2f})",
        )

    ax_cal.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfectly Calibrated")
    ax_cal.set_title(f"{title_prefix}Calibration Curve (Reliability Diagram)")
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Churn Frequency")
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.02)
    ax_cal.grid(True, alpha=0.25)
    ax_cal.legend(loc="upper left", fontsize=8.5)

    ax_hist.set_title(f"{title_prefix}Predicted Probability Distribution")
    ax_hist.set_xlabel("Predicted Probability (Churn = 1)")
    ax_hist.set_ylabel("Density")
    ax_hist.grid(True, alpha=0.25)
    ax_hist.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_gain_lift_curves(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_bins: int = 10,
    title_prefix: str = "",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot Cumulative Gain and Cumulative Lift curves across risk deciles."""
    fig, (ax_gain, ax_lift) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    base_rate: float | None = None
    for name, (y_true, y_proba) in results.items():
        y_arr, proba_arr = _validate_binary_inputs(y_true, y_proba)
        if base_rate is None:
            base_rate = float(y_arr.mean())
        lt = compute_lift_table(y_arr, proba_arr, n_bins=n_bins)
        x_pct = np.concatenate([[0.0], lt["cum_customer_share"].to_numpy() * 100.0])
        y_gain = np.concatenate([[0.0], lt["cum_churn_capture"].to_numpy() * 100.0])

        top20_row = lt.iloc[min(1, len(lt) - 1)]
        ax_gain.plot(
            x_pct,
            y_gain,
            marker="o",
            linewidth=2,
            label=f"{name} (Top 20% = {top20_row['cum_churn_capture']*100:.1f}%)",
        )
        ax_lift.plot(
            lt["cum_customer_share"].to_numpy() * 100.0,
            lt["cum_lift"].to_numpy(),
            marker="s",
            linewidth=2,
            label=f"{name} (Top 10% Lift = {lt.iloc[0]['cum_lift']:.2f}x)",
        )

    ax_gain.plot([0, 100], [0, 100], "k--", alpha=0.5, label="Random Targeting")
    if base_rate is not None and base_rate > 0:
        ax_gain.plot(
            [0, base_rate * 100.0, 100],
            [0, 100, 100],
            color="gray",
            linestyle=":",
            alpha=0.7,
            label="Ideal Model",
        )
    ax_gain.set_title(f"{title_prefix}Cumulative Gain Curve")
    ax_gain.set_xlabel("Top Customers Targeted (%)")
    ax_gain.set_ylabel("Cumulative Churners Captured (%)")
    ax_gain.grid(True, alpha=0.25)
    ax_gain.legend(loc="lower right", fontsize=8.5)

    ax_lift.axhline(1.0, color="black", linestyle="--", alpha=0.5, label="Random Baseline (1.0x)")
    ax_lift.set_title(f"{title_prefix}Cumulative Lift Curve")
    ax_lift.set_xlabel("Top Customers Targeted (%)")
    ax_lift.set_ylabel("Cumulative Lift (x over Random)")
    ax_lift.grid(True, alpha=0.25)
    ax_lift.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_threshold_tradeoff(
    tbl: pd.DataFrame,
    optimal_thresholds: dict[str, float] | None = None,
    title: str = "Precision, Recall, and F1 vs. Decision Threshold",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot Precision, Recall, F1, F2, and flagged rate across candidate thresholds."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(tbl["threshold"], tbl["precision"], marker="o", linewidth=2, label="Precision")
    ax.plot(tbl["threshold"], tbl["recall"], marker="s", linewidth=2, label="Recall")
    ax.plot(tbl["threshold"], tbl["f1"], marker="^", linewidth=2.2, label="F1-score")
    if "f2" in tbl.columns:
        ax.plot(tbl["threshold"], tbl["f2"], marker="d", linewidth=1.8, linestyle="--", label="F2-score (Recall-focused)")
    if "flagged_rate" in tbl.columns:
        ax.plot(
            tbl["threshold"],
            tbl["flagged_rate"],
            linestyle=":",
            color="gray",
            linewidth=1.6,
            label="Flagged Customer Rate",
        )

    if optimal_thresholds:
        style_map = {
            "default": ("#666666", "--"),
            "max_f1": ("#d62728", "-."),
            "max_fbeta": ("#9467bd", "-."),
            "min_recall": ("#2ca02c", ":"),
            "max_expected_profit": ("#8c564b", "--"),
        }
        for label, thr in optimal_thresholds.items():
            color, ls = style_map.get(label, ("#17becf", "--"))
            ax.axvline(
                thr,
                color=color,
                linestyle=ls,
                linewidth=1.5,
                alpha=0.85,
                label=f"{label} (t={thr:.2f})",
            )

    ax.set_title(title)
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score / Share")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8.5, ncol=2)
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_error_profile(
    error_summary: pd.DataFrame,
    title: str = "Customer Profile by Prediction Outcome (TP / FN / FP / TN)",
    save_path: Path | None = None,
) -> plt.Figure:
    """Visualize key customer characteristics across TP, FN, FP, and TN groups."""
    metrics_to_plot = [
        ("mean_tenure", "Mean Tenure (Months)", False),
        ("mean_monthly_charges", "Mean Monthly Charges ($)", False),
        ("pct_month_to_month", "Month-to-Month Contract (%)", True),
    ]
    available = [item for item in metrics_to_plot if item[0] in error_summary.columns]
    if not available:
        available = [("mean_pred_proba", "Mean Predicted Probability", False)]

    fig, axes = plt.subplots(1, len(available), figsize=(4.5 * len(available), 4.5))
    if len(available) == 1:
        axes = [axes]

    palette = {"TP": "#2ca02c", "FN": "#d62728", "FP": "#ff7f0e", "TN": "#1f77b4"}
    labels = error_summary["error_type"].astype(str).tolist()
    colors = [palette.get(lbl, "#7f7f7f") for lbl in labels]

    for ax, (col, ylabel, is_pct) in zip(axes, available):
        vals = error_summary[col].to_numpy(dtype=float) * (100.0 if is_pct else 1.0)
        bars = ax.bar(labels, vals, color=colors, edgecolor="black", alpha=0.88)
        for bar, val in zip(bars, vals):
            fmt = f"{val:.1f}%" if is_pct else f"{val:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (vals.max() * 0.02 if len(vals) and vals.max() > 0 else 0.5),
                fmt,
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylim(0, vals.max() * 1.15 if len(vals) and vals.max() > 0 else 1.0)
        ax.set_xlabel("Outcome Group")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_subgroup_metrics(
    subgroup_df: pd.DataFrame,
    *,
    metric: str = "recall",
    title: str = "Subgroup Error Slicing — Recall & Churn Rate by Customer Cohort",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot subgroup metric alongside actual churn rate to reveal model blind spots."""
    work = subgroup_df.copy()
    work["label"] = work["slice_feature"].astype(str) + ": " + work["subgroup"].astype(str)
    work = work.sort_values(metric, ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, max(4.8, 0.42 * len(work) + 1.4)))
    y = np.arange(len(work))
    vals = work[metric].to_numpy(dtype=float) * 100.0
    churn_rates = work["actual_churn_rate"].to_numpy(dtype=float) * 100.0

    bars = ax.barh(y, vals, color="#4c78a8", edgecolor="black", alpha=0.88, label=f"{metric.upper()} (%)")
    ax.scatter(
        churn_rates,
        y,
        color="#d62728",
        zorder=5,
        s=45,
        label="Actual Churn Rate (%)",
    )
    for bar, val, cr, n_cust in zip(bars, vals, churn_rates, work["n_customers"]):
        # Place label cleanly to the right of both the Recall bar and the red Churn Rate dot
        label_x = max(val, cr) + 2.2
        ax.text(
            label_x,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}% (n={int(n_cust)})",
            va="center",
            fontsize=8.5,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(work["label"])
    ax.set_xlabel("Percentage (%)")
    ax.set_ylabel("Customer Subgroup")
    ax.set_title(title)
    max_x = max(float(np.maximum(vals, churn_rates).max()), 1.0) if len(work) else 100.0
    ax.set_xlim(0, max(108.0, max_x + 26.0))
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig
