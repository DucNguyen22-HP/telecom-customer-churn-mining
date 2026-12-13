"""Model evaluation metrics, out-of-fold threshold tuning, and diagnostic plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.preprocessing import N_SPLITS, RANDOM_STATE


def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute classification metrics at a specified probability threshold.

    Args:
        y_true: Ground-truth binary labels.
        y_proba: Predicted probabilities for the positive class.
        threshold: Decision threshold in [0, 1].

    Returns:
        Dictionary of evaluation metrics.
    """
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def get_oof_proba(
    pipeline: ImbPipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> np.ndarray:
    """Generate out-of-fold predicted probabilities on training data for threshold selection.

    Args:
        pipeline: Unfitted or cloned pipeline.
        X_train: Training features.
        y_train: Training target.

    Returns:
        1D array of out-of-fold probabilities for class 1.
    """
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)
    return proba[:, 1]


def threshold_table(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, and flagged counts across candidate thresholds.

    Args:
        y_true: Ground-truth labels.
        y_proba: Predicted positive-class probabilities.
        thresholds: Candidate threshold array; defaults to 0.10..0.90 step 0.05.

    Returns:
        DataFrame summarizing metrics per threshold.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    rows = []
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "n_flagged": int(y_pred.sum()),
            }
        )
    return pd.DataFrame(rows)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    strategy: str = "max_f1",
    min_recall: float = 0.80,
) -> float:
    """Select optimal probability threshold according to the chosen strategy.

    Args:
        y_true: Ground-truth labels (use out-of-fold train predictions, never test).
        y_proba: Predicted probabilities.
        strategy: 'max_f1' or 'min_recall'.
        min_recall: Minimum recall constraint when strategy == 'min_recall'.

    Returns:
        Selected probability threshold.
    """
    tbl = threshold_table(y_true, y_proba)
    if strategy == "max_f1":
        best_idx = tbl["f1"].idxmax()
        return float(tbl.loc[best_idx, "threshold"])
    if strategy == "min_recall":
        eligible = tbl[tbl["recall"] >= min_recall]
        if eligible.empty:
            return float(tbl.loc[tbl["recall"].idxmax(), "threshold"])
        return float(eligible.loc[eligible["precision"].idxmax(), "threshold"])
    raise ValueError(f"Unknown threshold strategy: {strategy}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
) -> plt.Figure:
    """Plot a formatted confusion matrix figure.

    Args:
        y_true: Ground-truth labels.
        y_pred: Binary predictions.
        title: Figure title.

    Returns:
        Matplotlib Figure instance.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    return fig


def plot_roc_pr_curves(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
) -> plt.Figure:
    """Plot ROC and Precision-Recall curves side by side for multiple models.

    Args:
        results: Mapping of model_name -> (y_true, y_proba).

    Returns:
        Matplotlib Figure with two subplots.
    """
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))

    for name, (y_true, y_proba) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = roc_auc_score(y_true, y_proba)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = average_precision_score(y_true, y_proba)
        ax_pr.plot(rec, prec, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_title("ROC Curve")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")

    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right")
    plt.tight_layout()
    return fig
