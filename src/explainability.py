"""Model explainability using SHAP, native feature importance, calibration-safe risk
segmentation, and data-driven retention strategy recommendations.

Supports multi-step scikit-learn and imbalanced-learn pipelines (including SMOTE and
SMOTENC pipelines where resampling occurs before encoding), preserves original-scale
display values for SHAP plots, explicitly tracks SHAP output units (log-odds vs
probability), and provides mathematical additivity verification.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from scipy.stats import chi2_contingency
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.evaluation import RANDOM_STATE, unwrap_estimator

RISK_LABELS = ["Low", "Medium", "High"]
SHAP_DISCLAIMER = (
    "Lưu ý: SHAP giải thích mức đóng góp của từng đặc trưng vào dự đoán của mô hình, "
    "không chứng minh quan hệ nhân quả."
)
_TRANSFORMER_PREFIXES = ("numeric__", "categorical__", "num__", "cat__")
_SCALER_TYPES = (StandardScaler, MinMaxScaler, RobustScaler)


def clean_feature_name(raw_name: str) -> str:
    """Remove ColumnTransformer step prefixes to make feature labels report-ready."""
    for prefix in _TRANSFORMER_PREFIXES:
        if raw_name.startswith(prefix):
            return raw_name[len(prefix) :]
    return raw_name


def _extract_transform_steps_and_model(
    pipeline: BaseEstimator,
) -> tuple[list[tuple[str, BaseEstimator]], BaseEstimator]:
    """Extract non-resampling transform steps and the final classifier from any Pipeline.

    Handles:
      - sklearn.pipeline.Pipeline([('preprocessor', ...), ('model', ...)])
      - imblearn.pipeline.Pipeline([('preprocessor', ...), ('sampler', SMOTE()), ('model', ...)])
      - Multi-step SMOTENC pipelines ([('imputer', ...), ('sampler', SMOTENC()), ('encoder', ...), ('model', ...)])
      - Fitted SearchCV wrappers (unwrapped automatically via best_estimator_).
    """
    est = unwrap_estimator(pipeline)
    if not hasattr(est, "steps") or len(est.steps) < 2:
        raise ValueError(
            "pipeline must be a fitted sklearn/imblearn Pipeline with at least one "
            "preprocessing step and a final model step."
        )
    final_model = est.steps[-1][1]
    transform_steps: list[tuple[str, BaseEstimator]] = []
    for name, step in est.steps[:-1]:
        if step is None or step == "passthrough":
            continue
        # Resamplers (SMOTE, SMOTENC, RandomUnderSampler) only run during fit, never transform
        if hasattr(step, "fit_resample") and not hasattr(step, "transform"):
            continue
        transform_steps.append((name, step))
    if not transform_steps:
        raise ValueError("pipeline does not contain any feature transformation step.")
    return transform_steps, final_model


def get_transformed_data(
    pipeline: BaseEstimator,
    X: pd.DataFrame,
    *,
    clean_names: bool = True,
) -> pd.DataFrame:
    """Transform input features through all non-resampling pipeline steps into a dense DataFrame.

    Safely handles both dense numpy outputs and scipy sparse matrices across single-step
    and multi-step preprocessing pipelines.
    """
    transform_steps, _ = _extract_transform_steps_and_model(pipeline)
    current: Any = X
    last_named_step: BaseEstimator | None = None

    for _, step in transform_steps:
        current = step.transform(current)
        if hasattr(step, "get_feature_names_out"):
            last_named_step = step

    X_dense = current.toarray() if sparse.issparse(current) else np.asarray(current)

    if last_named_step is not None:
        raw_names = [str(name) for name in last_named_step.get_feature_names_out()]
    elif isinstance(X, pd.DataFrame) and X_dense.shape[1] == X.shape[1]:
        raw_names = [str(c) for c in X.columns]
    else:
        raw_names = [f"feature_{i}" for i in range(X_dense.shape[1])]

    feature_names = [clean_feature_name(n) for n in raw_names] if clean_names else raw_names
    return pd.DataFrame(X_dense, columns=feature_names, index=X.index, dtype=float)


def get_display_data(
    pipeline: BaseEstimator,
    X: pd.DataFrame,
    X_trans: pd.DataFrame,
) -> pd.DataFrame:
    """Recover original-scale numeric feature values (post-imputation, pre-scaling) for SHAP plots.

    Prevents Waterfall and Dependence plots from showing opaque Z-scores such as
    '-1.236 = tenure' instead of meaningful units like '2 = tenure'.
    """
    transform_steps, _ = _extract_transform_steps_and_model(pipeline)
    display_df = X_trans.copy()

    # Handle standard single ColumnTransformer pipelines (TV2/TV4 standard architecture)
    if len(transform_steps) == 1 and isinstance(transform_steps[0][1], ColumnTransformer):
        ct = transform_steps[0][1]
        for _, sub_trans, sub_cols in ct.transformers_:
            if sub_trans in ("drop", "passthrough") or not isinstance(sub_cols, (list, tuple, pd.Index)):
                continue
            unscaled_vals = None
            if isinstance(sub_trans, Pipeline) and len(sub_trans.steps) >= 1:
                if isinstance(sub_trans.steps[-1][1], _SCALER_TYPES):
                    if len(sub_trans.steps) > 1:
                        unscaled_vals = sub_trans[:-1].transform(X[list(sub_cols)])
                    else:
                        unscaled_vals = X[list(sub_cols)].to_numpy(dtype=float)
            elif isinstance(sub_trans, _SCALER_TYPES):
                unscaled_vals = X[list(sub_cols)].to_numpy(dtype=float)

            if unscaled_vals is not None:
                arr = unscaled_vals.toarray() if sparse.issparse(unscaled_vals) else np.asarray(unscaled_vals, dtype=float)
                for j, col in enumerate(sub_cols):
                    for candidate in (col, f"numeric__{col}", f"num__{col}"):
                        if candidate in display_df.columns:
                            display_df[candidate] = arr[:, j]
                            break
        return display_df

    # Generic fallback for multi-step pipelines: recover numeric columns via inverse_transform if present
    for _, step in transform_steps:
        if isinstance(step, _SCALER_TYPES) and hasattr(step, "inverse_transform"):
            try:
                inv = step.inverse_transform(X_trans.to_numpy(dtype=float))
                return pd.DataFrame(inv, columns=X_trans.columns, index=X_trans.index, dtype=float)
            except Exception:
                pass
    return display_df


def get_shap_output_unit(pipeline: BaseEstimator) -> str:
    """Identify the mathematical scale ('log-odds' or 'probability') of SHAP values."""
    _, model = _extract_transform_steps_and_model(pipeline)
    model_name = type(model).__name__
    is_linear = isinstance(model, LogisticRegression) or (
        hasattr(model, "coef_") and not hasattr(model, "feature_importances_")
    )
    if is_linear:
        return "log-odds"
    if any(token in model_name for token in ("XGB", "LGBM", "CatBoost", "GradientBoosting", "HistGradientBoosting")):
        return "log-odds"
    return "probability"


def _select_positive_class_explanation(explanation: shap.Explanation) -> shap.Explanation:
    """Ensure binary classifier SHAP Explanation contains 2D values for Churn=1."""
    if explanation.values.ndim == 3:
        return explanation[:, :, 1]
    return explanation


def compute_shap_values(
    pipeline: BaseEstimator,
    X_explain: pd.DataFrame,
    X_background: pd.DataFrame | None = None,
    *,
    max_background: int = 500,
    random_state: int = RANDOM_STATE,
    clean_names: bool = True,
    linear_perturbation: str = "interventional",
    use_display_data: bool = True,
) -> shap.Explanation:
    """Compute SHAP values for the positive churn class (Churn=1).

    Pass X_background=X_train whenever available so LinearExplainer anchors expectations
    on the training distribution rather than test rows. Preserves original-scale numeric
    values in explanation.display_data for human-readable Waterfall plots.

    Args:
        pipeline: Fitted sklearn/imblearn Pipeline (or fitted SearchCV).
        X_explain: Feature DataFrame whose predictions should be explained.
        X_background: Optional training feature DataFrame used as SHAP background.
        max_background: Maximum rows sampled from X_background.
        random_state: Random seed for background subsampling.
        clean_names: If True, strip transformer prefixes from feature names.
        linear_perturbation: 'interventional' (Independent masker) or
            'correlation_dependent' (accounts for feature collinearity in linear models).
        use_display_data: If True, attach unscaled numeric feature values to display_data.

    Returns:
        shap.Explanation object for class 1 (Churn) with clean feature names and display_data.
    """
    _, model = _extract_transform_steps_and_model(pipeline)
    X_exp_trans = get_transformed_data(pipeline, X_explain, clean_names=clean_names)

    bg_source = X_background if X_background is not None else X_explain
    if len(bg_source) > max_background:
        bg_source = bg_source.sample(n=max_background, random_state=random_state)
    X_bg_trans = get_transformed_data(pipeline, bg_source, clean_names=clean_names)

    model_class_name = type(model).__name__
    is_linear = isinstance(model, LogisticRegression) or (
        hasattr(model, "coef_") and not hasattr(model, "feature_importances_")
    )
    is_tree = hasattr(model, "tree_") or hasattr(model, "estimators_") or "XGB" in model_class_name

    if is_linear:
        if linear_perturbation == "correlation_dependent":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                explainer = shap.LinearExplainer(
                    model, X_bg_trans, feature_perturbation="correlation_dependent"
                )
            explanation = explainer(X_exp_trans)
        elif linear_perturbation == "interventional":
            masker = shap.maskers.Independent(X_bg_trans, max_samples=len(X_bg_trans))
            explainer = shap.LinearExplainer(model, masker)
            explanation = explainer(X_exp_trans)
        else:
            raise ValueError(
                f"Unknown linear_perturbation='{linear_perturbation}'. "
                "Use 'interventional' or 'correlation_dependent'."
            )
    elif is_tree:
        explainer = shap.TreeExplainer(model)
        explanation = explainer(X_exp_trans)
    else:
        explainer = shap.Explainer(model.predict_proba, X_bg_trans)
        explanation = explainer(X_exp_trans)

    explanation = _select_positive_class_explanation(explanation)
    explanation.feature_names = list(X_exp_trans.columns)
    if use_display_data:
        display_df = get_display_data(pipeline, X_explain, X_exp_trans)
        explanation.display_data = display_df.to_numpy(dtype=float)
    return explanation


def check_shap_additivity(
    pipeline: BaseEstimator,
    X_explain: pd.DataFrame,
    explanation: shap.Explanation,
    *,
    atol: float = 1e-2,
) -> dict[str, float | str | bool]:
    """Verify the SHAP local accuracy (additivity) axiom: base_value + sum(shap) == f(x).

    Confirms mathematically that class slicing, feature ordering, and transformer alignment
    are exact for both log-odds models (LR, XGBoost) and probability-scale tree models (DT, RF).
    """
    _, model = _extract_transform_steps_and_model(pipeline)
    X_trans = get_transformed_data(pipeline, X_explain, clean_names=False)
    unit = get_shap_output_unit(pipeline)

    if unit == "log-odds":
        if "XGB" in type(model).__name__:
            model_out = np.asarray(model.predict(X_trans.to_numpy(), output_margin=True), dtype=float).ravel()
        elif hasattr(model, "decision_function"):
            model_out = np.asarray(model.decision_function(X_trans.to_numpy()), dtype=float).ravel()
        else:
            probs = np.clip(model.predict_proba(X_trans.to_numpy())[:, 1], 1e-15, 1.0 - 1e-15)
            model_out = np.log(probs / (1.0 - probs))
    else:
        model_out = np.asarray(model.predict_proba(X_trans.to_numpy())[:, 1], dtype=float).ravel()

    base_vals = np.asarray(explanation.base_values, dtype=float).ravel()
    if len(base_vals) == 1:
        base_vals = np.repeat(base_vals[0], len(X_explain))
    reconstructed = base_vals + np.asarray(explanation.values, dtype=float).sum(axis=1)
    diffs = np.abs(reconstructed - model_out)

    max_err = float(np.max(diffs))
    mean_err = float(np.mean(diffs))
    return {
        "output_unit": unit,
        "max_abs_error": max_err,
        "mean_abs_error": mean_err,
        "tolerance": float(atol),
        "passed": bool(max_err <= atol),
    }


def shap_importance_table(explanation: shap.Explanation) -> pd.DataFrame:
    """Summarize global feature importance by mean absolute SHAP value."""
    values = np.asarray(explanation.values, dtype=float)
    mean_abs = np.abs(values).mean(axis=0)
    mean_signed = values.mean(axis=0)
    std_vals = values.std(axis=0)
    total = float(mean_abs.sum())
    shares = (mean_abs / total) if total > 0 else np.zeros_like(mean_abs)

    df = (
        pd.DataFrame(
            {
                "feature": list(explanation.feature_names),
                "mean_abs_shap": mean_abs,
                "mean_shap": mean_signed,
                "std_shap": std_vals,
                "shap_share": shares,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    df["shap_rank"] = np.arange(1, len(df) + 1)
    return df


def map_to_original_feature(
    transformed_name: str,
    original_columns: list[str] | tuple[str, ...],
) -> str:
    """Map an encoded feature name back to its original Telco column name."""
    cleaned = clean_feature_name(transformed_name)
    if cleaned in original_columns:
        return cleaned
    candidates = [col for col in original_columns if cleaned.startswith(f"{col}_")]
    if candidates:
        return max(candidates, key=len)
    return cleaned


def aggregate_shap_by_original_feature(
    explanation: shap.Explanation,
    original_columns: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Aggregate one-hot encoded SHAP values back to original Telco features via additivity."""
    values = np.asarray(explanation.values, dtype=float)
    feat_names = list(explanation.feature_names)

    group_indices: dict[str, list[int]] = {}
    for idx, fname in enumerate(feat_names):
        orig = map_to_original_feature(fname, original_columns)
        group_indices.setdefault(orig, []).append(idx)

    rows = []
    for orig, indices in group_indices.items():
        combined = values[:, indices].sum(axis=1)
        rows.append(
            {
                "original_feature": orig,
                "n_encoded_cols": len(indices),
                "mean_abs_shap": float(np.abs(combined).mean()),
                "mean_shap": float(combined.mean()),
                "std_shap": float(combined.std()),
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    total = float(df["mean_abs_shap"].sum())
    df["shap_share"] = (df["mean_abs_shap"] / total) if total > 0 else 0.0
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def model_feature_importance(
    pipeline: BaseEstimator,
    *,
    clean_names: bool = True,
) -> pd.DataFrame:
    """Extract native feature importance from a fitted pipeline's final model step."""
    transform_steps, model = _extract_transform_steps_and_model(pipeline)
    last_named_step = None
    for _, step in transform_steps:
        if hasattr(step, "get_feature_names_out"):
            last_named_step = step

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float).ravel()
        signed = None
        imp_type = "tree_importance"
    elif hasattr(model, "coef_"):
        signed = np.asarray(model.coef_, dtype=float).ravel()
        importances = np.abs(signed)
        imp_type = "abs_linear_coef"
    else:
        raise ValueError(
            f"Model {type(model).__name__} does not expose feature_importances_ or coef_."
        )

    if last_named_step is not None:
        raw_names = [str(name) for name in last_named_step.get_feature_names_out()]
    else:
        raw_names = [f"feature_{i}" for i in range(len(importances))]
    names = [clean_feature_name(n) for n in raw_names] if clean_names else raw_names

    total = float(importances.sum())
    shares = (importances / total) if total > 0 else np.zeros_like(importances)
    data: dict[str, Any] = {
        "feature": names,
        "model_importance": importances,
        "model_share": shares,
        "importance_type": imp_type,
    }
    if signed is not None:
        data["signed_coef"] = signed

    df = pd.DataFrame(data).sort_values("model_importance", ascending=False).reset_index(drop=True)
    df["model_rank"] = np.arange(1, len(df) + 1)
    return df


def compare_shap_and_importance(
    explanation: shap.Explanation,
    pipeline: BaseEstimator,
    *,
    clean_names: bool = True,
) -> pd.DataFrame:
    """Compare global SHAP ranking against native model feature importance."""
    shap_df = shap_importance_table(explanation)
    imp_df = model_feature_importance(pipeline, clean_names=clean_names)
    merged = shap_df.merge(imp_df, on="feature", how="inner")
    merged["rank_diff"] = merged["shap_rank"] - merged["model_rank"]
    return merged.sort_values("shap_rank").reset_index(drop=True)


def select_representative_cases(
    X: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Select illustrative TP (high risk), FP (false alarm), and FN (missed churn) cases."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_proba, dtype=float)
    y_pred = (p_arr >= threshold).astype(int)

    cases: dict[str, dict[str, Any]] = {}

    tp_pos = np.where((y_arr == 1) & (y_pred == 1))[0]
    if len(tp_pos) > 0:
        chosen = int(tp_pos[np.argmax(p_arr[tp_pos])])
        cases["high_risk_tp"] = _build_case_record("High-Risk True Positive (TP)", chosen, X, y_arr, p_arr, y_pred)

    fp_pos = np.where((y_arr == 0) & (y_pred == 1))[0]
    if len(fp_pos) > 0:
        chosen = int(fp_pos[np.argmax(p_arr[fp_pos])])
        cases["false_positive"] = _build_case_record("False Positive (FP)", chosen, X, y_arr, p_arr, y_pred)

    fn_pos = np.where((y_arr == 1) & (y_pred == 0))[0]
    if len(fn_pos) > 0:
        chosen = int(fn_pos[np.argmin(p_arr[fn_pos])])
        cases["false_negative"] = _build_case_record("False Negative (FN)", chosen, X, y_arr, p_arr, y_pred)

    return cases


def _build_case_record(
    label: str,
    pos: int,
    X: pd.DataFrame,
    y_arr: np.ndarray,
    p_arr: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Build structured metadata for a selected individual customer case."""
    row = X.iloc[pos]
    key_cols = [
        c
        for c in ("tenure", "Contract", "InternetService", "MonthlyCharges", "PaymentMethod", "TechSupport")
        if c in X.columns
    ]
    profile = {}
    for col in key_cols:
        val = row[col]
        profile[col] = val.item() if hasattr(val, "item") else val
    return {
        "case_label": label,
        "row_pos": pos,
        "index": X.index[pos].item() if hasattr(X.index[pos], "item") else X.index[pos],
        "actual_churn": int(y_arr[pos]),
        "pred_proba": float(p_arr[pos]),
        "pred_churn": int(y_pred[pos]),
        "profile": profile,
    }


def assign_risk_segment(
    y_proba: np.ndarray | pd.Series,
    low: float = 0.30,
    high: float = 0.60,
    *,
    method: str = "threshold",
    low_quantile: float = 0.60,
    high_quantile: float = 0.80,
) -> pd.Series:
    """Segment customers into Low, Medium, or High churn risk tiers.

    Two modes:
      - method='threshold' (default): Fixed probability cutoffs (p < low, low <= p < high,
        p >= high). Best when probabilities are well-calibrated.
      - method='quantile': Rank-percentile tiers (bottom low_quantile = Low, middle = Medium,
        top (1 - high_quantile) = High). Immune to probability distortion caused by
        class_weight='balanced' or SMOTE.

    Returns:
        Ordered categorical Series with labels ['Low', 'Medium', 'High'].
    """
    proba_arr = np.asarray(y_proba, dtype=float)
    if not np.isfinite(proba_arr).all() or (proba_arr < 0.0).any() or (proba_arr > 1.0).any():
        raise ValueError("y_proba must contain finite probabilities in [0, 1].")

    if method == "threshold":
        if not (0.0 < low < high < 1.0):
            raise ValueError(f"Thresholds must satisfy 0 < low < high < 1, got low={low}, high={high}")
        labels = np.where(
            proba_arr < low,
            "Low",
            np.where(proba_arr < high, "Medium", "High"),
        )
    elif method == "quantile":
        if not (0.0 < low_quantile < high_quantile < 1.0):
            raise ValueError(
                f"Quantiles must satisfy 0 < low_quantile < high_quantile < 1, "
                f"got low_quantile={low_quantile}, high_quantile={high_quantile}"
            )
        # Percentile ranks in (0, 1]; handles ties gracefully without empty/duplicate bin edges
        ranks = pd.Series(proba_arr).rank(method="average", pct=True).to_numpy()
        labels = np.where(
            ranks <= low_quantile,
            "Low",
            np.where(ranks <= high_quantile, "Medium", "High"),
        )
    else:
        raise ValueError(f"Unknown segmentation method: '{method}'. Use 'threshold' or 'quantile'.")

    index = y_proba.index if isinstance(y_proba, pd.Series) else None
    return pd.Series(
        pd.Categorical(labels, categories=RISK_LABELS, ordered=True),
        index=index,
        name="risk_segment",
    )


def profile_segments(
    df: pd.DataFrame,
    segments: pd.Series,
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute business and behavioral summary statistics for each customer risk segment."""
    work = df.copy()
    work["_segment"] = np.asarray(segments)
    work["_churn"] = np.asarray(y_true, dtype=int)
    if y_proba is not None:
        work["_proba"] = np.asarray(y_proba, dtype=float)

    total_customers = len(work)
    total_churners = int(work["_churn"].sum())

    rows: list[dict[str, Any]] = []
    for label in RISK_LABELS:
        sub = work[work["_segment"] == label]
        if sub.empty:
            continue
        n_churn = int(sub["_churn"].sum())
        row: dict[str, Any] = {
            "risk_segment": label,
            "n_customers": int(len(sub)),
            "share": float(len(sub) / total_customers),
            "n_actual_churn": n_churn,
            "actual_churn_rate": float(sub["_churn"].mean()),
            "churn_capture_share": float(n_churn / total_churners) if total_churners > 0 else 0.0,
        }
        if y_proba is not None:
            row["mean_pred_proba"] = float(sub["_proba"].mean())
            row["min_pred_proba"] = float(sub["_proba"].min())
            row["max_pred_proba"] = float(sub["_proba"].max())
        if "tenure" in sub.columns:
            row["mean_tenure"] = float(sub["tenure"].mean())
            row["median_tenure"] = float(sub["tenure"].median())
        if "MonthlyCharges" in sub.columns:
            row["mean_monthly_charges"] = float(sub["MonthlyCharges"].mean())
            row["monthly_revenue_total"] = float(sub["MonthlyCharges"].sum())
            row["monthly_revenue_at_risk"] = float(
                sub.loc[sub["_churn"] == 1, "MonthlyCharges"].sum()
            )
            if y_proba is not None:
                exp_loss = sub["_proba"] * sub["MonthlyCharges"]
                row["expected_monthly_revenue_loss"] = float(exp_loss.sum())
                row["mean_expected_loss_per_customer"] = float(exp_loss.mean())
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


def evaluate_segment_separation(
    segments: pd.Series,
    y_true: pd.Series | np.ndarray,
) -> dict[str, float | int | bool]:
    """Run a Chi-square test of independence across risk segments vs. actual Churn."""
    ct = pd.crosstab(pd.Series(np.asarray(segments), name="segment"), np.asarray(y_true, dtype=int))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return {"chi2": 0.0, "dof": 0, "p_value": 1.0, "significant": False}
    chi2, p_val, dof, _ = chi2_contingency(ct)
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_val),
        "significant": bool(p_val < 0.05),
    }


def build_risk_value_matrix(
    df: pd.DataFrame,
    segments: pd.Series,
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    *,
    value_threshold: float | None = None,
) -> pd.DataFrame:
    """Build a 2D Risk x Customer Value matrix ranked by expected monthly revenue loss.

    Combines predicted churn risk (Low / Medium / High) with MonthlyCharges tier
    (Standard vs High Value, split at median MonthlyCharges by default) so retention
    budgets prioritize customers with the highest expected monthly revenue at risk
    (P(Churn) * MonthlyCharges).
    """
    if "MonthlyCharges" not in df.columns:
        raise ValueError("df must contain 'MonthlyCharges' to build Risk x Value matrix.")

    work = df.copy()
    work["_segment"] = np.asarray(segments)
    work["_churn"] = np.asarray(y_true, dtype=int)
    work["_proba"] = np.asarray(y_proba, dtype=float)
    work["_expected_loss"] = work["_proba"] * work["MonthlyCharges"]

    cutoff = float(work["MonthlyCharges"].median()) if value_threshold is None else float(value_threshold)
    work["_value_tier"] = np.where(work["MonthlyCharges"] >= cutoff, "High Value", "Standard Value")

    total_n = len(work)
    total_exp_loss = float(work["_expected_loss"].sum())
    rows = []
    for seg in RISK_LABELS:
        for val_tier in ("High Value", "Standard Value"):
            sub = work[(work["_segment"] == seg) & (work["_value_tier"] == val_tier)]
            if sub.empty:
                continue
            exp_loss_sum = float(sub["_expected_loss"].sum())
            rows.append(
                {
                    "risk_segment": seg,
                    "value_tier": val_tier,
                    "value_cutoff_usd": cutoff,
                    "n_customers": int(len(sub)),
                    "customer_share": float(len(sub) / total_n),
                    "actual_churn_rate": float(sub["_churn"].mean()),
                    "mean_pred_proba": float(sub["_proba"].mean()),
                    "mean_monthly_charges": float(sub["MonthlyCharges"].mean()),
                    "expected_monthly_loss": exp_loss_sum,
                    "expected_loss_share": float(exp_loss_sum / total_exp_loss) if total_exp_loss > 0 else 0.0,
                    "mean_expected_loss_per_customer": float(sub["_expected_loss"].mean()),
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values("mean_expected_loss_per_customer", ascending=False)
        .reset_index(drop=True)
    )


def _summarize_empirical_drivers(rec: pd.Series) -> str:
    """Build a data-driven textual summary of a segment's observed characteristics."""
    parts = []
    if "mean_tenure" in rec and pd.notna(rec["mean_tenure"]):
        parts.append(f"tenure TB {rec['mean_tenure']:.1f} tháng")
    if "mean_monthly_charges" in rec and pd.notna(rec["mean_monthly_charges"]):
        parts.append(f"cước TB ${rec['mean_monthly_charges']:.2f}/tháng")
    if "pct_month_to_month" in rec and pd.notna(rec["pct_month_to_month"]):
        parts.append(f"{rec['pct_month_to_month']*100:.1f}% hợp đồng Month-to-month")
    if "pct_fiber_optic" in rec and pd.notna(rec["pct_fiber_optic"]):
        parts.append(f"{rec['pct_fiber_optic']*100:.1f}% Fiber optic")
    if "pct_electronic_check" in rec and pd.notna(rec["pct_electronic_check"]):
        parts.append(f"{rec['pct_electronic_check']*100:.1f}% Electronic check")
    if "pct_no_tech_support" in rec and pd.notna(rec["pct_no_tech_support"]):
        parts.append(f"{rec['pct_no_tech_support']*100:.1f}% chưa có TechSupport")
    return ", ".join(parts) if parts else "Hồ sơ hành vi theo xác suất dự đoán của mô hình"


def build_retention_strategy(segment_profile: pd.DataFrame) -> pd.DataFrame:
    """Create a structured, data-driven retention action matrix anchored to segment_profile."""
    action_templates = {
        "High": {
            "priority": "P1 — Can thiệp ngay (Chủ động 1-1)",
            "recommended_actions": (
                "1) Gọi CSKH chủ động kiểm tra chất lượng đường truyền và điểm nghẽn dịch vụ; "
                "2) Ưu đãi chuyển đổi sang hợp đồng 12 tháng (giảm 15–20% trong 3 tháng đầu); "
                "3) Tặng dùng thử 3 tháng gói TechSupport + OnlineSecurity; "
                "4) Tặng voucher khuyến khích chuyển sang thanh toán tự động (Auto-pay)."
            ),
            "channel": "Outbound Call + Zalo/SMS cá nhân hóa + Email ưu đãi",
            "target_kpi": "Tỷ lệ chuyển đổi hợp đồng dài hạn, tỷ lệ giữ chân sau 60–90 ngày",
        },
        "Medium": {
            "priority": "P2 — Nuôi dưỡng & phòng ngừa rời bỏ",
            "recommended_actions": (
                "1) Gửi gói combo gia tăng gắn kết (bundle bảo mật/sao lưu mức giá ưu đãi); "
                "2) Khảo sát nhanh mức độ hài lòng (CSAT/NPS) để phát hiện sớm rủi ro; "
                "3) Khuyến khích chuyển sang thanh toán tự động giảm phí định kỳ."
            ),
            "channel": "Email marketing tự động + In-app notification + SMS",
            "target_kpi": "Tỷ lệ nâng cấp gói dịch vụ, giảm tỷ lệ dịch chuyển sang nhóm High",
        },
        "Low": {
            "priority": "P3 — Duy trì & tối ưu chi phí chăm sóc",
            "recommended_actions": (
                "1) Không phát ưu đãi giảm giá sâu (tránh lãng phí ngân sách); "
                "2) Chương trình khách hàng thân thiết (loyalty points, tri ân mốc năm sử dụng); "
                "3) Cross-sell/upsell nhẹ các dịch vụ giải trí hoặc nâng băng thông."
            ),
            "channel": "Tự động hóa chi phí thấp (App / Email định kỳ)",
            "target_kpi": "Chi phí giữ chân thấp, duy trì CLV và tỷ lệ gia hạn tự nhiên",
        },
    }

    rows = []
    for _, rec in segment_profile.iterrows():
        seg = str(rec["risk_segment"])
        tpl = action_templates.get(seg, action_templates["Medium"])
        rows.append(
            {
                "risk_segment": seg,
                "n_customers": int(rec["n_customers"]),
                "customer_share": float(rec["share"]),
                "actual_churn_rate": float(rec["actual_churn_rate"]),
                "churn_capture_share": float(rec.get("churn_capture_share", 0.0)),
                "key_drivers": _summarize_empirical_drivers(rec),
                **tpl,
            }
        )
    return pd.DataFrame(rows)


def _maybe_save_figure(fig: plt.Figure, save_path: Path | None, dpi: int = 300) -> None:
    """Save figure to disk at 300 DPI when save_path is specified."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")


def plot_shap_bar(
    shap_table: pd.DataFrame,
    *,
    feature_col: str = "feature",
    top_n: int = 15,
    output_unit: str = "log-odds",
    title: str = "Top Features by Mean |SHAP Value| (Churn = 1)",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot horizontal bar chart of top features by mean absolute SHAP value."""
    top = shap_table.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.8, max(4.5, 0.36 * len(top) + 1.2)))
    bars = ax.barh(top[feature_col], top["mean_abs_shap"], color="#1f77b4", edgecolor="black", alpha=0.88)
    for bar, val in zip(bars, top["mean_abs_shap"]):
        ax.text(
            val + top["mean_abs_shap"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=8.5,
        )
    ax.set_title(title)
    ax.set_xlabel(f"Mean |SHAP value| ({output_unit}, impact on Churn=1)")
    ax.set_ylabel("Feature")
    ax.set_xlim(0, top["mean_abs_shap"].max() * 1.16 if len(top) else 1.0)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_shap_beeswarm(
    explanation: shap.Explanation,
    *,
    max_display: int = 15,
    output_unit: str = "log-odds",
    title: str = "SHAP Beeswarm Summary Plot (Churn = 1)",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot SHAP beeswarm summary for global feature direction and magnitude."""
    plt.figure(figsize=(9.5, 6.2))
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_title(title, pad=12)
    ax.set_xlabel(f"SHAP value ({output_unit}, impact on Churn=1)")
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_shap_dependence(
    explanation: shap.Explanation,
    feature_name: str,
    *,
    show_interaction_color: bool = False,
    output_unit: str = "log-odds",
    title: str | None = None,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot SHAP dependence plot using original-scale display values when available.

    Sets show_interaction_color=False by default so linear models (which have zero
    feature interaction) do not display misleading interaction color gradients.
    Set show_interaction_color=True for tree ensembles (RF, XGBoost).
    """
    if feature_name not in explanation.feature_names:
        raise ValueError(f"Feature '{feature_name}' not found in explanation.feature_names.")

    feat_idx = list(explanation.feature_names).index(feature_name)
    x_vals = (
        explanation.display_data[:, feat_idx]
        if explanation.display_data is not None
        else explanation.data[:, feat_idx]
    )
    shap_vals = explanation.values[:, feat_idx]

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    if show_interaction_color:
        # Build a view whose .data uses display_data so X-axis is on original scale
        plot_exp = shap.Explanation(
            values=explanation.values,
            base_values=explanation.base_values,
            data=explanation.display_data if explanation.display_data is not None else explanation.data,
            feature_names=explanation.feature_names,
        )
        shap.plots.scatter(plot_exp[:, feature_name], color=plot_exp, ax=ax, show=False)
    else:
        ax.scatter(x_vals, shap_vals, alpha=0.55, s=18, color="#1f77b4", edgecolors="none")
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)

    ax.set_title(title or f"SHAP Dependence Plot: {feature_name}", pad=10)
    ax.set_xlabel(f"{feature_name} (original scale)")
    ax.set_ylabel(f"SHAP value ({output_unit})")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_shap_waterfall(
    explanation: shap.Explanation,
    row_pos: int,
    *,
    max_display: int = 12,
    output_unit: str = "log-odds",
    title: str | None = None,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot SHAP waterfall explanation for a single customer prediction (original feature scale)."""
    plt.figure(figsize=(9.2, 5.6))
    shap.plots.waterfall(explanation[row_pos], max_display=max_display, show=False)
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_xlabel(f"Model output ({output_unit})")
    if title:
        fig.suptitle(title, y=1.02, fontsize=11)
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_shap_vs_model_importance(
    comparison_df: pd.DataFrame,
    *,
    top_n: int = 12,
    title: str = "Global SHAP Share vs. Native Model Importance Share",
    save_path: Path | None = None,
) -> plt.Figure:
    """Compare normalized SHAP importance share against native model importance share."""
    top = comparison_df.head(top_n).iloc[::-1]
    y = np.arange(len(top))
    height = 0.38

    fig, ax = plt.subplots(figsize=(9.5, max(4.8, 0.42 * len(top) + 1.4)))
    ax.barh(y + height / 2, top["shap_share"] * 100.0, height=height, label="SHAP Share (%)", color="#1f77b4")
    ax.barh(y - height / 2, top["model_share"] * 100.0, height=height, label="Native Model Share (%)", color="#ff7f0e")
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"])
    ax.set_xlabel("Relative Importance Share (%)")
    ax.set_ylabel("Feature")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig


def plot_risk_segments(
    segment_profile: pd.DataFrame,
    *,
    title: str = "Customer Churn Risk Segmentation (Low / Medium / High)",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot customer distribution, churn capture share, and actual churn rate by risk tier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    labels = segment_profile["risk_segment"].astype(str).tolist()
    x = np.arange(len(labels))
    width = 0.35

    cust_share = segment_profile["share"].to_numpy(dtype=float) * 100.0
    churn_cap = segment_profile["churn_capture_share"].to_numpy(dtype=float) * 100.0
    bars1 = ax1.bar(x - width / 2, cust_share, width, label="Customer Share (%)", color="#4c78a8")
    bars2 = ax1.bar(x + width / 2, churn_cap, width, label="Actual Churn Captured (%)", color="#e45756")
    for b in (*bars1, *bars2):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.8,
            f"{b.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Risk Segment")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Customer Share vs. Churn Capture")
    ax1.set_ylim(0, max(cust_share.max(), churn_cap.max()) * 1.18 if len(labels) else 100)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend()

    tier_colors = {"Low": "#2ca02c", "Medium": "#ff7f0e", "High": "#d62728"}
    rates = segment_profile["actual_churn_rate"].to_numpy(dtype=float) * 100.0
    colors = [tier_colors.get(lbl, "#7f7f7f") for lbl in labels]
    bars_r = ax2.bar(labels, rates, color=colors, edgecolor="black", alpha=0.88)
    for b, rate in zip(bars_r, rates):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            rate + 1.0,
            f"{rate:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    total_n = segment_profile["n_customers"].sum()
    overall_rate = (
        segment_profile["n_actual_churn"].sum() / total_n * 100.0 if total_n > 0 else 0.0
    )
    ax2.axhline(
        overall_rate,
        color="black",
        linestyle="--",
        alpha=0.7,
        label=f"Overall Churn Rate ({overall_rate:.1f}%)",
    )
    ax2.set_xlabel("Risk Segment")
    ax2.set_ylabel("Actual Churn Rate (%)")
    ax2.set_title("Actual Churn Rate by Risk Tier")
    ax2.set_ylim(0, min(100.0, max(rates.max() * 1.22, overall_rate * 1.4)) if len(rates) else 100.0)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend()

    fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout()
    _maybe_save_figure(fig, save_path)
    return fig
