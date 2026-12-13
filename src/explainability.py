"""Model explainability using SHAP and customer churn risk segmentation."""

import numpy as np
import pandas as pd
import shap
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression

RISK_LABELS = ["Low", "Medium", "High"]


def get_transformed_data(pipeline: ImbPipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Transform input features using the pipeline's preprocessor step.

    Args:
        pipeline: Fitted pipeline containing a 'preprocessor' step.
        X: Raw feature DataFrame.

    Returns:
        Transformed DataFrame with feature names preserved.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    X_trans = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(X_trans, columns=feature_names, index=X.index)


def compute_shap_values(pipeline: ImbPipeline, X: pd.DataFrame) -> shap.Explanation:
    """Compute SHAP values for the positive churn class.

    Args:
        pipeline: Fitted pipeline with 'preprocessor' and 'model' steps.
        X: Feature DataFrame to explain.

    Returns:
        shap.Explanation object for class 1 (Churn).
    """
    X_trans = get_transformed_data(pipeline, X)
    model = pipeline.named_steps["model"]

    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, X_trans)
        explanation = explainer(X_trans)
    else:
        explainer = shap.TreeExplainer(model)
        explanation = explainer(X_trans)

    # For binary classifiers returning 3D values (n_samples, n_features, 2), select class 1
    if explanation.values.ndim == 3:
        return explanation[:, :, 1]
    return explanation


def shap_importance_table(explanation: shap.Explanation) -> pd.DataFrame:
    """Summarize global feature importance by mean absolute SHAP value.

    Args:
        explanation: SHAP Explanation object.

    Returns:
        DataFrame sorted descending by mean_abs_shap.
    """
    mean_abs = np.abs(explanation.values).mean(axis=0)
    return (
        pd.DataFrame({"feature": explanation.feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def assign_risk_segment(
    y_proba: np.ndarray,
    low: float = 0.30,
    high: float = 0.60,
) -> pd.Series:
    """Segment customers into Low, Medium, or High churn risk tiers.

    Args:
        y_proba: Predicted churn probabilities.
        low: Upper threshold for Low risk.
        high: Lower threshold for High risk.

    Returns:
        Ordered categorical Series with labels ['Low', 'Medium', 'High'].

    Raises:
        ValueError: If thresholds do not satisfy 0 < low < high < 1.
    """
    if not (0 < low < high < 1):
        raise ValueError(f"Thresholds must satisfy 0 < low < high < 1, got low={low}, high={high}")

    bins = [-0.01, low - 1e-12, high - 1e-12, 1.01]
    categories = pd.cut(y_proba, bins=bins, labels=RISK_LABELS)
    return pd.Series(pd.Categorical(categories, categories=RISK_LABELS, ordered=True))


def profile_segments(
    df: pd.DataFrame,
    segments: pd.Series,
    y_true: pd.Series,
) -> pd.DataFrame:
    """Compute summary statistics for each customer risk segment.

    Args:
        df: Original (unencoded) customer feature DataFrame.
        segments: Risk segment labels aligned with df.
        y_true: Actual binary Churn labels aligned with df.

    Returns:
        DataFrame with one row per risk segment.
    """
    work = df.copy()
    work["_segment"] = segments.values
    work["_churn"] = y_true.values
    total = len(work)

    rows = []
    for label in RISK_LABELS:
        sub = work[work["_segment"] == label]
        if sub.empty:
            continue
        rows.append(
            {
                "risk_segment": label,
                "n_customers": len(sub),
                "share": len(sub) / total,
                "actual_churn_rate": float(sub["_churn"].mean()),
                "mean_tenure": float(sub["tenure"].mean()),
                "mean_monthly_charges": float(sub["MonthlyCharges"].mean()),
                "pct_month_to_month": float((sub["Contract"] == "Month-to-month").mean()),
                "pct_fiber_optic": float((sub["InternetService"] == "Fiber optic").mean()),
                "pct_electronic_check": float((sub["PaymentMethod"] == "Electronic check").mean()),
                "pct_no_tech_support": float((sub["TechSupport"] == "No").mean()),
            }
        )
    return pd.DataFrame(rows)
