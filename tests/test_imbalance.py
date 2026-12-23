import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import imbalance
from src.imbalance import (
    IMBALANCE_STRATEGIES,
    build_imbalance_pipeline,
    run_imbalance_cv,
    summarize_imbalance_cv,
)
from src.preprocess import TELCO_COLUMNS


def test_build_imbalance_pipeline_strategies_and_freshness():
    assert IMBALANCE_STRATEGIES == ("none", "class_weight", "smote")

    p_none = build_imbalance_pipeline("logistic_regression", "none")
    p_none_2 = build_imbalance_pipeline("logistic_regression", "none")
    assert isinstance(p_none, Pipeline)
    assert list(p_none.named_steps) == ["preprocessor", "model"]
    assert isinstance(p_none.named_steps["preprocessor"], ColumnTransformer)
    assert p_none.named_steps["model"].class_weight is None
    assert p_none is not p_none_2

    p_cw = build_imbalance_pipeline("random_forest", "class_weight")
    assert p_cw.named_steps["model"].class_weight == "balanced"

    p_xgb = build_imbalance_pipeline("xgboost", "class_weight", scale_pos_weight=2.77)
    assert isinstance(p_xgb.named_steps["model"], XGBClassifier)
    assert p_xgb.named_steps["model"].scale_pos_weight == pytest.approx(2.77)

    p_smote = build_imbalance_pipeline("decision_tree", "smote")
    assert isinstance(p_smote, ImbPipeline)
    assert list(p_smote.named_steps) == ["preprocessor", "sampler", "model"]
    assert isinstance(p_smote.named_steps["sampler"], SMOTE)
    assert p_smote.named_steps["sampler"].random_state == 42


def test_build_imbalance_pipeline_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="strategy"):
        build_imbalance_pipeline("logistic_regression", "oversample")
    with pytest.raises(ValueError, match="model"):
        build_imbalance_pipeline("svm", "none")


def _make_synthetic_telco(n_rows: int = 60, n_churn: int = 16) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    labels = np.array([1] * n_churn + [0] * (n_rows - n_churn))
    rng.shuffle(labels)
    data = {
        "gender": rng.choice(["Male", "Female"], size=n_rows),
        "SeniorCitizen": rng.choice([0, 1], size=n_rows),
        "Partner": rng.choice(["Yes", "No"], size=n_rows),
        "Dependents": rng.choice(["Yes", "No"], size=n_rows),
        "tenure": rng.integers(1, 72, size=n_rows),
        "PhoneService": rng.choice(["Yes", "No"], size=n_rows),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], size=n_rows),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], size=n_rows),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "StreamingTV": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows),
        "PaperlessBilling": rng.choice(["Yes", "No"], size=n_rows),
        "PaymentMethod": rng.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            size=n_rows,
        ),
        "MonthlyCharges": rng.uniform(20.0, 110.0, size=n_rows).round(2),
        "TotalCharges": rng.uniform(20.0, 5000.0, size=n_rows).round(2),
        "Churn": labels,
    }
    return pd.DataFrame(data, columns=list(TELCO_COLUMNS[1:]))


def test_run_imbalance_cv_returns_expected_schema_and_folds():
    df = _make_synthetic_telco()
    results = run_imbalance_cv(
        df,
        models=("logistic_regression", "xgboost"),
        strategies=("none", "class_weight", "smote"),
        n_splits=3,
    )
    expected_cols = [
        "model",
        "strategy",
        "fold",
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
    ]
    assert list(results.columns) == expected_cols
    assert len(results) == 2 * 3 * 3
    for col in expected_cols[3:]:
        assert results[col].between(0.0, 1.0).all()


def test_run_imbalance_cv_computes_scale_pos_weight_per_fold(monkeypatch):
    df = _make_synthetic_telco(n_rows=60, n_churn=15)
    recorded_weights: list[float] = []
    original_builder = imbalance.build_imbalance_pipeline

    def spy_builder(model_name, strategy, *, scale_pos_weight=1.0, random_state=42):
        if model_name == "xgboost" and strategy == "class_weight":
            recorded_weights.append(scale_pos_weight)
        return original_builder(
            model_name,
            strategy,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
        )

    monkeypatch.setattr(imbalance, "build_imbalance_pipeline", spy_builder)
    run_imbalance_cv(df, models=("xgboost",), strategies=("class_weight",), n_splits=3)
    # 60 rows with 15 churn -> each 2/3 train fold has 30 neg and 10 pos -> ratio 3.0
    assert len(recorded_weights) == 3
    assert all(w == pytest.approx(3.0) for w in recorded_weights)


def test_run_imbalance_cv_rejects_bad_schema_and_labels():
    df = _make_synthetic_telco()
    with pytest.raises(ValueError, match="columns"):
        run_imbalance_cv(df.drop(columns=["tenure"]))

    bad_labels = df.copy()
    bad_labels.loc[0, "Churn"] = 2
    with pytest.raises(ValueError, match="Churn"):
        run_imbalance_cv(bad_labels)


def test_summarize_imbalance_cv_aggregates_mean_and_std():
    df = _make_synthetic_telco()
    folds = run_imbalance_cv(
        df,
        models=("logistic_regression",),
        strategies=("none", "smote"),
        n_splits=3,
    )
    summary = summarize_imbalance_cv(folds)
    assert len(summary) == 2
    assert set(summary["strategy"]) == {"none", "smote"}
    assert "average_precision_mean" in summary.columns
    assert "average_precision_std" in summary.columns
    assert "f1_mean" in summary.columns
    assert "f1_std" in summary.columns
