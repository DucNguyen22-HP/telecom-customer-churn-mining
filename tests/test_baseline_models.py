import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import baseline_models
from src.baseline_models import build_baseline_pipelines


def test_builds_fresh_pipelines_with_expected_defaults():
    pipelines = build_baseline_pipelines()
    fresh_pipelines = build_baseline_pipelines()

    assert list(pipelines) == ["logistic_regression", "decision_tree"]
    for name, pipeline in pipelines.items():
        assert isinstance(pipeline, Pipeline)
        assert list(pipeline.named_steps) == ["preprocessor", "model"]
        preprocessor = pipeline.named_steps["preprocessor"]
        assert isinstance(preprocessor, ColumnTransformer)
        assert not hasattr(preprocessor, "transformers_")
        assert pipeline.named_steps["model"].class_weight is None
        assert pipeline is not fresh_pipelines[name]
        for step in pipeline.named_steps:
            assert pipeline.named_steps[step] is not fresh_pipelines[name].named_steps[step]

    logistic = pipelines["logistic_regression"]
    logistic_model = logistic.named_steps["model"]
    assert isinstance(logistic_model, LogisticRegression)
    assert logistic_model.C == 1.0
    assert logistic_model.solver == "lbfgs"
    assert logistic_model.max_iter == 1000

    tree = pipelines["decision_tree"]
    tree_model = tree.named_steps["model"]
    assert isinstance(tree_model, DecisionTreeClassifier)
    assert tree_model.max_depth == 5
    assert tree_model.min_samples_leaf == 20
    assert tree_model.random_state == 42

    for pipeline, expected_scaling in ((logistic, True), (tree, False)):
        preprocessor = pipeline.named_steps["preprocessor"]
        numeric = next(
            transformer for name, transformer, _ in preprocessor.transformers
            if name == "numeric"
        )
        assert ("scaler" in numeric.named_steps) == expected_scaling


@pytest.fixture
def baseline_train():
    return pd.DataFrame({
        "gender": ["Female", "Male"] * 20,
        "SeniorCitizen": [0, 0, 1, 0] * 10,
        "Partner": ["Yes", "No"] * 20,
        "Dependents": "No",
        "tenure": range(1, 41),
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "Contract": ["Rare contract"] + ["Month-to-month", "One year"] * 19 + ["One year"],
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": [20.0, 29.85] * 20,
        "TotalCharges": [float("nan"), 60.0, 90.0, 120.0] * 10,
        "Churn": [0, 1] * 20,
    })


def test_cv_returns_ordered_reproducible_fold_scores(baseline_train):
    scores = baseline_models.run_baseline_cv(baseline_train)

    assert scores.shape == (10, 7)
    assert scores.columns.tolist() == [
        "model", "fold", "average_precision", "roc_auc", "precision", "recall", "f1",
    ]
    assert scores["model"].tolist() == ["logistic_regression"] * 5 + ["decision_tree"] * 5
    assert scores["fold"].tolist() == [1, 2, 3, 4, 5] * 2
    values = scores.iloc[:, 2:].to_numpy()
    assert np.isfinite(values).all()
    assert ((0 <= values) & (values <= 1)).all()
    pd.testing.assert_frame_equal(scores, baseline_models.run_baseline_cv(baseline_train))


def test_cv_rejects_invalid_schema_and_labels(baseline_train):
    with pytest.raises(ValueError, match="customerID"):
        baseline_models.run_baseline_cv(baseline_train.assign(customerID="CUST"))
    with pytest.raises(ValueError, match="Churn"):
        baseline_models.run_baseline_cv(baseline_train.drop(columns="Churn"))
    with pytest.raises(ValueError, match="order"):
        baseline_models.run_baseline_cv(baseline_train.iloc[:, ::-1])

    for invalid_label in ("", None, 2):
        labels = [invalid_label, *baseline_train["Churn"].iloc[1:]]
        with pytest.raises(ValueError, match="Churn"):
            baseline_models.run_baseline_cv(baseline_train.assign(Churn=labels))

    for churn_cases in (4, 0):
        labels = [1] * churn_cases + [0] * (len(baseline_train) - churn_cases)
        with pytest.raises(ValueError, match="at least 5"):
            baseline_models.run_baseline_cv(baseline_train.assign(Churn=labels))


def test_cv_uses_same_folds_and_fits_only_training_rows(baseline_train, monkeypatch):
    calls = []

    def record_folds(estimator, features, labels, *, cv, **kwargs):
        result = cross_validate(
            estimator, features, labels, cv=cv, return_estimator=True, **kwargs
        )
        calls.append((cv, result["estimator"]))
        return result

    monkeypatch.setattr(baseline_models, "cross_validate", record_folds)
    baseline_models.run_baseline_cv(baseline_train)

    assert len(calls) == 2
    first_folds, _ = calls[0]
    assert len(first_folds) == 5
    for folds, estimators in calls:
        assert len(folds) == len(estimators) == 5
        validation_rows = []
        for (fit_rows, val_rows), (expected_fit, expected_val), fitted in zip(
            folds, first_folds, estimators
        ):
            np.testing.assert_array_equal(fit_rows, expected_fit)
            np.testing.assert_array_equal(val_rows, expected_val)
            assert set(fit_rows).isdisjoint(val_rows)
            validation_rows.extend(val_rows)
            if 0 in val_rows:
                names = fitted.named_steps["preprocessor"].get_feature_names_out()
                assert "categorical__Contract_Rare contract" not in names
        assert sorted(validation_rows) == list(range(len(baseline_train)))
