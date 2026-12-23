import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocess import TELCO_COLUMNS
from src.xgboost_model import (
    METRICS,
    XGBOOST_PARAM_DISTRIBUTIONS,
    XGBOOST_STRATEGIES,
    FoldWeightedXGBClassifier,
    build_xgboost_pipeline,
    evaluate_xgboost_variants,
    fit_best_xgboost_pipeline,
    select_overall_best,
    summarize_xgboost_cv,
    tune_xgboost,
)


def test_fold_weighted_xgb_computes_ratio_and_supports_clone():
    est = FoldWeightedXGBClassifier(
        auto_scale_pos_weight=True,
        n_estimators=10,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        n_jobs=1,
    )
    cloned = clone(est)
    assert cloned.get_params() == est.get_params()

    rng = np.random.default_rng(42)
    X = rng.normal(size=(25, 4))
    y = np.array([0] * 20 + [1] * 5)
    cloned.fit(X, y)

    assert cloned.scale_pos_weight_ == pytest.approx(4.0)
    assert isinstance(cloned.estimator_, XGBClassifier)
    probs = cloned.predict_proba(X)
    assert probs.shape == (25, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_fold_weighted_xgb_rejects_single_class_target():
    est = FoldWeightedXGBClassifier(auto_scale_pos_weight=True, n_estimators=5, n_jobs=1)
    X = np.zeros((10, 3))
    with pytest.raises(ValueError, match="both classes"):
        est.fit(X, np.zeros(10, dtype=int))
    with pytest.raises(ValueError, match="both classes"):
        est.fit(X, np.ones(10, dtype=int))


def test_build_xgboost_pipeline_modes_freshness_and_validation():
    assert XGBOOST_STRATEGIES == ("none", "class_weight")
    assert set(XGBOOST_PARAM_DISTRIBUTIONS) == {
        "n_estimators",
        "max_depth",
        "learning_rate",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "gamma",
        "reg_alpha",
        "reg_lambda",
    }

    p1 = build_xgboost_pipeline("class_weight", params={"max_depth": 4, "learning_rate": 0.05})
    p2 = build_xgboost_pipeline("class_weight", params={"max_depth": 4, "learning_rate": 0.05})
    assert isinstance(p1, Pipeline)
    assert p1 is not p2
    assert list(p1.named_steps) == ["preprocessor", "model"]
    assert isinstance(p1.named_steps["preprocessor"], ColumnTransformer)
    assert isinstance(p1.named_steps["model"], FoldWeightedXGBClassifier)
    assert p1.named_steps["model"].auto_scale_pos_weight is True
    assert p1.named_steps["model"].max_depth == 4

    plain = build_xgboost_pipeline(
        "class_weight",
        params={"max_depth": 3},
        fold_weighted=False,
        scale_pos_weight=2.77,
    )
    assert isinstance(plain.named_steps["model"], XGBClassifier)
    assert plain.named_steps["model"].scale_pos_weight == pytest.approx(2.77)

    with pytest.raises(ValueError, match="strategy"):
        build_xgboost_pipeline("smote")
    with pytest.raises(ValueError, match="Unknown XGBoost parameter"):
        build_xgboost_pipeline("none", params={"not_a_param": 1})


def _make_sample_telco_train(n_rows: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    churn = np.array([1] * 16 + [0] * (n_rows - 16), dtype=int)
    rng.shuffle(churn)

    tenure = np.where(churn == 1, rng.integers(1, 20, size=n_rows), rng.integers(15, 72, size=n_rows))
    monthly = np.where(churn == 1, rng.uniform(70, 110, size=n_rows), rng.uniform(20, 80, size=n_rows))
    total = tenure * monthly
    total = total.astype(float)
    total[0] = np.nan

    df = pd.DataFrame({
        "gender": rng.choice(["Male", "Female"], size=n_rows),
        "SeniorCitizen": rng.choice([0, 1], size=n_rows),
        "Partner": rng.choice(["Yes", "No"], size=n_rows),
        "Dependents": rng.choice(["Yes", "No"], size=n_rows),
        "tenure": tenure,
        "PhoneService": rng.choice(["Yes", "No"], size=n_rows),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], size=n_rows),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], size=n_rows),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "StreamingTV": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
        "Contract": np.where(
            churn == 1,
            rng.choice(["Month-to-month", "One year"], size=n_rows, p=[0.85, 0.15]),
            rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows),
        ),
        "PaperlessBilling": rng.choice(["Yes", "No"], size=n_rows),
        "PaymentMethod": rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_rows,
        ),
        "MonthlyCharges": monthly.round(2),
        "TotalCharges": np.round(total, 2),
        "Churn": churn,
    })
    return df[list(TELCO_COLUMNS[1:])]


def test_tune_xgboost_returns_candidates_and_best_params_without_mutating_input():
    df = _make_sample_telco_train(60)
    original = df.copy(deep=True)
    small_space = {
        "n_estimators": [5, 10],
        "max_depth": [2, 3],
        "learning_rate": [0.05, 0.1],
        "min_child_weight": [1, 3],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "gamma": [0.0, 0.1],
        "reg_alpha": [0.0, 0.1],
        "reg_lambda": [1.0, 2.0],
    }

    tuning_results, best_by_strategy = tune_xgboost(
        df,
        param_distributions=small_space,
        n_iter=3,
        n_splits=3,
        random_state=42,
    )

    pd.testing.assert_frame_equal(df, original)
    assert len(tuning_results) == 6
    assert set(tuning_results["strategy"]) == {"none", "class_weight"}
    for col in ["strategy", "candidate_id", "rank_average_precision", *small_space.keys()]:
        assert col in tuning_results.columns
    for metric in METRICS:
        assert f"{metric}_mean" in tuning_results.columns
        assert f"{metric}_std" in tuning_results.columns
        assert tuning_results[f"{metric}_mean"].between(0.0, 1.0).all()

    assert set(best_by_strategy) == {"none", "class_weight"}
    for strategy in ("none", "class_weight"):
        assert set(best_by_strategy[strategy]["params"]) == set(small_space)
        assert 0.0 <= best_by_strategy[strategy]["average_precision_mean"] <= 1.0


def test_tune_xgboost_rejects_invalid_inputs():
    df = _make_sample_telco_train(60)
    with pytest.raises(ValueError, match="columns"):
        tune_xgboost(df.drop(columns=["Contract"]), n_iter=2, n_splits=3)

    bad_label = df.copy()
    bad_label.loc[0, "Churn"] = 2
    with pytest.raises(ValueError, match="Churn"):
        tune_xgboost(bad_label, n_iter=2, n_splits=3)

    with pytest.raises(ValueError, match="n_iter"):
        tune_xgboost(df, n_iter=0, n_splits=3)


def test_evaluate_xgboost_variants_and_summary_use_fold_scale_pos_weight(monkeypatch):
    df = _make_sample_telco_train(60)
    recorded_spw: list[float] = []
    original_fit = FoldWeightedXGBClassifier.fit

    def spy_fit(self, X, y):
        result = original_fit(self, X, y)
        if self.auto_scale_pos_weight:
            recorded_spw.append(result.scale_pos_weight_)
        return result

    monkeypatch.setattr(FoldWeightedXGBClassifier, "fit", spy_fit)

    tuned_params = {
        "none": {"n_estimators": 8, "max_depth": 2, "learning_rate": 0.1},
        "class_weight": {"n_estimators": 8, "max_depth": 3, "learning_rate": 0.1},
    }
    folds_df = evaluate_xgboost_variants(df, tuned_params, n_splits=3, random_state=42)

    assert len(folds_df) == 12
    assert list(folds_df.columns) == [
        "variant",
        "strategy",
        "fold",
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
    ]
    assert set(folds_df["variant"]) == {
        "default_none",
        "default_class_weight",
        "tuned_none",
        "tuned_class_weight",
    }
    # 60 rows (44 neg, 16 pos) across 3 stratified folds -> train folds have (29/11, 29/11, 30/10)
    assert len(recorded_spw) == 6
    assert any(pytest.approx(3.0) == val for val in recorded_spw)
    assert any(pytest.approx(29 / 11) == val for val in recorded_spw)

    summary = summarize_xgboost_cv(folds_df)
    assert len(summary) == 4
    for metric in METRICS:
        assert f"{metric}_mean" in summary.columns
        assert f"{metric}_std" in summary.columns

    best_by_strategy = {
        "none": {"strategy": "none", "params": tuned_params["none"]},
        "class_weight": {"strategy": "class_weight", "params": tuned_params["class_weight"]},
    }
    winner = select_overall_best(summary, best_by_strategy)
    assert winner["strategy"] in ("none", "class_weight")
    assert winner["variant"] == f"tuned_{winner['strategy']}"
    assert winner["params"] == tuned_params[winner["strategy"]]


def test_fit_best_xgboost_pipeline_exports_plain_xgb_and_joblib_roundtrip(tmp_path):
    df = _make_sample_telco_train(60)
    pipe = fit_best_xgboost_pipeline(
        df,
        strategy="class_weight",
        params={"n_estimators": 10, "max_depth": 2, "learning_rate": 0.1},
        random_state=42,
    )

    model = pipe.named_steps["model"]
    assert isinstance(model, XGBClassifier)
    assert not isinstance(model, FoldWeightedXGBClassifier)
    assert model.scale_pos_weight == pytest.approx(44 / 16)

    model_path = tmp_path / "xgboost_best.joblib"
    joblib.dump(pipe, model_path)
    loaded = joblib.load(model_path)

    X_sample = df.drop(columns="Churn").head(5)
    probs_orig = pipe.predict_proba(X_sample)
    probs_loaded = loaded.predict_proba(X_sample)
    assert probs_loaded.shape == (5, 2)
    assert np.all((probs_loaded >= 0.0) & (probs_loaded <= 1.0))
    np.testing.assert_allclose(probs_orig, probs_loaded)

