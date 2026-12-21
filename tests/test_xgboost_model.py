import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.xgboost_model import (
    XGBOOST_PARAM_DISTRIBUTIONS,
    XGBOOST_STRATEGIES,
    FoldWeightedXGBClassifier,
    build_xgboost_pipeline,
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
