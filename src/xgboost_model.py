"""Module xây dựng, tinh chỉnh siêu tham số và xuất mô hình XGBoost cho Gói G."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from src.preprocess import build_preprocessor

XGBOOST_STRATEGIES: tuple[str, ...] = ("none", "class_weight")

XGBOOST_PARAM_DISTRIBUTIONS: dict[str, list[int | float]] = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
    "min_child_weight": [1, 3, 5, 10, 15],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
    "gamma": [0.0, 0.1, 0.3, 0.5, 1.0],
    "reg_alpha": [0.0, 0.05, 0.1, 0.5, 1.0, 2.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
}


class FoldWeightedXGBClassifier(ClassifierMixin, BaseEstimator):
    """Bộ phân loại XGBoost tự tính scale_pos_weight riêng trên từng fold huấn luyện."""

    def __init__(
        self,
        auto_scale_pos_weight: bool = False,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.3,
        min_child_weight: float = 1.0,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        gamma: float = 0.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.auto_scale_pos_weight = auto_scale_pos_weight
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: object, y: object) -> FoldWeightedXGBClassifier:
        """Fit XGBClassifier với scale_pos_weight tính từ đúng tập y của fold hiện tại."""
        y_arr = np.asarray(y)
        neg_count = int(np.sum(y_arr == 0))
        pos_count = int(np.sum(y_arr == 1))
        if neg_count == 0 or pos_count == 0:
            raise ValueError("y must contain both classes 0 and 1")

        # Tính tỷ lệ lớp trên đúng tập train fold để tránh Data Leakage
        self.scale_pos_weight_ = (
            float(neg_count / pos_count) if self.auto_scale_pos_weight else 1.0
        )
        self.estimator_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            gamma=self.gamma,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            scale_pos_weight=self.scale_pos_weight_,
            eval_metric="logloss",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.estimator_.fit(X, y_arr)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: object) -> np.ndarray:
        """Dự đoán nhãn nhị phân trên tập đầu vào."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    def predict_proba(self, X: object) -> np.ndarray:
        """Dự đoán xác suất thuộc hai lớp 0 và 1."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)


def _validate_xgb_params(params: dict[str, object] | None) -> dict[str, object]:
    """Kiểm tra mọi khóa siêu tham số XGBoost nằm trong không gian cho phép."""
    if not params:
        return {}
    unknown = sorted(set(params) - set(XGBOOST_PARAM_DISTRIBUTIONS))
    if unknown:
        raise ValueError(
            f"Unknown XGBoost parameter(s): {unknown}. "
            f"Allowed: {sorted(XGBOOST_PARAM_DISTRIBUTIONS)}."
        )
    return dict(params)


def build_xgboost_pipeline(
    strategy: str = "none",
    *,
    params: dict[str, object] | None = None,
    random_state: int = 42,
    fold_weighted: bool = True,
    scale_pos_weight: float = 1.0,
) -> Pipeline:
    """Dựng Pipeline XGBoost mới chưa fit với bộ tiền xử lý chuẩn từ Gói C."""
    if strategy not in XGBOOST_STRATEGIES:
        raise ValueError(
            f"Unsupported strategy '{strategy}'. Expected one of {XGBOOST_STRATEGIES}."
        )
    validated_params = _validate_xgb_params(params)

    # Mô hình cây giữ nguyên thang đo gốc của biến số
    preprocessor = build_preprocessor(scale_numeric=False)

    if fold_weighted:
        model: object = FoldWeightedXGBClassifier(
            auto_scale_pos_weight=(strategy == "class_weight"),
            random_state=random_state,
            **validated_params,
        )
    else:
        spw = float(scale_pos_weight) if strategy == "class_weight" else 1.0
        model = XGBClassifier(
            n_estimators=validated_params.get("n_estimators", 200),
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
            **{k: v for k, v in validated_params.items() if k != "n_estimators"},
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
