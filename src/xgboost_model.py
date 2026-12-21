"""Module xây dựng, tinh chỉnh siêu tham số và xuất mô hình XGBoost cho Gói G."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from src.preprocess import TELCO_COLUMNS, build_preprocessor

XGBOOST_STRATEGIES: tuple[str, ...] = ("none", "class_weight")

METRICS: tuple[str, ...] = (
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
)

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
        n_jobs: int = 2,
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


def _to_python_scalar(value: object) -> int | float | str | bool:
    """Chuyển giá trị numpy sang kiểu Python chuẩn để ghi JSON/CSV sạch."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value  # type: ignore[return-value]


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
    return {k: _to_python_scalar(v) for k, v in params.items()}


def _validate_train_frame(train: pd.DataFrame, n_splits: int) -> tuple[pd.DataFrame, pd.Series]:
    """Kiểm tra đúng thứ tự cột Telco và nhãn nhị phân Churn (0/1) mà không sửa DataFrame gốc."""
    expected_columns = TELCO_COLUMNS[1:]
    if tuple(train.columns) != expected_columns:
        missing = pd.Index(expected_columns).difference(train.columns).tolist()
        unexpected = train.columns.difference(expected_columns).tolist()
        raise ValueError(
            "Expected IBM Telco training columns in their original order. "
            f"Missing: {missing}. Unexpected: {unexpected}."
        )

    labels = train["Churn"]
    if not labels.isin([0, 1]).all():
        raise ValueError("Churn must contain only 0 or 1")

    counts = labels.value_counts().reindex([0, 1], fill_value=0)
    if (counts < n_splits).any():
        raise ValueError(f"Each Churn class must have at least {n_splits} rows")

    return train.drop(columns="Churn").copy(), labels.astype("int64").copy()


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
            n_estimators=int(validated_params.get("n_estimators", 200)),
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=random_state,
            # Dùng 2 luồng để tránh nghẽn đồng bộ OpenMP trên bảng dữ liệu cỡ ~5.000 dòng
            n_jobs=2,
            **{k: v for k, v in validated_params.items() if k != "n_estimators"},
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def tune_xgboost(
    train: pd.DataFrame,
    *,
    strategies: tuple[str, ...] = XGBOOST_STRATEGIES,
    param_distributions: dict[str, list[int | float]] | None = None,
    n_iter: int = 40,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Tinh chỉnh siêu tham số XGBoost bằng RandomizedSearchCV trên cùng 5 fold phân tầng."""
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")
    for strategy in strategies:
        if strategy not in XGBOOST_STRATEGIES:
            raise ValueError(
                f"Unsupported strategy '{strategy}'. Expected one of {XGBOOST_STRATEGIES}."
            )

    space = (
        dict(XGBOOST_PARAM_DISTRIBUTIONS)
        if param_distributions is None
        else dict(param_distributions)
    )
    _validate_xgb_params({k: v[0] for k, v in space.items() if v})

    features, labels = _validate_train_frame(train, n_splits)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(splitter.split(features, labels))

    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    }
    prefixed_space = {f"model__{param}": values for param, values in space.items()}

    all_rows: list[dict[str, object]] = []
    best_by_strategy: dict[str, dict[str, object]] = {}

    for strategy in strategies:
        pipeline = build_xgboost_pipeline(
            strategy,
            random_state=random_state,
            fold_weighted=True,
        )
        # XGBoost đã song song hóa đa luồng (n_jobs=-1) bên trong nên đặt n_jobs=1 ở cấp Search
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=prefixed_space,
            n_iter=n_iter,
            scoring=scoring,
            refit=False,
            cv=folds,
            random_state=random_state,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(features, labels)

        cv_res = search.cv_results_
        n_candidates = len(cv_res["params"])
        strategy_rows: list[dict[str, object]] = []

        for idx in range(n_candidates):
            raw_params = cv_res["params"][idx]
            clean_params = {
                key.removeprefix("model__"): _to_python_scalar(val)
                for key, val in raw_params.items()
            }
            row: dict[str, object] = {
                "strategy": strategy,
                "candidate_id": idx + 1,
                "rank_average_precision": int(cv_res["rank_test_average_precision"][idx]),
                **clean_params,
            }
            for metric in METRICS:
                fold_scores = np.array(
                    [float(cv_res[f"split{fold}_test_{metric}"][idx]) for fold in range(n_splits)],
                    dtype=float,
                )
                row[f"{metric}_mean"] = float(fold_scores.mean())
                row[f"{metric}_std"] = float(fold_scores.std(ddof=1)) if n_splits > 1 else 0.0
            strategy_rows.append(row)

        strategy_rows.sort(
            key=lambda item: (
                float(item["average_precision_mean"]),
                float(item["f1_mean"]),
                float(item["roc_auc_mean"]),
            ),
            reverse=True,
        )
        for rank, item in enumerate(strategy_rows, start=1):
            item["rank_average_precision"] = rank

        top = strategy_rows[0]
        best_by_strategy[strategy] = {
            "strategy": strategy,
            "params": {k: top[k] for k in space},
            **{f"{metric}_mean": float(top[f"{metric}_mean"]) for metric in METRICS},
            **{f"{metric}_std": float(top[f"{metric}_std"]) for metric in METRICS},
        }
        all_rows.extend(strategy_rows)

    return pd.DataFrame(all_rows), best_by_strategy


def evaluate_xgboost_variants(
    train: pd.DataFrame,
    tuned_params_by_strategy: dict[str, dict[str, object]],
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Đánh giá 4 biến thể (mặc định vs đã tinh chỉnh x 2 chiến lược) trên cùng các fold."""
    features, labels = _validate_train_frame(train, n_splits)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(splitter.split(features, labels))

    variants: list[tuple[str, str, dict[str, object] | None]] = [
        ("default_none", "none", None),
        ("default_class_weight", "class_weight", None),
        ("tuned_none", "none", tuned_params_by_strategy["none"]),
        ("tuned_class_weight", "class_weight", tuned_params_by_strategy["class_weight"]),
    ]

    rows: list[dict[str, object]] = []
    for variant_name, strategy, variant_params in variants:
        for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
            x_tr = features.iloc[train_idx]
            y_tr = labels.iloc[train_idx]
            x_val = features.iloc[val_idx]
            y_val = labels.iloc[val_idx]

            pipeline = build_xgboost_pipeline(
                strategy,
                params=variant_params,
                random_state=random_state,
                fold_weighted=True,
            )
            pipeline.fit(x_tr, y_tr)
            y_prob = pipeline.predict_proba(x_val)[:, 1]
            y_pred = pipeline.predict(x_val)

            rows.append({
                "variant": variant_name,
                "strategy": strategy,
                "fold": fold_idx,
                "average_precision": float(average_precision_score(y_val, y_prob)),
                "roc_auc": float(roc_auc_score(y_val, y_prob)),
                "precision": float(precision_score(y_val, y_pred, pos_label=1, zero_division=0)),
                "recall": float(recall_score(y_val, y_pred, pos_label=1, zero_division=0)),
                "f1": float(f1_score(y_val, y_pred, pos_label=1, zero_division=0)),
            })

    return pd.DataFrame(rows)


def summarize_xgboost_cv(cv_folds: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp điểm từng fold thành trung bình và độ lệch chuẩn mẫu (ddof=1)."""
    grouped = cv_folds.groupby(["variant", "strategy"], sort=False)
    summary = grouped["variant"].first().to_frame().drop(columns="variant").reset_index()

    for metric in METRICS:
        summary[f"{metric}_mean"] = grouped[metric].mean().values
        summary[f"{metric}_std"] = grouped[metric].std(ddof=1).values

    return summary


def select_overall_best(
    summary: pd.DataFrame,
    best_by_strategy: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Chọn cấu hình tinh chỉnh tốt nhất theo PR-AUC (average_precision_mean)."""
    tuned_rows = summary[summary["variant"].str.startswith("tuned_")].copy()
    if tuned_rows.empty:
        raise ValueError("Summary must contain at least one tuned variant")

    tuned_rows = tuned_rows.sort_values(
        by=["average_precision_mean", "f1_mean", "roc_auc_mean"],
        ascending=False,
    )
    winner = tuned_rows.iloc[0]
    strategy = str(winner["strategy"])

    return {
        "variant": str(winner["variant"]),
        "strategy": strategy,
        "params": dict(best_by_strategy[strategy]["params"]),  # type: ignore[arg-type]
        "cv_metrics": {
            metric: {
                "mean": float(winner[f"{metric}_mean"]),
                "std": float(winner[f"{metric}_std"]),
            }
            for metric in METRICS
        },
    }


def fit_best_xgboost_pipeline(
    train: pd.DataFrame,
    *,
    strategy: str,
    params: dict[str, object],
    random_state: int = 42,
) -> Pipeline:
    """Fit Pipeline XGBoost chuẩn (tương thích trực tiếp SHAP) trên toàn bộ tập train."""
    features, labels = _validate_train_frame(train, n_splits=1)
    spw = 1.0
    if strategy == "class_weight":
        neg_count = int((labels == 0).sum())
        pos_count = int((labels == 1).sum())
        spw = float(neg_count / pos_count)

    pipeline = build_xgboost_pipeline(
        strategy,
        params=params,
        random_state=random_state,
        fold_weighted=False,
        scale_pos_weight=spw,
    )
    pipeline.fit(features, labels)
    return pipeline


def main() -> None:
    """Chạy tinh chỉnh siêu tham số XGBoost, đánh giá 5-fold CV và lưu mô hình tốt nhất."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/train.csv"),
        help="Processed Telco training CSV",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("reports/results"),
        help="Directory for tuning and CV CSV/JSON outputs",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/xgboost_best.joblib"),
        help="Output path for fitted best XGBoost pipeline",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=40,
        help="Number of RandomizedSearchCV iterations per strategy",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of StratifiedKFold splits",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(args.input)
    tuning_results, best_by_strategy = tune_xgboost(
        train_df,
        n_iter=args.n_iter,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )

    tuned_params_by_strategy = {
        strategy: dict(info["params"])  # type: ignore[arg-type]
        for strategy, info in best_by_strategy.items()
    }
    cv_folds = evaluate_xgboost_variants(
        train_df,
        tuned_params_by_strategy,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )
    summary = summarize_xgboost_cv(cv_folds)
    overall_best = select_overall_best(summary, best_by_strategy)

    best_pipeline = fit_best_xgboost_pipeline(
        train_df,
        strategy=str(overall_best["strategy"]),
        params=dict(overall_best["params"]),  # type: ignore[arg-type]
        random_state=args.random_state,
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.model_output.parent.mkdir(parents=True, exist_ok=True)

    tuning_path = args.results_dir / "xgboost_tuning_results.csv"
    folds_path = args.results_dir / "xgboost_cv_folds.csv"
    best_params_path = args.results_dir / "xgboost_best_params.json"

    tuning_results.to_csv(tuning_path, index=False)
    cv_folds.to_csv(folds_path, index=False)

    payload = {
        "selection_metric": "average_precision",
        "n_splits": args.n_splits,
        "n_iter_per_strategy": args.n_iter,
        "random_state": args.random_state,
        "overall_best": overall_best,
        "best_by_strategy": best_by_strategy,
    }
    best_params_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    joblib.dump(best_pipeline, args.model_output)

    print(f"Saved {len(tuning_results)} tuning candidates to {tuning_path}")
    print(f"Saved {len(cv_folds)} CV fold rows to {folds_path}")
    print(f"Saved best parameters to {best_params_path}")
    print(f"Saved fitted best XGBoost pipeline to {args.model_output}")
    print(
        f"Winner: {overall_best['variant']} "
        f"(AP={overall_best['cv_metrics']['average_precision']['mean']:.4f}, "
        f"F1={overall_best['cv_metrics']['f1']['mean']:.4f})"
    )


if __name__ == "__main__":
    main()
