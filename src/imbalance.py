"""Module dùng chung xử lý mất cân bằng dữ liệu trong Pipeline cho bài toán IBM Telco Churn."""

import argparse
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocess import TELCO_COLUMNS, build_preprocessor

IMBALANCE_STRATEGIES: tuple[str, ...] = ("none", "class_weight", "smote")
DEFAULT_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
)


def _build_estimator(
    model_name: str,
    strategy: str,
    *,
    scale_pos_weight: float,
    random_state: int,
) -> BaseEstimator:
    """Khởi tạo bộ phân loại mới theo mô hình và chiến lược xử lý mất cân bằng."""
    # Chỉ bật class_weight="balanced" với các mô hình sklearn khi chọn chế độ class_weight
    class_weight = "balanced" if strategy == "class_weight" else None

    if model_name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight=class_weight,
        )
    if model_name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            random_state=random_state,
            class_weight=class_weight,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight=class_weight,
            n_jobs=-1,
        )
    if model_name == "xgboost":
        # XGBoost dùng scale_pos_weight thay cho class_weight để cân bằng lớp thiểu số
        spw = scale_pos_weight if strategy == "class_weight" else 1.0
        return XGBClassifier(
            n_estimators=200,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(
        f"Unsupported model '{model_name}'. Expected one of {DEFAULT_MODELS}."
    )


def build_imbalance_pipeline(
    model_name: str,
    strategy: str,
    *,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
) -> Pipeline | ImbPipeline:
    """Tạo một Pipeline mới chưa fit với chiến lược xử lý mất cân bằng tương ứng."""
    if strategy not in IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Unsupported strategy '{strategy}'. Expected one of {IMBALANCE_STRATEGIES}."
        )
    if model_name not in DEFAULT_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Expected one of {DEFAULT_MODELS}."
        )

    # Chỉ chuẩn hóa biến số với Logistic Regression; các mô hình cây giữ nguyên thang đo gốc
    preprocessor = build_preprocessor(scale_numeric=(model_name == "logistic_regression"))
    model = _build_estimator(
        model_name,
        strategy,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )

    if strategy == "smote":
        # Đặt SMOTE bên trong ImbPipeline để chỉ sinh mẫu trên tập train của từng fold, tránh Data Leakage
        return ImbPipeline([
            ("preprocessor", preprocessor),
            ("sampler", SMOTE(random_state=random_state)),
            ("model", model),
        ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


METRICS: tuple[str, ...] = (
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
)


def _validate_train_frame(train: pd.DataFrame, n_splits: int) -> tuple[pd.DataFrame, pd.Series]:
    """Kiểm tra đúng thứ tự cột Telco và nhãn nhị phân Churn (0/1) mà không làm đổi DataFrame gốc."""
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


def run_imbalance_cv(
    train: pd.DataFrame,
    models: tuple[str, ...] = DEFAULT_MODELS,
    strategies: tuple[str, ...] = IMBALANCE_STRATEGIES,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Đánh giá các mô hình qua 3 chiến lược mất cân bằng trên cùng các fold phân tầng."""
    features, labels = _validate_train_frame(train, n_splits)
    # Chia 5 fold phân tầng cố định random_state=42 để đối chiếu công bằng với baseline của nhóm
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(splitter.split(features, labels))

    rows: list[dict[str, object]] = []
    for model_name in models:
        for strategy in strategies:
            for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
                x_tr = features.iloc[train_idx]
                y_tr = labels.iloc[train_idx]
                x_val = features.iloc[val_idx]
                y_val = labels.iloc[val_idx]

                # Tính scale_pos_weight riêng trên tập train của từng fold để tránh rò rỉ tỷ lệ lớp
                spw = 1.0
                if model_name == "xgboost" and strategy == "class_weight":
                    pos_count = max(int((y_tr == 1).sum()), 1)
                    neg_count = int((y_tr == 0).sum())
                    spw = float(neg_count / pos_count)

                pipeline = build_imbalance_pipeline(
                    model_name,
                    strategy,
                    scale_pos_weight=spw,
                    random_state=random_state,
                )
                pipeline.fit(x_tr, y_tr)
                # Dự đoán xác suất (cho AP, ROC-AUC) và nhãn (cho Precision, Recall, F1) trên tập validation
                y_prob = pipeline.predict_proba(x_val)[:, 1]
                y_pred = pipeline.predict(x_val)

                rows.append({
                    "model": model_name,
                    "strategy": strategy,
                    "fold": fold_idx,
                    "average_precision": float(average_precision_score(y_val, y_prob)),
                    "roc_auc": float(roc_auc_score(y_val, y_prob)),
                    "precision": float(precision_score(y_val, y_pred, pos_label=1, zero_division=0)),
                    "recall": float(recall_score(y_val, y_pred, pos_label=1, zero_division=0)),
                    "f1": float(f1_score(y_val, y_pred, pos_label=1, zero_division=0)),
                })

    return pd.DataFrame(rows)


def summarize_imbalance_cv(cv_results: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp kết quả từng fold thành trung bình (mean) và độ lệch chuẩn mẫu (std, ddof=1)."""
    grouped = cv_results.groupby(["model", "strategy"], sort=False)
    summary = grouped["model"].first().to_frame().drop(columns="model").reset_index()

    for metric in METRICS:
        summary[f"{metric}_mean"] = grouped[metric].mean().values
        summary[f"{metric}_std"] = grouped[metric].std(ddof=1).values

    return summary


def main() -> None:
    """Chạy so sánh 3 chiến lược xử lý mất cân bằng trên tập train và xuất file CSV kết quả."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/train.csv"),
        help="Processed Telco training CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/results"),
        help="Directory for comparison CSV outputs",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(args.input)
    folds_df = run_imbalance_cv(train_df)
    summary_df = summarize_imbalance_cv(folds_df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds_path = args.output_dir / "imbalance_cv_folds.csv"
    summary_path = args.output_dir / "imbalance_comparison.csv"
    folds_df.to_csv(folds_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"Saved {len(folds_df)} fold rows to {folds_path}")
    print(f"Saved {len(summary_df)} summary rows to {summary_path}")


if __name__ == "__main__":
    main()
