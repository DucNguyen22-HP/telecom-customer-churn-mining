import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocess import TELCO_COLUMNS, build_preprocessor


def build_baseline_pipelines() -> dict[str, Pipeline]:
    """Build fresh, unfitted pipelines for the two IBM Telco baselines."""
    return {
        "logistic_regression": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight=None)),
        ]),
        "decision_tree": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=20, random_state=42, class_weight=None
            )),
        ]),
    }


def run_baseline_cv(train: pd.DataFrame) -> pd.DataFrame:
    """Score both baselines on the same stratified folds of the Telco train split."""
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

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    counts = labels.value_counts().reindex([0, 1], fill_value=0)
    if (counts < splitter.n_splits).any():
        raise ValueError(f"Each Churn class must have at least {splitter.n_splits} rows")

    features = train.drop(columns="Churn")
    labels = labels.astype("int64")
    folds = list(splitter.split(features, labels))
    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    }

    model_results = []
    for model_name, pipeline in build_baseline_pipelines().items():
        scores = cross_validate(
            pipeline, features, labels, cv=folds, scoring=scoring, error_score="raise"
        )
        model_results.append(pd.DataFrame({
            "model": model_name,
            "fold": range(1, len(folds) + 1),
            **{metric: scores[f"test_{metric}"] for metric in scoring},
        }))

    return pd.concat(model_results, ignore_index=True)
