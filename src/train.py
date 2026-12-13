"""Model training, imbalance handling experiments, hyperparameter tuning, and persistence."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.feature_engineering import build_preprocessor, get_feature_lists
from src.preprocessing import MODELS_DIR, N_SPLITS, RANDOM_STATE

MODEL_NAMES = ["logistic_regression", "decision_tree", "random_forest", "xgboost"]
STRATEGIES = ["none", "class_weight", "smote"]

PARAM_GRIDS: dict[str, dict] = {
    "logistic_regression": {
        "model__C": np.logspace(-3, 2, 20),
    },
    "decision_tree": {
        "model__max_depth": list(range(3, 13)),
        "model__min_samples_leaf": [5, 10, 20, 50],
    },
    "random_forest": {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [None, 6, 10, 14],
        "model__min_samples_leaf": [1, 3, 5, 10],
        "model__max_features": ["sqrt", 0.5],
    },
    "xgboost": {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
    },
}


def get_model(name: str, strategy: str, y_train: pd.Series) -> BaseEstimator:
    """Instantiate a classifier configured for the given imbalance strategy.

    Args:
        name: Model identifier from MODEL_NAMES.
        strategy: Imbalance handling strategy ('none', 'class_weight', or 'smote').
        y_train: Training target series used to compute class ratio for XGBoost.

    Returns:
        Configured scikit-learn/XGBoost estimator.
    """
    use_weight = strategy == "class_weight"
    cw = "balanced" if use_weight else None

    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight=cw, random_state=RANDOM_STATE)
    if name == "decision_tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=RANDOM_STATE)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1)
    if name == "xgboost":
        pos_count = max(int((y_train == 1).sum()), 1)
        neg_count = int((y_train == 0).sum())
        spw = (neg_count / pos_count) if use_weight else 1.0
        return XGBClassifier(
            n_estimators=200,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model name: {name}")


def build_pipeline(
    name: str,
    strategy: str,
    preprocessor: ColumnTransformer,
    y_train: pd.Series,
) -> ImbPipeline:
    """Build an imblearn Pipeline that prevents data leakage during CV.

    Args:
        name: Model identifier.
        strategy: Imbalance strategy ('none', 'class_weight', 'smote').
        preprocessor: Fitted or unfitted ColumnTransformer.
        y_train: Training target series.

    Returns:
        Configured imblearn Pipeline.
    """
    steps: list[tuple[str, object]] = [("preprocessor", preprocessor)]
    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", get_model(name, strategy, y_train)))
    return ImbPipeline(steps=steps)


def run_cv_experiment(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Evaluate all model x imbalance strategy combinations using Stratified K-Fold CV.

    Args:
        X_train: Training feature DataFrame.
        y_train: Training target Series.

    Returns:
        Summary DataFrame with mean and std for all evaluation metrics.
    """
    num_cols, cat_cols = get_feature_lists(X_train)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["precision", "recall", "f1", "roc_auc", "average_precision"]
    rows = []

    for name in MODEL_NAMES:
        for strategy in STRATEGIES:
            preprocessor = build_preprocessor(num_cols, cat_cols)
            pipe = build_pipeline(name, strategy, preprocessor, y_train)
            scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            row: dict[str, object] = {"model": name, "strategy": strategy}
            for metric in scoring:
                vals = scores[f"test_{metric}"]
                row[f"{metric}_mean"] = float(np.mean(vals))
                row[f"{metric}_std"] = float(np.std(vals))
            rows.append(row)

    return pd.DataFrame(rows)


def tune_pipeline(
    pipeline: ImbPipeline,
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 30,
) -> tuple[ImbPipeline, dict]:
    """Tune hyperparameters using RandomizedSearchCV optimizing PR-AUC.

    Args:
        pipeline: Base imblearn Pipeline to tune.
        name: Model identifier matching PARAM_GRIDS.
        X_train: Training features.
        y_train: Training target.
        n_iter: Number of parameter settings sampled.

    Returns:
        Tuple of (best_estimator, best_params).
    """
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=PARAM_GRIDS[name],
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def save_model(pipeline: ImbPipeline, name: str, models_dir: Path = MODELS_DIR) -> Path:
    """Persist trained pipeline to disk via joblib.

    Args:
        pipeline: Fitted pipeline object.
        name: Output filename stem.
        models_dir: Directory to save model artifacts.

    Returns:
        Path to saved .joblib file.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / f"{name}.joblib"
    joblib.dump(pipeline, out_path)
    return out_path
