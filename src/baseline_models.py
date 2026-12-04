from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocess import build_preprocessor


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
