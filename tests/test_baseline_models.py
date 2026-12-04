from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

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
