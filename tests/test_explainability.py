"""Comprehensive unit tests for src/explainability.py (Packages J & K)."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.baseline_models import build_baseline_pipelines
from src.evaluation import evaluate
from src.explainability import (
    RISK_LABELS,
    aggregate_shap_by_original_feature,
    assign_risk_segment,
    build_retention_strategy,
    build_risk_value_matrix,
    check_shap_additivity,
    clean_feature_name,
    compare_shap_and_importance,
    compute_shap_values,
    evaluate_segment_separation,
    get_display_data,
    get_shap_output_unit,
    get_transformed_data,
    map_to_original_feature,
    model_feature_importance,
    plot_risk_segments,
    plot_shap_bar,
    plot_shap_beeswarm,
    plot_shap_dependence,
    plot_shap_vs_model_importance,
    plot_shap_waterfall,
    profile_segments,
    select_representative_cases,
    shap_importance_table,
)
from src.preprocess import build_preprocessor


@pytest.fixture
def synthetic_telco_fit() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Create a compact synthetic Telco dataset for testing SHAP and segmentation."""
    rng = np.random.default_rng(7)
    n_total = 150
    tenure = rng.integers(1, 72, size=n_total)
    contract = np.where(tenure < 20, "Month-to-month", rng.choice(["One year", "Two year"], size=n_total))
    monthly = np.where(
        contract == "Month-to-month",
        rng.uniform(72, 105, size=n_total),
        rng.uniform(22, 60, size=n_total),
    )
    internet = np.where(monthly > 68, "Fiber optic", "DSL")
    payment = np.where(contract == "Month-to-month", "Electronic check", "Bank transfer (automatic)")
    tech_support = np.where(contract == "Month-to-month", "No", "Yes")
    online_sec = np.where(contract == "Month-to-month", "No", "Yes")
    total_charges = np.where(tenure == 1, np.nan, tenure * monthly)

    logits = -2.0 + 2.2 * (contract == "Month-to-month") - 0.035 * tenure + 0.015 * (monthly - 50)
    probs = 1.0 / (1.0 + np.exp(-logits))
    churn = (rng.uniform(0, 1, size=n_total) < probs).astype(int)

    df = pd.DataFrame(
        {
            "gender": rng.choice(["Female", "Male"], size=n_total),
            "SeniorCitizen": rng.choice([0, 1], size=n_total, p=[0.8, 0.2]),
            "Partner": rng.choice(["Yes", "No"], size=n_total),
            "Dependents": rng.choice(["Yes", "No"], size=n_total),
            "tenure": tenure,
            "PhoneService": "Yes",
            "MultipleLines": rng.choice(["Yes", "No"], size=n_total),
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": rng.choice(["Yes", "No"], size=n_total),
            "DeviceProtection": rng.choice(["Yes", "No"], size=n_total),
            "TechSupport": tech_support,
            "StreamingTV": rng.choice(["Yes", "No"], size=n_total),
            "StreamingMovies": rng.choice(["Yes", "No"], size=n_total),
            "Contract": contract,
            "PaperlessBilling": rng.choice(["Yes", "No"], size=n_total),
            "PaymentMethod": payment,
            "MonthlyCharges": np.round(monthly, 2),
            "TotalCharges": np.round(total_charges, 2),
        }
    )
    y = pd.Series(churn, name="Churn")
    return (
        df.iloc[:110].reset_index(drop=True),
        y.iloc[:110].reset_index(drop=True),
        df.iloc[110:].reset_index(drop=True),
        y.iloc[110:].reset_index(drop=True),
    )


def test_clean_and_map_original_feature_names():
    orig = ["tenure", "Contract", "OnlineSecurity", "MonthlyCharges", "A", "A_B"]
    assert clean_feature_name("numeric__tenure") == "tenure"
    assert clean_feature_name("categorical__Contract_Month-to-month") == "Contract_Month-to-month"
    assert map_to_original_feature("numeric__tenure", orig) == "tenure"
    assert map_to_original_feature("categorical__Contract_Month-to-month", orig) == "Contract"
    assert map_to_original_feature("categorical__OnlineSecurity_No internet service", orig) == "OnlineSecurity"
    assert map_to_original_feature("categorical__A_B_Yes", orig) == "A_B"


@pytest.mark.parametrize(
    ("model_key", "expected_unit"),
    [("logistic_regression", "log-odds"), ("decision_tree", "probability")],
)
def test_shap_display_data_units_and_additivity(synthetic_telco_fit, model_key, expected_unit):
    X_train, y_train, X_val, _ = synthetic_telco_fit
    pipe = build_baseline_pipelines()[model_key].fit(X_train, y_train)

    assert get_shap_output_unit(pipe) == expected_unit

    X_trans = get_transformed_data(pipe, X_val)
    assert isinstance(X_trans, pd.DataFrame)
    assert len(X_trans) == len(X_val)

    # Display data must preserve unscaled numeric values (tenure > 0, MonthlyCharges >= 20)
    display_df = get_display_data(pipe, X_val, X_trans)
    np.testing.assert_allclose(display_df["tenure"].to_numpy(), X_val["tenure"].to_numpy(dtype=float))
    np.testing.assert_allclose(
        display_df["MonthlyCharges"].to_numpy(), X_val["MonthlyCharges"].to_numpy(dtype=float)
    )

    exp = compute_shap_values(pipe, X_val, X_background=X_train)
    assert exp.values.ndim == 2
    assert exp.values.shape == X_trans.shape
    assert exp.display_data is not None
    tenure_idx = exp.feature_names.index("tenure")
    np.testing.assert_allclose(exp.display_data[:, tenure_idx], X_val["tenure"].to_numpy(dtype=float))

    # Verify mathematical SHAP local accuracy (additivity axiom)
    add_check = check_shap_additivity(pipe, X_val, exp, atol=1e-3)
    assert add_check["passed"] is True
    assert add_check["output_unit"] == expected_unit

    tbl = shap_importance_table(exp)
    assert tbl["mean_abs_shap"].is_monotonic_decreasing
    assert pytest.approx(tbl["shap_share"].sum(), abs=1e-6) == 1.0

    grouped = aggregate_shap_by_original_feature(exp, X_train.columns.tolist())
    assert set(grouped["original_feature"]).issubset(set(X_train.columns))

    comp = compare_shap_and_importance(exp, pipe)
    assert len(comp) == X_trans.shape[1]


def test_linear_correlation_dependent_perturbation_and_plots(synthetic_telco_fit, tmp_path):
    X_train, y_train, X_val, y_val = synthetic_telco_fit
    pipe = build_baseline_pipelines()["logistic_regression"].fit(X_train, y_train)
    proba = pipe.predict_proba(X_val)[:, 1]

    exp_indep = compute_shap_values(pipe, X_val, X_background=X_train, linear_perturbation="interventional")
    exp_corr = compute_shap_values(
        pipe, X_val, X_background=X_train, linear_perturbation="correlation_dependent"
    )
    assert exp_corr.values.shape == exp_indep.values.shape
    assert check_shap_additivity(pipe, X_val, exp_corr, atol=1e-2)["passed"] is True

    cases = select_representative_cases(X_val, y_val, proba, threshold=0.5)
    first_case = next(iter(cases.values()))
    tbl = shap_importance_table(exp_indep)
    comp = compare_shap_and_importance(exp_indep, pipe)
    top_feat = tbl.iloc[0]["feature"]

    paths = [tmp_path / f"p{i}.png" for i in range(5)]
    figs = [
        plot_shap_bar(tbl, top_n=10, output_unit="log-odds", save_path=paths[0]),
        plot_shap_beeswarm(exp_indep, max_display=10, output_unit="log-odds", save_path=paths[1]),
        plot_shap_dependence(exp_indep, top_feat, show_interaction_color=False, save_path=paths[2]),
        plot_shap_waterfall(exp_indep, first_case["row_pos"], max_display=8, save_path=paths[3]),
        plot_shap_vs_model_importance(comp, top_n=10, save_path=paths[4]),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 0
    for f in figs:
        plt.close(f)


def test_threshold_and_quantile_risk_segmentation_and_dynamic_strategy(synthetic_telco_fit, tmp_path):
    X_train, y_train, X_val, y_val = synthetic_telco_fit
    pipe = build_baseline_pipelines()["logistic_regression"].fit(X_train, y_train)
    proba = pipe.predict_proba(X_val)[:, 1]

    # Fixed threshold mode
    seg_thr = assign_risk_segment(proba, low=0.30, high=0.60, method="threshold")
    assert list(seg_thr.cat.categories) == RISK_LABELS

    # Quantile mode remains balanced even when probabilities are artificially inflated (like class_weight)
    inflated_proba = np.clip(0.55 + 0.40 * proba, 0.0, 1.0)
    seg_q = assign_risk_segment(inflated_proba, method="quantile", low_quantile=0.60, high_quantile=0.80)
    counts = seg_q.value_counts()
    assert counts["Low"] > 0 and counts["Medium"] > 0 and counts["High"] > 0
    assert pytest.approx(counts["High"] / len(X_val), abs=0.05) == 0.20

    prof = profile_segments(X_val, seg_q, y_val, y_proba=inflated_proba)
    assert {"expected_monthly_revenue_loss", "mean_expected_loss_per_customer"}.issubset(prof.columns)
    assert (prof["expected_monthly_revenue_loss"] >= 0.0).all()

    chi_res = evaluate_segment_separation(seg_q, y_val)
    assert {"chi2", "dof", "p_value", "significant"}.issubset(chi_res)
    assert 0.0 <= chi_res["p_value"] <= 1.0

    rv_matrix = build_risk_value_matrix(X_val, seg_q, y_val, inflated_proba)
    assert {"risk_segment", "value_tier", "expected_monthly_loss", "mean_expected_loss_per_customer"}.issubset(
        rv_matrix.columns
    )
    assert rv_matrix["mean_expected_loss_per_customer"].is_monotonic_decreasing
    assert pytest.approx(rv_matrix["expected_loss_share"].sum(), abs=1e-6) == 1.0

    strat = build_retention_strategy(prof)
    # Dynamic key_drivers must contain observed numeric stats rather than static boilerplate
    assert "tenure TB" in strat.iloc[0]["key_drivers"]
    assert "cước TB $" in strat.iloc[0]["key_drivers"]

    seg_path = tmp_path / "segments.png"
    fig = plot_risk_segments(prof, save_path=seg_path)
    assert seg_path.exists() and seg_path.stat().st_size > 0
    plt.close(fig)


@pytest.mark.parametrize("kind", ["random_forest", "xgboost", "smote_logreg", "multistep_smote"])
def test_compatibility_and_additivity_across_team_pipeline_architectures(synthetic_telco_fit, kind):
    """Verify Packages I & J work across RF, XGBoost, SMOTE, and multi-step pipelines."""
    X_train, y_train, X_val, y_val = synthetic_telco_fit
    if kind == "random_forest":
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42)),
        ])
        expected_unit = "probability"
    elif kind == "xgboost":
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", XGBClassifier(n_estimators=20, max_depth=3, eval_metric="logloss", random_state=42)),
        ])
        expected_unit = "log-odds"
    elif kind == "smote_logreg":
        pipe = ImbPipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("sampler", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000)),
        ])
        expected_unit = "log-odds"
    else:
        # Multi-step pipeline with custom step names (mimicking imputer -> sampler -> encoder -> model)
        num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        cat_cols = [c for c in X_train.columns if c not in num_cols]
        enc = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ])
        pipe = ImbPipeline([
            ("feature_encoder", enc),
            ("oversampler", SMOTE(random_state=42)),
            ("classifier", RandomForestClassifier(n_estimators=15, max_depth=4, random_state=42)),
        ])
        expected_unit = "probability"

    eval_res = evaluate(pipe, X_train, y_train, X_val, y_val, model_name=kind, n_splits=3)
    fitted = eval_res["fitted_pipeline"]

    assert get_shap_output_unit(fitted) == expected_unit
    exp = compute_shap_values(fitted, X_val, X_background=X_train)
    assert exp.values.ndim == 2
    assert check_shap_additivity(fitted, X_val, exp, atol=1e-2)["passed"] is True
    assert len(model_feature_importance(fitted)) == exp.values.shape[1]
