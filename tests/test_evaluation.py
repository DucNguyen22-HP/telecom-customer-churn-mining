"""Comprehensive unit tests for src/evaluation.py (Package I)."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.baseline_models import build_baseline_pipelines
from src.evaluation import (
    bootstrap_metric_ci,
    build_final_team_pipelines,
    calibrate_pipeline,
    classify_predictions,
    compare_models_statistical,
    compute_calibration_summary,
    compute_lift_table,
    compute_metrics,
    compute_oof_fold_metrics,
    evaluate,
    evaluate_models,
    evaluate_nested_oof_thresholds,
    evaluate_oof,
    evaluate_subgroups,
    find_optimal_threshold,
    get_oof_proba,
    holm_bonferroni_adjust,
    load_split_data,
    load_train_split,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_error_profile,
    plot_gain_lift_curves,
    plot_roc_pr_curves,
    plot_subgroup_metrics,
    plot_threshold_tradeoff,
    summarize_error_groups,
    threshold_table,
    unwrap_estimator,
)


@pytest.fixture
def synthetic_telco() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Create a realistic synthetic Telco train/test split with clear churn signal."""
    rng = np.random.default_rng(42)
    n_total = 180
    tenure = rng.integers(1, 72, size=n_total)
    contract = np.where(tenure < 18, "Month-to-month", rng.choice(["One year", "Two year"], size=n_total))
    monthly = np.where(
        contract == "Month-to-month",
        rng.uniform(70, 105, size=n_total),
        rng.uniform(20, 65, size=n_total),
    )
    internet = np.where(monthly > 68, "Fiber optic", "DSL")
    payment = np.where(contract == "Month-to-month", "Electronic check", "Credit card (automatic)")
    tech_support = np.where(contract == "Month-to-month", "No", "Yes")
    online_sec = np.where(contract == "Month-to-month", "No", "Yes")
    total_charges = np.where(tenure == 1, np.nan, tenure * monthly)

    logits = -1.8 + 1.9 * (contract == "Month-to-month") - 0.03 * tenure + 0.015 * (monthly - 50)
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
        df.iloc[:130].reset_index(drop=True),
        y.iloc[:130].reset_index(drop=True),
        df.iloc[130:].reset_index(drop=True),
        y.iloc[130:].reset_index(drop=True),
    )


def test_compute_metrics_includes_f2_brier_and_log_loss():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_proba = np.array([0.9, 0.7, 0.4, 0.6, 0.2, 0.1])

    m = compute_metrics(y_true, y_proba, threshold=0.5)
    assert m["tp"] == 2
    assert m["fn"] == 1
    assert m["fp"] == 1
    assert m["tn"] == 2
    assert m["n_flagged"] == 3
    assert pytest.approx(m["flagged_rate"]) == 0.5
    assert pytest.approx(m["precision"]) == 2 / 3
    assert pytest.approx(m["recall"]) == 2 / 3
    assert pytest.approx(m["f1"]) == 2 / 3
    assert pytest.approx(m["f2"]) == 2 / 3
    assert pytest.approx(m["accuracy"]) == 4 / 6
    assert 0.0 <= m["brier_score"] <= 1.0
    assert m["log_loss"] > 0.0

    # Constant predictor edge case must remain finite without crashing
    const_m = compute_metrics(y_true, np.full(6, 0.5), threshold=0.5)
    assert np.isfinite(const_m["pr_auc"])
    assert np.isfinite(const_m["brier_score"])


def test_compute_metrics_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="threshold"):
        compute_metrics([0, 1], [0.2, 0.8], threshold=1.5)
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_metrics([0, 1], [0.2])
    with pytest.raises(ValueError, match="binary"):
        compute_metrics([0, 2], [0.2, 0.8])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_metrics([0, 1], [-0.1, 0.8])
    with pytest.raises(ValueError, match="finite"):
        compute_metrics([0, 1], [np.nan, 0.8])


def test_fine_threshold_search_and_cost_sensitive_strategies():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_proba = np.array([0.95, 0.80, 0.43, 0.34, 0.55, 0.30, 0.25, 0.20, 0.10, 0.05])

    tbl = threshold_table(y_true, y_proba)
    assert len(tbl) == 17
    assert {"expected_net_benefit", "f2", "brier_score", "log_loss"}.issubset(tbl.columns)

    # Fine 0.01 grid catches exact cutoff between 0.30 and 0.34
    thr_f1 = find_optimal_threshold(y_true, y_proba, strategy="max_f1")
    thr_f2 = find_optimal_threshold(y_true, y_proba, strategy="max_fbeta", beta=2.0)
    thr_rec = find_optimal_threshold(y_true, y_proba, strategy="min_recall", min_recall=0.95)
    thr_profit = find_optimal_threshold(
        y_true,
        y_proba,
        strategy="max_expected_profit",
        value_tp=300.0,
        save_rate=0.30,
        cost_contact=25.0,
    )
    assert 0.31 <= thr_f1 <= 0.34
    assert 0.31 <= thr_f2 <= 0.34
    assert 0.31 <= thr_rec <= 0.34
    assert 0.31 <= thr_profit <= 0.34

    with pytest.raises(ValueError, match="save_rate"):
        find_optimal_threshold(y_true, y_proba, strategy="max_expected_profit", save_rate=0.0)
    with pytest.raises(ValueError, match="Unknown threshold strategy"):
        find_optimal_threshold(y_true, y_proba, strategy="invalid")

    # Holm-Bonferroni multiple-testing correction: [0.01, 0.04, 0.03] -> [0.03, 0.06, 0.06]
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06], atol=1e-9)
    assert len(holm_bonferroni_adjust([])) == 0


def test_calibration_summary_and_calibrate_pipeline(synthetic_telco):
    X_train, y_train, X_test, y_test = synthetic_telco
    pipe = build_baseline_pipelines()["logistic_regression"].fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]

    bins_df, summary = compute_calibration_summary(y_test, probs, n_bins=5)
    assert len(bins_df) >= 2
    assert {"brier_score", "log_loss", "ece", "calibration_ratio", "is_well_calibrated"}.issubset(summary)
    assert 0.0 <= summary["ece"] <= 1.0

    # Artificially distorted probabilities (mimicking class_weight='balanced') must fail calibration check
    distorted = np.clip(probs * 1.9 + 0.20, 0.0, 1.0)
    _, distorted_sum = compute_calibration_summary(y_test, distorted, n_bins=5)
    assert distorted_sum["calibration_ratio"] > 1.25
    assert distorted_sum["is_well_calibrated"] is False

    cal_model = calibrate_pipeline(pipe, X_train, y_train, method="sigmoid", n_splits=3)
    cal_probs = cal_model.predict_proba(X_test)[:, 1]
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))


def test_nested_oof_thresholds_and_bootstrap_statistical_comparison(synthetic_telco):
    X_train, y_train, _, _ = synthetic_telco
    pipes = build_baseline_pipelines()
    oof_lr = get_oof_proba(pipes["logistic_regression"], X_train, y_train, n_splits=3)
    oof_dt = get_oof_proba(pipes["decision_tree"], X_train, y_train, n_splits=3)

    nested = evaluate_nested_oof_thresholds(y_train, oof_lr, strategy="max_f1", n_splits=3)
    assert len(nested["fold_thresholds"]) == 3
    assert nested["threshold_std"] >= 0.0
    assert len(nested["fold_df"]) == 3
    assert 0.0 <= nested["nested_metrics"]["f1"] <= 1.0

    ci_df = bootstrap_metric_ci(y_train, oof_lr, threshold=0.35, n_bootstrap=100, random_state=42)
    assert set(ci_df["metric"]) == {"pr_auc", "roc_auc", "brier_score", "precision", "recall", "f1", "f2"}
    assert (ci_df["ci_lower"] <= ci_df["ci_upper"]).all()

    stat = compare_models_statistical(
        y_train, oof_lr, oof_dt, name_a="lr", name_b="dt", n_bootstrap=100, random_state=42
    )
    assert stat["pr_auc_diff_ci"][0] <= stat["pr_auc_diff_ci"][1]
    assert 0.0 <= stat["pr_auc_p_value"] <= 1.0
    assert 0.0 <= stat["mcnemar_p_value"] <= 1.0


def test_unwrap_searchcv_and_refit_false(synthetic_telco):
    X_train, y_train, X_test, y_test = synthetic_telco
    pipe = build_baseline_pipelines()["logistic_regression"]

    search = GridSearchCV(pipe, param_grid={"model__C": [0.5, 1.0]}, cv=2, scoring="average_precision")
    with pytest.raises(ValueError, match="unfitted SearchCV"):
        unwrap_estimator(search)

    search.fit(X_train, y_train)
    unwrapped = unwrap_estimator(search)
    assert unwrapped is search.best_estimator_

    # evaluate() must cleanly unwrap fitted SearchCV and also work with refit=False
    res_search = evaluate(search, X_train, y_train, X_test, y_test, model_name="lr_grid", n_splits=3)
    assert res_search["eval_split"] == "holdout_test"

    fitted_direct = pipe.fit(X_train, y_train)
    res_norefit = evaluate(
        fitted_direct, X_train, y_train, X_test, y_test, model_name="lr_fitted", refit=False, n_splits=3
    )
    assert res_norefit["fitted_pipeline"] is fitted_direct


def test_evaluate_selects_threshold_from_oof_only_and_avoids_test_leakage(synthetic_telco):
    X_train, y_train, X_test, y_test = synthetic_telco
    pipe = build_baseline_pipelines()["logistic_regression"]

    res_a = evaluate(pipe, X_train, y_train, X_test, y_test, model_name="lr", n_splits=3)
    res_b = evaluate(pipe, X_train, y_train, X_test, 1 - y_test, model_name="lr", n_splits=3)

    assert res_a["optimal_thresholds"] == res_b["optimal_thresholds"]
    assert res_a["selected_threshold"] == res_b["selected_threshold"]
    assert len(res_a["metrics_rows"]) == 5
    assert "threshold_table_test_diagnostic" in res_a
    assert "calibration_summary" in res_a
    assert "lift_table" in res_a
    assert "subgroup_metrics" in res_a
    assert not hasattr(pipe.named_steps["preprocessor"], "transformers_")


def test_lift_table_subgroup_slicing_and_all_plots(synthetic_telco, tmp_path):
    X_train, y_train, _, _ = synthetic_telco
    pipe = build_baseline_pipelines()["logistic_regression"]
    res = evaluate_oof(pipe, X_train, y_train, model_name="lr", n_splits=3)

    lift_df = compute_lift_table(y_train, res["oof_proba"], n_bins=5)
    assert len(lift_df) == 5
    assert pytest.approx(lift_df.iloc[-1]["cum_churn_capture"]) == 1.0
    assert pytest.approx(lift_df.iloc[-1]["cum_lift"]) == 1.0

    sub_df = evaluate_subgroups(X_train, y_train, res["oof_proba"], threshold=res["selected_threshold"])
    assert {"tenure_band", "Contract", "InternetService", "SeniorCitizen"}.issubset(
        set(sub_df["slice_feature"])
    )

    err_df = classify_predictions(X_train, y_train, res["oof_proba"], threshold=res["selected_threshold"])
    summary = summarize_error_groups(err_df)

    paths = [
        tmp_path / "cm.png",
        tmp_path / "roc_pr.png",
        tmp_path / "cal.png",
        tmp_path / "lift.png",
        tmp_path / "thr.png",
        tmp_path / "err.png",
        tmp_path / "sub.png",
    ]
    figs = [
        plot_confusion_matrix(y_train, (res["oof_proba"] >= res["selected_threshold"]).astype(int), save_path=paths[0]),
        plot_roc_pr_curves({"lr": (y_train.to_numpy(), res["oof_proba"])}, save_path=paths[1]),
        plot_calibration_curve({"lr": (y_train.to_numpy(), res["oof_proba"])}, n_bins=5, save_path=paths[2]),
        plot_gain_lift_curves({"lr": (y_train.to_numpy(), res["oof_proba"])}, n_bins=5, save_path=paths[3]),
        plot_threshold_tradeoff(res["threshold_table_oof"], res["optimal_thresholds"], save_path=paths[4]),
        plot_error_profile(summary, save_path=paths[5]),
        plot_subgroup_metrics(sub_df, save_path=paths[6]),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 0
    for f in figs:
        plt.close(f)


def test_load_shared_telco_splits_and_schema_guard(tmp_path):
    X_train, y_train = load_train_split()
    X_train2, X_test, y_train2, y_test = load_split_data()
    assert len(X_train) == 5634
    assert len(X_test) == 1409
    assert X_train.shape[1] == 19
    assert y_train.sum() == 1495
    assert y_test.sum() == 374
    pd.testing.assert_frame_equal(X_train, X_train2)
    pd.testing.assert_series_equal(y_train, y_train2)

    # Reject accidental customerID leakage in processed CSV
    bad_csv = tmp_path / "bad.csv"
    X_train.head(5).assign(customerID="ID-1", Churn=y_train.head(5)).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="customerID"):
        load_train_split(bad_csv)


def test_build_final_team_pipelines_structure():
    pipes = build_final_team_pipelines()
    assert list(pipes.keys()) == ["logistic_regression", "decision_tree", "random_forest", "xgboost"]
    pipes_w = build_final_team_pipelines(
        include_xgb_weighted=True, y_train=np.array([0, 0, 0, 1])
    )
    assert "xgboost_class_weight" in pipes_w
    assert pytest.approx(pipes_w["xgboost_class_weight"].named_steps["model"].scale_pos_weight) == 3.0
    assert pipes["random_forest"].named_steps["model"].n_estimators == 400
    assert pipes["xgboost"].named_steps["model"].n_estimators == 500
    assert pipes["xgboost"].named_steps["model"].max_depth == 2

