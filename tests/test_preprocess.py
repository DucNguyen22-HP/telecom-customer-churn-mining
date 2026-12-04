import subprocess
import sys

import pandas as pd
import pytest
from scipy.sparse import issparse

from src import preprocess
from src.preprocess import audit_telco, clean_telco, read_telco


@pytest.fixture
def raw_telco():
    return pd.DataFrame({
        "customerID": [f"CUST-{number:02d}" for number in range(1, 11)],
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": range(1, 11),
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 29.85,
        "TotalCharges": "29.85",
        "Churn": ["Yes"] * 5 + ["No"] * 5,
    })


def test_read_telco_preserves_original_column_order(raw_telco, tmp_path):
    path = tmp_path / "telco.csv"
    raw_telco.to_csv(path, index=False)

    assert read_telco(path).columns.tolist() == raw_telco.columns.tolist()

    raw_telco[raw_telco.columns[::-1]].to_csv(path, index=False)
    with pytest.raises(ValueError, match="order"):
        read_telco(path)


@pytest.mark.parametrize("extra_field", [True, False])
def test_read_telco_rejects_wrong_row_width(raw_telco, tmp_path, extra_field):
    path = tmp_path / "telco.csv"
    header, row = raw_telco.iloc[:1].to_csv(index=False).splitlines()
    malformed_row = f"extra,{row}" if extra_field else row.rsplit(",", 1)[0]
    path.write_text(f"{header}\n{malformed_row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"line 2.*21 fields"):
        read_telco(path)


def test_audit_raw(raw_telco):
    raw_telco.loc[0, "TotalCharges"] = "  "
    raw_telco = pd.concat([raw_telco, raw_telco.iloc[[1]]], ignore_index=True)

    audit = audit_telco(raw_telco)

    assert audit["rows"] == 11
    assert audit["columns"] == 21
    assert audit["dtypes"]["TotalCharges"] == str(raw_telco["TotalCharges"].dtype)
    assert audit["missing_by_column"]["TotalCharges"] == 1
    assert audit["duplicate_rows"] == 1
    assert audit["duplicate_customer_ids"] == 1
    assert audit["churn_counts"] == {"Yes": 6, "No": 5}
    assert raw_telco.loc[0, "TotalCharges"] == "  "


def test_clean_total_charges_and_duplicates(raw_telco):
    raw_telco.loc[0, "TotalCharges"] = "  "
    raw_telco = pd.concat([raw_telco, raw_telco.iloc[[1]]], ignore_index=True)

    cleaned = clean_telco(raw_telco)

    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[1, "TotalCharges"] == 29.85
    assert len(cleaned) == 10
    assert set(cleaned["Churn"]) == {0, 1}
    assert cleaned.loc[0, "OnlineSecurity"] == "No internet service"
    assert cleaned["customerID"].is_unique
    assert cleaned["tenure"].dtype.kind == "i"
    assert cleaned["SeniorCitizen"].dtype.kind == "i"
    assert cleaned["MonthlyCharges"].dtype.kind == "f"
    assert cleaned["TotalCharges"].dtype.kind == "f"
    assert raw_telco.loc[0, "TotalCharges"] == "  "


def test_reject_invalid_total_charges(raw_telco):
    raw_telco.loc[0, "TotalCharges"] = "abc"

    with pytest.raises(ValueError, match="TotalCharges"):
        clean_telco(raw_telco)


@pytest.mark.parametrize("customer_id", ["CUST-02", "  ", None])
def test_reject_conflicting_customer_ids(raw_telco, customer_id):
    raw_telco.loc[0, "customerID"] = customer_id

    with pytest.raises(ValueError, match="customerID"):
        clean_telco(raw_telco)


def test_reject_wrong_schema_or_label(raw_telco, tmp_path):
    path = tmp_path / "telco.csv"
    raw_telco.drop(columns="Contract").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Contract"):
        read_telco(path)

    raw_telco.assign(**{"Churn Reason": "Unknown"}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Churn Reason"):
        read_telco(path)

    for label in ("", "Maybe"):
        raw_telco.loc[0, "Churn"] = label
        with pytest.raises(ValueError, match="Churn"):
            clean_telco(raw_telco)


def test_split_is_stratified_deterministic_and_disjoint(raw_telco):
    cleaned = clean_telco(raw_telco)
    train, test = preprocess.split_telco(cleaned)
    reversed_train, reversed_test = preprocess.split_telco(clean_telco(raw_telco.iloc[::-1]))

    assert (len(train), len(test)) == (8, 2)
    assert (train.Churn.sum(), test.Churn.sum()) == (4, 1)
    assert set(train.tenure).isdisjoint(test.tenure)
    pd.testing.assert_frame_equal(train, reversed_train)
    pd.testing.assert_frame_equal(test, reversed_test)
    for frame in (train, test):
        assert "customerID" not in frame.columns
        assert frame.columns[-1] == "Churn"
        assert frame.index.equals(pd.RangeIndex(len(frame)))


def test_cli_writes_only_train_and_test(raw_telco, tmp_path):
    source = tmp_path / "input.csv"
    output_dir = tmp_path / "processed"
    raw_telco.loc[0, "TotalCharges"] = "  "
    raw_telco.to_csv(source, index=False)
    original = source.read_bytes()
    command = [
        sys.executable, "-m", "src.preprocess",
        "--input", str(source), "--output-dir", str(output_dir),
    ]

    result = subprocess.run(command, capture_output=True, text=True, check=True)

    assert result.returncode == 0
    assert "train.csv: 8 rows, 4 churn" in result.stdout
    assert "test.csv: 2 rows, 1 churn" in result.stdout
    assert {path.name for path in output_dir.iterdir()} == {"train.csv", "test.csv"}
    expected_train, expected_test = preprocess.split_telco(clean_telco(read_telco(source)))
    for name, expected in (("train.csv", expected_train), ("test.csv", expected_test)):
        pd.testing.assert_frame_equal(pd.read_csv(output_dir / name), expected)
    assert source.read_bytes() == original

    first_run = {path.name: path.read_bytes() for path in output_dir.iterdir()}
    subprocess.run(command, capture_output=True, text=True, check=True)
    assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == first_run
    assert source.read_bytes() == original


def test_cli_validates_before_creating_output(raw_telco, tmp_path):
    source = tmp_path / "input.csv"
    output_dir = tmp_path / "processed"
    raw_telco.loc[0, "Churn"] = "Maybe"
    raw_telco.to_csv(source, index=False)

    result = subprocess.run(
        [
            sys.executable, "-m", "src.preprocess",
            "--input", str(source), "--output-dir", str(output_dir),
        ],
        capture_output=True, text=True,
    )

    assert result.returncode != 0
    assert "Churn" in result.stderr
    assert not output_dir.exists()


def test_cli_does_not_overwrite_input(raw_telco, tmp_path):
    source = tmp_path / "train.csv"
    raw_telco.to_csv(source, index=False)
    original = source.read_bytes()

    result = subprocess.run(
        [
            sys.executable, "-m", "src.preprocess",
            "--input", str(source), "--output-dir", str(tmp_path),
        ],
        capture_output=True, text=True,
    )

    assert result.returncode != 0
    assert "overwrite" in result.stderr
    assert source.read_bytes() == original
    assert not (tmp_path / "test.csv").exists()


def test_transformer_uses_train_statistics_and_handles_unseen_category(raw_telco):
    features = clean_telco(raw_telco).drop(columns=["customerID", "Churn"])
    train = features.iloc[:3].assign(TotalCharges=[10.0, 30.0, float("nan")])
    held_out = features.iloc[3:5].assign(
        TotalCharges=[float("nan"), 10000.0],
        Contract=["Unseen contract", "Month-to-month"],
    )

    transformer = preprocess.build_preprocessor()
    assert not hasattr(transformer, "transformers_")
    transformer.fit(train)
    train_encoded = transformer.transform(train)
    held_out_encoded = transformer.transform(held_out)
    names = transformer.get_feature_names_out().tolist()

    assert train_encoded.shape[1] == held_out_encoded.shape[1] == len(names)
    assert held_out_encoded[0, names.index("numeric__TotalCharges")] == pytest.approx(20.0)
    assert "categorical__Contract_Unseen contract" not in names
    assert "categorical__SeniorCitizen_0" in names


@pytest.mark.parametrize(
    ("scale_numeric", "expected"), [(True, [-1.0, 1.0]), (False, [10.0, 30.0])]
)
def test_scaling_is_optional(raw_telco, scale_numeric, expected):
    features = clean_telco(raw_telco).drop(columns=["customerID", "Churn"])
    train = features.iloc[:2].assign(TotalCharges=[10.0, 30.0])

    transformer = preprocess.build_preprocessor(scale_numeric=scale_numeric)
    encoded = transformer.fit_transform(train)
    total_charges = list(transformer.get_feature_names_out()).index("numeric__TotalCharges")
    values = encoded[:, total_charges]
    if issparse(values):
        values = values.toarray().ravel()

    assert list(values) == pytest.approx(expected)
