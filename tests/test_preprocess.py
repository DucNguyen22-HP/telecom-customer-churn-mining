import pandas as pd
import pytest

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
