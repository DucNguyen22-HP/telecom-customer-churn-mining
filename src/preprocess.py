import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TELCO_COLUMNS = (
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
)
CHURN_LABELS = {"No": 0, "Yes": 1}


def read_telco(path: Path) -> pd.DataFrame:
    """Read the original IBM Telco CSV and verify its schema."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        records = csv.reader(source)
        header = next((record for record in records if record), [])
        _validate_columns(header)
        for record in records:
            if record and len(record) != len(header):
                raise ValueError(
                    f"CSV line {records.line_num}: expected {len(header)} fields, "
                    f"found {len(record)}"
                )
        source.seek(0)
        return pd.read_csv(
            source,
            keep_default_na=False,
            dtype={"customerID": "string", "TotalCharges": "string"},
        )


def audit_telco(raw: pd.DataFrame) -> dict:
    """Summarize the input without changing its values."""
    _validate_columns(raw.columns)
    customer_ids = raw["customerID"].astype("string").str.strip()
    valid_ids = customer_ids[~_missing_values(customer_ids)]
    return {
        "rows": len(raw),
        "columns": len(raw.columns),
        "dtypes": raw.dtypes.astype(str).to_dict(),
        "missing_by_column": raw.apply(_missing_values).sum().to_dict(),
        "duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_customer_ids": int(valid_ids.duplicated().sum()),
        "churn_counts": raw["Churn"].value_counts(dropna=False).to_dict(),
    }


def clean_telco(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize IDs, numeric columns and the label, retaining unfilled charges."""
    _validate_columns(raw.columns)
    cleaned = raw.drop_duplicates(ignore_index=True)

    customer_ids = cleaned["customerID"].astype("string").str.strip()
    if _missing_values(customer_ids).any():
        raise ValueError("customerID contains missing or blank values")
    if customer_ids.duplicated().any():
        raise ValueError("customerID is shared by different rows")
    cleaned["customerID"] = customer_ids

    labels = cleaned["Churn"]
    invalid_labels = labels[~labels.isin(CHURN_LABELS)]
    if not invalid_labels.empty:
        raise ValueError(
            f"Churn must be Yes or No. Invalid values: {invalid_labels.unique().tolist()}"
        )
    cleaned["Churn"] = labels.map(CHURN_LABELS).astype("int64")

    for column in ("tenure", "SeniorCitizen"):
        numeric = _numeric_values(cleaned[column])
        if numeric.mod(1).ne(0).any():
            raise ValueError(f"{column} must contain whole numbers")
        cleaned[column] = numeric.astype("int64")

    cleaned["MonthlyCharges"] = _numeric_values(cleaned["MonthlyCharges"]).astype("float64")
    cleaned["TotalCharges"] = _numeric_values(
        cleaned["TotalCharges"], allow_missing=True
    ).astype("float64")
    return cleaned


def split_telco(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the cleaned data by churn and remove the customer identifier."""
    ordered = cleaned.sort_values("customerID")
    train, test = train_test_split(
        ordered, test_size=0.20, random_state=42, stratify=ordered["Churn"]
    )
    feature_columns = cleaned.columns.drop(["customerID", "Churn"]).tolist()
    output_columns = [*feature_columns, "Churn"]
    return (
        train.loc[:, output_columns].reset_index(drop=True),
        test.loc[:, output_columns].reset_index(drop=True),
    )


def build_preprocessor(*, scale_numeric: bool = False) -> ColumnTransformer:
    """Build an unfitted transformer for the 19 IBM Telco features."""
    numeric_columns = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_columns = [
        column for column in TELCO_COLUMNS
        if column not in {"customerID", "Churn"} and column not in numeric_columns
    ]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def main() -> None:
    """Create the fixed train and test CSVs from the original IBM file."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Original IBM Telco CSV")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for both splits")
    args = parser.parse_args()

    try:
        train, test = split_telco(clean_telco(read_telco(args.input)))
        outputs = {
            args.output_dir / "train.csv": train,
            args.output_dir / "test.csv": test,
        }
        input_path = args.input.resolve()
        for path in outputs:
            if path.resolve() == input_path:
                raise ValueError(f"Output would overwrite the input CSV: {path}")
            if path.is_dir():
                raise ValueError(f"Output CSV path is a directory: {path}")

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as staging_dir:
            staging = Path(staging_dir)
            for path, frame in outputs.items():
                frame.to_csv(staging / path.name, index=False)
            for path in outputs:
                (staging / path.name).replace(path)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    for path, frame in outputs.items():
        print(f"{path.name}: {len(frame)} rows, {int(frame['Churn'].sum())} churn")


def _validate_columns(columns) -> None:
    missing = [column for column in TELCO_COLUMNS if column not in columns]
    unexpected = [column for column in columns if column not in TELCO_COLUMNS]
    if missing or unexpected:
        raise ValueError(f"Invalid IBM Telco columns. Missing: {missing}. Unexpected: {unexpected}")
    if tuple(columns) != TELCO_COLUMNS:
        raise ValueError("IBM Telco columns must appear once and in the original header order")


def _missing_values(values: pd.Series) -> pd.Series:
    blank = values.astype("string").str.strip().eq("").fillna(False)
    return values.isna() | blank


def _numeric_values(values: pd.Series, *, allow_missing: bool = False) -> pd.Series:
    missing = _missing_values(values)
    if not allow_missing and missing.any():
        raise ValueError(f"{values.name} contains missing or blank values")
    try:
        numeric = pd.to_numeric(values.mask(missing))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{values.name} contains invalid numeric values: {error}") from error
    if numeric.isin([float("inf"), float("-inf")]).any():
        raise ValueError(f"{values.name} must contain finite values")
    return numeric


if __name__ == "__main__":
    main()
