"""Data loading, schema validation, and cleaning utilities."""

from pathlib import Path
import pandas as pd

# Shared project constants and paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
ALT_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_customer_churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_clean.csv"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
TARGET_COL = "Churn"
ID_COL = "customerID"

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw Telco Customer Churn CSV file.

    Args:
        path: Path to the raw CSV file.

    Returns:
        Raw DataFrame loaded from CSV.
    """
    if not path.exists() and path == RAW_DATA_PATH and ALT_RAW_DATA_PATH.exists():
        path = ALT_RAW_DATA_PATH
    return pd.read_csv(path)


def validate_schema(df: pd.DataFrame) -> None:
    """Validate that all expected columns exist in the DataFrame.

    Args:
        df: Input DataFrame to validate.

    Raises:
        ValueError: If any expected columns are missing.
    """
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")


def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Convert TotalCharges to numeric and fill blank values for zero-tenure rows.

    Args:
        df: Input DataFrame containing TotalCharges.

    Returns:
        DataFrame with TotalCharges converted to float.
    """
    df = df.copy()
    # TotalCharges contains whitespace strings when tenure == 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Encode Churn target column from Yes/No to 1/0.

    Args:
        df: Input DataFrame containing the target column.

    Returns:
        DataFrame with integer Churn column (0 or 1).

    Raises:
        ValueError: If unexpected target labels are found.
    """
    df = df.copy()
    cleaned = df[TARGET_COL].astype(str).str.strip()
    valid_labels = {"Yes", "No"}
    unknown = set(cleaned.unique()) - valid_labels
    if unknown:
        raise ValueError(f"Unexpected target labels found: {unknown}")
    df[TARGET_COL] = cleaned.map({"Yes": 1, "No": 0}).astype(int)
    return df


def drop_identifier(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the customerID column if present.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame without the identifier column.
    """
    df = df.copy()
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
    return df


def normalize_service_values(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize 'No internet service' and 'No phone service' values to 'No'.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with normalized service category labels.
    """
    df = df.copy()
    return df.replace({"No internet service": "No", "No phone service": "No"})


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full preprocessing pipeline on raw Telco data.

    Args:
        df: Raw DataFrame with 21 expected columns.

    Returns:
        Cleaned DataFrame ready for EDA and feature engineering.
    """
    validate_schema(df)
    out = clean_total_charges(df)
    out = encode_target(out)
    out = drop_identifier(out)
    out = normalize_service_values(out)
    return out
