"""Feature engineering, stratified train/test split, and ColumnTransformer builder."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import RANDOM_STATE, TARGET_COL, TEST_SIZE

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific features for telecom churn modeling.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        DataFrame with engineered features added.
    """
    df = df.copy()
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    ).astype(str)

    service_count = sum((df[col] == "Yes").astype(int) for col in SERVICE_COLS if col in df.columns)
    internet_flag = (df["InternetService"] != "No").astype(int) if "InternetService" in df.columns else 0
    df["num_services"] = service_count + internet_flag

    # Avoid division by zero when tenure == 0
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split DataFrame into stratified train and test sets.

    Args:
        df: Feature-engineered DataFrame containing the target column.
        target_col: Name of the target column.
        test_size: Proportion of dataset to include in the test split.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def get_feature_lists(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Separate numeric and categorical feature names.

    Args:
        X: Feature DataFrame without the target column.

    Returns:
        Tuple of (numeric_cols, categorical_cols).
    """
    numeric_cols = [
        col for col in X.select_dtypes(include=[np.number]).columns if col != "SeniorCitizen"
    ]
    categorical_cols = [col for col in X.columns if col not in numeric_cols]
    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for scaling and encoding.

    Args:
        numeric_cols: List of numeric column names.
        categorical_cols: List of categorical column names.

    Returns:
        Configured ColumnTransformer instance.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="if_binary",
                    sparse_output=False,
                ),
                categorical_cols,
            ),
        ],
        verbose_feature_names_out=False,
    )
