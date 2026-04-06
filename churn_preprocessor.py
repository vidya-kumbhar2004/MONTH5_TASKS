"""
src/data_processing/churn_preprocessor.py
-------------------------------------------
Feature engineering and preprocessing for customer_churn.csv.

Dataset columns
---------------
  CustomerID       : str   — unique ID (dropped before modelling)
  Tenure           : int   — months as a customer (1–71)
  MonthlyCharges   : int   — monthly bill in $ (20–199)
  TotalCharges     : int   — cumulative bill in $ (159–7992)
  Contract         : str   — 'Month-to-month', 'One year', 'Two year'
  PaymentMethod    : str   — 'Credit Card', 'Electronic Check', 'Bank Transfer'
  PaperlessBilling : str   — 'Yes' / 'No'
  SeniorCitizen    : int   — 0 or 1
  Churn            : int   — 0 (stayed) or 1 (churned)  ← TARGET
"""

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants derived from the real dataset
# ---------------------------------------------------------------------------

CHURN_DATA_PATH = "data/customer_churn.csv"
TARGET_COLUMN   = "Churn"
DROP_COLUMNS    = ["CustomerID"]          # Non-predictive identifier

# Categorical columns that need encoding
CATEGORICAL_COLUMNS = ["Contract", "PaymentMethod", "PaperlessBilling"]

# Numeric columns to scale
NUMERIC_COLUMNS = ["Tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

# Engineered feature names
ENGINEERED_FEATURES = [
    "ChargesPerMonth",       # TotalCharges / Tenure
    "HighValueCustomer",     # MonthlyCharges > median
    "LongTermCustomer",      # Tenure > 48 months
]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-driven features from raw customer data.

    New columns added
    -----------------
    ChargesPerMonth   : average monthly spend (TotalCharges / Tenure)
    HighValueCustomer : 1 if MonthlyCharges > dataset median (113)
    LongTermCustomer  : 1 if Tenure > 48 months
    """
    df = df.copy()

    # Avoid division by zero for brand-new customers (Tenure=0 shouldn't exist
    # but guard anyway)
    df["ChargesPerMonth"] = df["TotalCharges"] / df["Tenure"].replace(0, 1)

    # Threshold from dataset median (MonthlyCharges median ≈ 115)
    df["HighValueCustomer"] = (df["MonthlyCharges"] > 113).astype(int)

    # Long-term: top quartile of tenure (Q3 ≈ 54 months)
    df["LongTermCustomer"] = (df["Tenure"] > 48).astype(int)

    return df


# ---------------------------------------------------------------------------
# Main preprocessor
# ---------------------------------------------------------------------------

class ChurnPreprocessor:
    """
    Fit-transform pipeline for churn prediction.

    Steps
    -----
    1. Drop non-predictive columns (CustomerID)
    2. Engineer new features
    3. Label-encode categorical columns
    4. Standard-scale numeric columns

    Usage
    -----
    >>> pp = ChurnPreprocessor()
    >>> X_train, y_train = pp.fit_transform(train_df)
    >>> X_test           = pp.transform(test_df)
    """

    def __init__(self) -> None:
        self._encoders: dict[str, LabelEncoder] = {}
        self._scaler   = StandardScaler()
        self._fitted   = False
        self._feature_names: list[str] = []

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "ChurnPreprocessor":
        """Fit encoders and scaler on training data (does not transform)."""
        df = self._prepare(df)

        # Fit one LabelEncoder per categorical column
        for col in CATEGORICAL_COLUMNS:
            enc = LabelEncoder()
            enc.fit(df[col].astype(str))
            self._encoders[col] = enc

        # Fit scaler on all numeric + engineered numeric features
        all_numeric = NUMERIC_COLUMNS + ENGINEERED_FEATURES
        self._scaler.fit(df[all_numeric].values)

        self._feature_names = self._build_feature_names()
        self._fitted = True
        logger.info("ChurnPreprocessor fitted. Feature count: %d", len(self._feature_names))
        return self

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform raw DataFrame → feature matrix (no target column)."""
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        df = self._prepare(df)

        # Encode categoricals
        cat_parts = []
        for col in CATEGORICAL_COLUMNS:
            encoded = self._encoders[col].transform(df[col].astype(str))
            cat_parts.append(encoded.reshape(-1, 1))

        # Scale numerics
        all_numeric = NUMERIC_COLUMNS + ENGINEERED_FEATURES
        numeric_scaled = self._scaler.transform(df[all_numeric].values)

        return np.hstack([numeric_scaled] + cat_parts)

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit on df, then return (X, y) arrays.

        Returns
        -------
        X : np.ndarray — feature matrix
        y : np.ndarray — binary churn labels (0/1)
        """
        y = df[TARGET_COLUMN].to_numpy(dtype=np.int32)
        self.fit(df)
        X = self.transform(df)
        return X, y

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop IDs and engineer features before encoding/scaling."""
        df = df.drop(columns=DROP_COLUMNS, errors="ignore").copy()
        df = engineer_features(df)
        return df

    def _build_feature_names(self) -> list[str]:
        return NUMERIC_COLUMNS + ENGINEERED_FEATURES + CATEGORICAL_COLUMNS

    @property
    def feature_names(self) -> list[str]:
        return self._feature_names


# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------

def load_churn_data(path: str = CHURN_DATA_PATH) -> pd.DataFrame:
    """Load raw churn CSV and return a clean DataFrame."""
    df = pd.read_csv(path)
    logger.info(
        "Loaded churn data: %d rows, %d columns. Churn rate: %.1f%%",
        len(df),
        df.shape[1],
        df[TARGET_COLUMN].mean() * 100,
    )
    return df
