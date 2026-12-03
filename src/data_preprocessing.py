"""Loading, cleaning, feature engineering and splitting."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_COLUMNS, RANDOM_STATE, RAW_COLUMNS, RAW_DATA_PATH, SCALE_COLUMNS,
    TARGET_COLUMN, TEST_SIZE,
)


def load_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in data/raw/."
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values and exact duplicate rows."""
    return df.dropna().drop_duplicates().reset_index(drop=True)


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw columns (Time, V1-V28, Amount) -> model features (V1-V28, Hour, Amount_log).

    Hour:       hour of day derived from Time (seconds since the first transaction).
    Amount_log: log(1 + Amount) to tame the heavy right skew.
    """
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if raw[RAW_COLUMNS].isnull().any().any():
        raise ValueError("Input contains missing values in required columns.")
    out = raw[RAW_COLUMNS].copy()
    out["Hour"] = ((out["Time"] // 3600) % 24).astype(float)
    out["Amount_log"] = np.log1p(out["Amount"].clip(lower=0))
    return out[FEATURE_COLUMNS]


def make_preprocessor() -> ColumnTransformer:
    """Standardise Hour and Amount_log; V1-V28 are already PCA-scaled, so pass through."""
    return ColumnTransformer(
        [("scale", StandardScaler(), SCALE_COLUMNS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def apply_preprocessor(preprocessor: ColumnTransformer, features: pd.DataFrame) -> pd.DataFrame:
    """Transform and restore the canonical column order."""
    return preprocessor.transform(features)[FEATURE_COLUMNS]


def prepare_data(path: Path = RAW_DATA_PATH, test_size: float = TEST_SIZE,
                 random_state: int = RANDOM_STATE) -> dict:
    """load -> clean -> stratified split -> engineer -> scale (scaler fitted on train only)."""
    raw = load_data(path)
    n_raw = len(raw)
    df = clean_data(raw)

    train_raw, test_raw = train_test_split(
        df, test_size=test_size, stratify=df[TARGET_COLUMN], random_state=random_state
    )
    y_train, y_test = train_raw[TARGET_COLUMN], test_raw[TARGET_COLUMN]

    preprocessor = make_preprocessor()
    preprocessor.fit(engineer_features(train_raw))  # fit on training data ONLY (no leakage)
    X_train = apply_preprocessor(preprocessor, engineer_features(train_raw))
    X_test = apply_preprocessor(preprocessor, engineer_features(test_raw))

    info = {
        "rows_raw": int(n_raw),
        "duplicates_removed": int(n_raw - len(df)),
        "rows_clean": int(len(df)),
        "fraud_count": int(df[TARGET_COLUMN].sum()),
        "fraud_rate": float(df[TARGET_COLUMN].mean()),
        "train_rows": int(len(train_raw)),
        "test_rows": int(len(test_raw)),
    }
    return dict(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
                preprocessor=preprocessor, raw_test=test_raw, info=info)
