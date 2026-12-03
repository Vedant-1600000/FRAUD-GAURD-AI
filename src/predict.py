"""Inference helpers used by the Streamlit app."""

import joblib
import pandas as pd

from src import config as cfg
from src.data_preprocessing import apply_preprocessor, engineer_features
from src.risk_scoring import score_transactions


def artifacts_exist() -> bool:
    return cfg.MODEL_PATH.exists() and cfg.PREPROCESSOR_PATH.exists()


def load_artifacts():
    """Return (model, preprocessor). Raises FileNotFoundError if training has not been run."""
    if not artifacts_exist():
        raise FileNotFoundError("Model artifacts not found. Run `python -m src.train` first.")
    return joblib.load(cfg.MODEL_PATH), joblib.load(cfg.PREPROCESSOR_PATH)


def to_model_features(raw_df: pd.DataFrame, preprocessor) -> pd.DataFrame:
    """Raw transactions (Time, V1-V28, Amount) -> scaled model features."""
    return apply_preprocessor(preprocessor, engineer_features(raw_df))


def predict_dataframe(raw_df: pd.DataFrame, model, preprocessor,
                      low_max: int = cfg.LOW_RISK_MAX, medium_max: int = cfg.MEDIUM_RISK_MAX,
                      threshold: float = cfg.DECISION_THRESHOLD) -> pd.DataFrame:
    """Return the input rows with fraud probability, 0-100 risk score, tier and label."""
    feats = to_model_features(raw_df, preprocessor)
    prob = model.predict_proba(feats)[:, 1]
    scored = score_transactions(prob, low_max, medium_max)
    scored["predicted_label"] = (prob >= threshold).astype(int)
    return pd.concat([raw_df.reset_index(drop=True), scored], axis=1)
