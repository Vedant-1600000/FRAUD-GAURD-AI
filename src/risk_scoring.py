"""Convert fraud probability into a 0-100 risk score and a Low/Medium/High tier.

The thresholds are configurable and MUST be validated on real, representative data
before any real-world use. Models trained with resampling (e.g. SMOTE) output
probabilities that are not calibrated to real-world fraud rates.
"""

import numpy as np
import pandas as pd

from src.config import LOW_RISK_MAX, MEDIUM_RISK_MAX


def probability_to_score(prob):
    """Map probability in [0, 1] to an integer score in [0, 100]."""
    return np.clip(np.round(np.asarray(prob, dtype=float) * 100), 0, 100).astype(int)


def score_to_tier(score, low_max: int = LOW_RISK_MAX, medium_max: int = MEDIUM_RISK_MAX):
    """score <= low_max -> Low, <= medium_max -> Medium, otherwise High."""
    if not 0 <= low_max < medium_max <= 100:
        raise ValueError("Require 0 <= low_max < medium_max <= 100")
    score = np.asarray(score)
    return np.where(score <= low_max, "Low", np.where(score <= medium_max, "Medium", "High"))


def score_transactions(prob, low_max: int = LOW_RISK_MAX, medium_max: int = MEDIUM_RISK_MAX) -> pd.DataFrame:
    score = probability_to_score(prob)
    return pd.DataFrame({
        "fraud_probability": np.asarray(prob, dtype=float),
        "risk_score": score,
        "risk_tier": score_to_tier(score, low_max, medium_max),
    })
