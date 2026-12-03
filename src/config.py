"""Central configuration for FraudGuard AI."""

from pathlib import Path

# ---- Paths ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "creditcard.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---- Saved artifacts ----
MODEL_PATH = MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
METADATA_PATH = REPORTS_DIR / "metadata.json"
METRICS_PATH = REPORTS_DIR / "metrics_comparison.csv"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"
SAMPLE_TRANSACTIONS_PATH = REPORTS_DIR / "sample_transactions.csv"
SHAP_IMPORTANCE_PATH = REPORTS_DIR / "shap_importance.csv"

# ---- Dataset schema ----
TARGET_COLUMN = "Class"
V_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time"] + V_COLUMNS + ["Amount"]       # what a user supplies
FEATURE_COLUMNS = V_COLUMNS + ["Hour", "Amount_log"]  # what the model sees
SCALE_COLUMNS = ["Hour", "Amount_log"]                # columns we standardise

# ---- Reproducibility ----
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---- Imbalance handling ----
# SMOTE raises the fraud class to this fraction of the legitimate class (training data only).
SMOTE_RATIO = 0.1

# ---- Classification threshold for the hard Fraud / Legitimate label ----
DECISION_THRESHOLD = 0.5

# ---- Risk scoring (configurable; must be validated before real-world use) ----
LOW_RISK_MAX = 30      # 0-30   -> Low
MEDIUM_RISK_MAX = 70   # 31-70  -> Medium, 71-100 -> High
