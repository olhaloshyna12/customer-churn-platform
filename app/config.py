"""Shared constants used by training, analysis, and the dashboard.

Keeping the contract-type encoding here means training and inference
always agree on what each integer means - previously the dashboard
hardcoded a mapping that only matched the model by coincidence (it
depended on scikit-learn's LabelEncoder sorting alphabetically).
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "customer_churn.csv"
MODEL_PATH = ROOT_DIR / "models" / "churn_model.pkl"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"
FEATURE_IMPORTANCE_PATH = ROOT_DIR / "models" / "feature_importance.csv"

CONTRACT_TYPES = ["Month-to-Month", "One Year", "Two Year"]
CONTRACT_MAPPING = {name: idx for idx, name in enumerate(CONTRACT_TYPES)}

FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "contract_type",
]

TARGET_COLUMN = "churn"
