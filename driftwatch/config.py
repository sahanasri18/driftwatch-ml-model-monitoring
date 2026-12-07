"""Shared paths and schema for the DriftWatch baseline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
RANDOM_STATE = 42
TARGET = "churn"
FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "usage_hours",
    "contract_type",
    "payment_method",
]
NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "support_tickets", "usage_hours"
]
CATEGORICAL_FEATURES = ["contract_type", "payment_method"]
