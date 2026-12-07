import pandas as pd
import pytest

from driftwatch.data import generate_customers
from driftwatch.drift import detect_feature_drift


FEATURES = [
    "tenure_months", "monthly_charges", "support_tickets", "usage_hours",
    "contract_type", "payment_method",
]


def test_same_distribution_returns_complete_report():
    reference = generate_customers(1200, seed=10)[FEATURES]
    current = generate_customers(1200, seed=11)[FEATURES]
    report = detect_feature_drift(reference, current)
    assert report["total_features_checked"] == 6
    assert all("psi" in result for result in report["features"].values())


def test_shifted_batch_detects_expected_features():
    reference = generate_customers(1500, seed=21)[FEATURES]
    current = generate_customers(1500, seed=22, shifted=True)[FEATURES]
    report = detect_feature_drift(reference, current)
    assert report["status"] == "drift_detected"
    assert {"monthly_charges", "usage_hours", "contract_type"}.issubset(
        set(report["drifted_features"])
    )


def test_missing_feature_raises_clear_error():
    reference = generate_customers(100)[FEATURES]
    current = reference.drop(columns=["usage_hours"])
    with pytest.raises(ValueError, match="missing columns"):
        detect_feature_drift(reference, current)


def test_empty_current_batch_is_rejected():
    reference = generate_customers(100)[FEATURES]
    with pytest.raises(ValueError, match="empty"):
        detect_feature_drift(reference, reference.iloc[0:0])


def test_numeric_and_categorical_tests_are_selected():
    frame = generate_customers(300)[FEATURES]
    report = detect_feature_drift(frame, frame.copy())
    assert report["features"]["monthly_charges"]["test"] == "kolmogorov_smirnov"
    assert report["features"]["contract_type"]["test"] == "chi_square"


def test_numeric_feature_with_too_few_valid_values_is_rejected():
    reference = generate_customers(100)[FEATURES]
    current = reference.copy()
    current["monthly_charges"] = None
    with pytest.raises(ValueError, match="at least two valid values"):
        detect_feature_drift(reference, current)


def test_categorical_feature_with_too_few_valid_values_is_rejected():
    reference = generate_customers(100)[FEATURES]
    current = reference.copy()
    current["contract_type"] = None
    with pytest.raises(ValueError, match="at least two valid values"):
        detect_feature_drift(reference, current)
