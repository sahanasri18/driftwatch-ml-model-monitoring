import pandas as pd
import pytest

from driftwatch.data import generate_customers
from driftwatch.train import reference_profile
from driftwatch.validation import validate_dataset


def test_generator_is_reproducible():
    pd.testing.assert_frame_equal(generate_customers(100), generate_customers(100))


def test_generator_rejects_tiny_dataset():
    with pytest.raises(ValueError):
        generate_customers(10)


def test_generated_dataset_passes_validation():
    assert validate_dataset(generate_customers(100)) == []


def test_validation_finds_missing_column():
    frame = generate_customers(100).drop(columns=["usage_hours"])
    assert any("Missing columns" in error for error in validate_dataset(frame))


def test_validation_finds_null_values():
    frame = generate_customers(100)
    frame.loc[0, "monthly_charges"] = None
    assert any("missing values" in error for error in validate_dataset(frame))


def test_reference_profile_contains_all_features():
    frame = generate_customers(100)
    profile = reference_profile(frame.drop(columns=["churn"]))
    assert profile["row_count"] == 100
    assert set(profile["features"]) == {
        "tenure_months", "monthly_charges", "support_tickets",
        "usage_hours", "contract_type", "payment_method"
    }
