"""Input data checks performed before training or monitoring."""
import pandas as pd

from .config import FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET


def validate_dataset(frame: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    required = FEATURES
    missing_columns = sorted(set(required) - set(frame.columns))
    if missing_columns:
        errors.append(f"Missing columns: {', '.join(missing_columns)}")
        return errors

    if frame.empty:
        errors.append("Dataset is empty")
        return errors

    null_counts = frame[required].isna().sum()
    for column, count in null_counts[null_counts > 0].items():
        errors.append(f"{column} contains {int(count)} missing values")

    for column in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            errors.append(f"{column} must be numeric")

    for column in CATEGORICAL_FEATURES:
        if not (pd.api.types.is_object_dtype(frame[column]) or
                isinstance(frame[column].dtype, pd.CategoricalDtype)):
            errors.append(f"{column} must be categorical text")

    if not frame[TARGET].dropna().isin([0, 1]).all():
        errors.append(f"{TARGET} must contain only 0/1 labels")

    return errors
