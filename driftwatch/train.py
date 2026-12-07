"""Baseline churn model training and reference profiling."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import (ARTIFACTS_DIR, CATEGORICAL_FEATURES, FEATURES,
                     NUMERIC_FEATURES, RANDOM_STATE, TARGET)


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    model = RandomForestClassifier(
        n_estimators=160, max_depth=8, min_samples_leaf=4,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def reference_profile(frame: pd.DataFrame) -> dict:
    profile = {"row_count": int(len(frame)), "features": {}}
    for column in NUMERIC_FEATURES:
        values = frame[column].astype(float)
        profile["features"][column] = {
            "type": "numeric", "mean": round(float(values.mean()), 4),
            "std": round(float(values.std(ddof=0)), 4),
            "min": round(float(values.min()), 4),
            "max": round(float(values.max()), 4),
        }
    for column in CATEGORICAL_FEATURES:
        counts = frame[column].value_counts(normalize=True)
        profile["features"][column] = {
            "type": "categorical",
            "distribution": {str(k): round(float(v), 6) for k, v in counts.items()},
        }
    return profile


def train_baseline(frame: pd.DataFrame, output_dir: Path = ARTIFACTS_DIR) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURES], frame[TARGET], test_size=0.2,
        random_state=RANDOM_STATE, stratify=frame[TARGET],
    )
    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "test_rows": int(len(y_test)),
    }
    joblib.dump(pipeline, output_dir / "baseline_model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output_dir / "reference_profile.json").write_text(
        json.dumps(reference_profile(frame[FEATURES]), indent=2)
    )
    (output_dir / "feature_schema.json").write_text(
        json.dumps({"features": FEATURES, "target": TARGET}, indent=2)
    )
    return metrics
