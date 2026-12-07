"""Statistical feature-drift checks for numeric and categorical inputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _population_stability_index(reference: np.ndarray, current: np.ndarray) -> float:
    """Calculate PSI using shared bins and smoothing to avoid log(0)."""
    epsilon = 1e-6
    ref_pct = np.clip(np.asarray(reference, dtype=float), epsilon, None)
    cur_pct = np.clip(np.asarray(current, dtype=float), epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _numeric_result(reference: pd.Series, current: pd.Series) -> dict[str, Any]:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("Numeric drift checks need at least two valid values per dataset")

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    if len(edges) < 2:
        edges = np.array([ref[0] - 0.5, ref[0] + 0.5])
    else:
        edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    psi = _population_stability_index(ref_counts / len(ref), cur_counts / len(cur))
    ks_stat, p_value = ks_2samp(ref, cur)

    return {
        "type": "numeric",
        "reference_count": int(len(ref)),
        "current_count": int(len(cur)),
        "reference_mean": round(float(np.mean(ref)), 4),
        "current_mean": round(float(np.mean(cur)), 4),
        "psi": round(psi, 6),
        "test": "kolmogorov_smirnov",
        "test_statistic": round(float(ks_stat), 6),
        "p_value": round(float(p_value), 8),
        "drift_detected": bool(p_value < 0.05 or psi >= 0.20),
    }


def _categorical_result(reference: pd.Series, current: pd.Series) -> dict[str, Any]:
    ref = reference.dropna().astype(str)
    cur = current.dropna().astype(str)
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("Categorical drift checks need at least two valid values per dataset")

    categories = sorted(set(ref.unique()) | set(cur.unique()))
    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy()
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy()
    ref_share, cur_share = ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum()
    psi = _population_stability_index(ref_share, cur_share)

    contingency = np.vstack([ref_counts, cur_counts])
    if contingency.shape[1] < 2:
        statistic, p_value = 0.0, 1.0
    else:
        statistic, p_value, _, _ = chi2_contingency(contingency)

    return {
        "type": "categorical",
        "reference_count": int(len(ref)),
        "current_count": int(len(cur)),
        "reference_distribution": {
            category: round(float(share), 6)
            for category, share in zip(categories, ref_share)
        },
        "current_distribution": {
            category: round(float(share), 6)
            for category, share in zip(categories, cur_share)
        },
        "psi": round(psi, 6),
        "test": "chi_square",
        "test_statistic": round(float(statistic), 6),
        "p_value": round(float(p_value), 8),
        "drift_detected": bool(p_value < 0.05 or psi >= 0.20),
    }


def detect_feature_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, Any]:
    """Compare feature distributions and return per-feature and overall status."""
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    for label, frame in (("reference", reference), ("current", current)):
        missing = sorted(set(required) - set(frame.columns))
        if missing:
            raise ValueError(f"{label} dataset is missing columns: {', '.join(missing)}")
        if frame.empty:
            raise ValueError(f"{label} dataset is empty")

    feature_results: dict[str, dict[str, Any]] = {}
    for feature in NUMERIC_FEATURES:
        feature_results[feature] = _numeric_result(reference[feature], current[feature])
    for feature in CATEGORICAL_FEATURES:
        feature_results[feature] = _categorical_result(reference[feature], current[feature])

    drifted = [name for name, result in feature_results.items() if result["drift_detected"]]
    max_psi = max(result["psi"] for result in feature_results.values())
    severity = "high" if max_psi >= 0.25 else (
        "medium" if max_psi >= 0.10 or drifted else "low"
    )

    return {
        "status": "drift_detected" if drifted else "no_drift",
        "severity": severity,
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "drifted_features": drifted,
        "drifted_feature_count": len(drifted),
        "total_features_checked": len(feature_results),
        "features": feature_results,
        "thresholds": {
            "significance_level": 0.05,
            "psi_drift_threshold": 0.20,
            "psi_medium_severity": 0.10,
            "psi_high_severity": 0.25,
        },
        "interpretation": (
            "Input distributions changed. This is a monitoring signal, not proof "
            "that model accuracy has decreased."
            if drifted else
            "No feature crossed the configured drift thresholds in this batch."
        ),
    }


def save_drift_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
