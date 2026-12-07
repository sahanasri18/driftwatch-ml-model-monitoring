"""FastAPI service for DriftWatch monitoring reports."""
from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import ARTIFACTS_DIR, DATA_DIR, FEATURES
from .data import generate_customers
from .drift import detect_feature_drift, save_drift_report

app = FastAPI(
    title="DriftWatch API",
    description="Monitor incoming feature batches for statistical drift.",
    version="1.0.0",
)


class BatchRequest(BaseModel):
    """A batch represented as a list of feature records."""

    records: list[dict[str, Any]] = Field(min_length=2)


def _reference_frame() -> pd.DataFrame:
    """Load the saved reference dataset or create a reproducible demo baseline."""
    path = DATA_DIR / "reference_customers.csv"
    if path.exists():
        reference = pd.read_csv(path)
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        reference = generate_customers()
        reference.to_csv(path, index=False)
    missing = sorted(set(FEATURES) - set(reference.columns))
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Reference dataset is missing columns: {', '.join(missing)}",
        )
    return reference[FEATURES]


def _run_monitoring(current: pd.DataFrame) -> dict[str, Any]:
    missing = sorted(set(FEATURES) - set(current.columns))
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Current batch is missing columns: {', '.join(missing)}",
        )
    try:
        report = detect_feature_drift(_reference_frame(), current[FEATURES])
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    save_drift_report(report, ARTIFACTS_DIR / "latest_drift_report.json")
    return report


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return service health."""
    return {"status": "ok", "service": "driftwatch-api"}


@app.post("/monitor", tags=["monitoring"])
def monitor_batch(request: BatchRequest) -> dict[str, Any]:
    """Compare a caller-provided batch of feature records with reference data."""
    current = pd.DataFrame(request.records)
    return _run_monitoring(current)


@app.post("/monitor/sample", tags=["monitoring"])
def monitor_sample(
    shifted: bool = True,
    rows: int = 1200,
    seed: int = 99,
) -> dict[str, Any]:
    """Run a reproducible synthetic batch for a quick dashboard demonstration."""
    if rows < 20 or rows > 10000:
        raise HTTPException(status_code=422, detail="rows must be between 20 and 10000")
    current = generate_customers(n_rows=rows, seed=seed, shifted=shifted)
    return _run_monitoring(current[FEATURES])


@app.get("/reports/latest", tags=["reports"])
def latest_report() -> dict[str, Any]:
    """Return the most recently saved drift report."""
    path = ARTIFACTS_DIR / "latest_drift_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No report found. Run a monitoring check first.")
    import json

    return json.loads(path.read_text(encoding="utf-8"))
