# DriftWatch — ML Model Monitoring & Drift Detection

DriftWatch is a lightweight end-to-end project for monitoring a customer-churn model after training. It establishes a reproducible model baseline, compares incoming data with reference data, and reports feature-level drift signals.

## Features delivered

### Phase 1 — ML baseline
- Deterministic synthetic customer data (no private/customer data).
- Schema checks for required columns, types, missing values, and target labels.
- Scikit-learn Random Forest baseline with preprocessing.
- Accuracy, precision, recall, F1 and ROC-AUC evaluation.
- Saved model, feature schema and reference feature statistics.

### Phase 2 — Drift detection
- Kolmogorov–Smirnov test for numeric features.
- Chi-square test for categorical features.
- Population Stability Index (PSI) for every monitored feature.
- Configurable significance and PSI thresholds.
- Overall status, severity and feature-level JSON report.
- CLI to compare a current CSV batch with the Phase 1 reference data.

## Quick start

Python 3.10+ is recommended.

~~~bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m driftwatch.pipeline
pytest -q
~~~

## Run a drift check

Generate a shifted sample batch and compare it with the saved reference:

~~~bash
python -c "from driftwatch.data import generate_customers; generate_customers(1200, seed=99, shifted=True).to_csv('data/current_batch.csv', index=False)"
python -m driftwatch.monitor --current data/current_batch.csv
~~~

The detailed report is written to artifacts/drift_report.json.

## Project layout

~~~text
driftwatch-ml-model-monitoring/
├── driftwatch/
│   ├── config.py
│   ├── data.py
│   ├── validation.py
│   ├── train.py
│   ├── pipeline.py
│   ├── drift.py
│   └── monitor.py
├── tests/
├── docs/
├── data/          # generated locally
├── artifacts/     # generated locally
└── requirements.txt
~~~

## Architecture

See [Phase 1 architecture](docs/architecture.md) and [Phase 2 drift detection](docs/drift-detection.md).

## Current status

- [x] Phase 1: baseline model and reference profile
- [x] Phase 2: statistical drift detection and JSON alert report
- [ ] Phase 3: FastAPI service and monitoring dashboard
- [ ] Phase 4: expanded tests, example outputs and release documentation

## Responsible-use note

All records are synthetically generated for learning and demonstration. A detected input shift is not proof that model accuracy has decreased. Model performance must be evaluated separately when ground-truth labels become available. The baseline is not intended for real customer decisions.
