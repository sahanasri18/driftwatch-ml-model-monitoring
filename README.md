# DriftWatch — ML Model Monitoring & Drift Detection

DriftWatch is a lightweight end-to-end project for monitoring a customer-churn model after training. It establishes a reproducible model baseline, compares incoming data with reference data, and reports feature-level drift signals through a CLI, REST API, and dashboard.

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

### Phase 3 — API and dashboard
- FastAPI endpoints for health checks, batch monitoring and report retrieval.
- Streamlit dashboard with drift status, severity, PSI scores, p-values and feature chart.
- Synthetic shifted-batch demo for repeatable monitoring.
- API tests using FastAPI TestClient.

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

The detailed report is written to `artifacts/drift_report.json`.

## Run the API and dashboard

Start the API and dashboard in separate terminals:

~~~bash
uvicorn driftwatch.api:app --reload
streamlit run driftwatch/dashboard.py
~~~

Open the dashboard using the local URL printed by Streamlit. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service health |
| POST | `/monitor/sample` | Run a synthetic monitoring batch |
| POST | `/monitor` | Evaluate submitted feature records |
| GET | `/reports/latest` | Retrieve the latest report |

See [Phase 3 API and dashboard guide](docs/phase-3-api-dashboard.md).

## Project layout

~~~text
driftwatch-ml-model-monitoring/
├── driftwatch/
│   ├── api.py
│   ├── dashboard.py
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

- [Phase 1 architecture](docs/architecture.md)
- [Phase 2 drift detection](docs/drift-detection.md)
- [Phase 3 API and dashboard architecture](docs/phase-3-architecture.svg)

## Current status

- [x] Phase 1: baseline model and reference profile
- [x] Phase 2: statistical drift detection and JSON alert report
- [x] Phase 3: FastAPI service and Streamlit monitoring dashboard
- [ ] Phase 4: expanded tests, example outputs and release documentation

## Responsible-use note

All records are synthetically generated for learning and demonstration. A detected input shift is not proof that model accuracy has decreased. Model performance must be evaluated separately when ground-truth labels become available. The baseline is not intended for real customer decisions.
