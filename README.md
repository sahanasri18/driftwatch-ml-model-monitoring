# DriftWatch — ML Model Monitoring & Drift Detection

DriftWatch is a lightweight end-to-end project for monitoring a customer-churn model after training. Phase 1 establishes a reproducible baseline: synthetic reference data, schema checks, a trained classifier, and saved reference statistics. Later phases will add drift tests, an API, and a dashboard.

## Phase 1 scope
- Generate deterministic synthetic customer data (no private/customer data).
- Validate required columns, types, missing values, and target labels.
- Train a scikit-learn Random Forest baseline.
- Save the model, feature list, and reference feature statistics.
- Run unit tests without a GPU or external services.

## Quick start
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m driftwatch.pipeline
pytest -q
```

Artifacts are written to `artifacts/` (model, metrics, and reference profile). Generated data is written to `data/`.

## Project layout
```text
driftwatch-ml-model-monitoring/
├── driftwatch/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── validation.py
│   ├── train.py
│   └── pipeline.py
├── tests/
├── data/
├── artifacts/
├── docs/
├── requirements.txt
└── README.md
```

## Monitoring concept
The reference dataset represents the data used to establish expected feature behaviour. A future production batch is compared with this reference. A change in input distributions is called **data drift**; it does not automatically prove that model accuracy has fallen. Once labels become available, performance monitoring should be evaluated separately.

## Current status
- [x] Phase 1: baseline model and reference profile
- [ ] Phase 2: statistical drift detection and alert rules
- [ ] Phase 3: FastAPI service and dashboard
- [ ] Phase 4: expanded tests, example reports, and release documentation

## Responsible-use note
All records are synthetically generated for learning and demonstration. The baseline is not intended for real customer decisions.
