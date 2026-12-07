# Phase 3 — API and Monitoring Dashboard

Phase 3 exposes DriftWatch through a small HTTP API and a Streamlit dashboard.

## Start the service

Install project dependencies, then run these commands in two terminals:

```bash
uvicorn driftwatch.api:app --reload
streamlit run driftwatch/dashboard.py
```

Open the dashboard at the local URL printed by Streamlit. The API documentation is available at `http://127.0.0.1:8000/docs`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check service health |
| POST | `/monitor/sample` | Run a generated reference or shifted batch |
| POST | `/monitor` | Evaluate caller-provided feature records |
| GET | `/reports/latest` | Retrieve the latest saved report |

The sample endpoint accepts `shifted`, `rows`, and `seed` query parameters. Batch size is limited to 20–10,000 records.

## Dashboard

The dashboard displays:
- Overall drift status and severity
- Number of drifted features and current batch size
- Feature-level PSI and statistical test p-values
- A PSI bar chart and the complete JSON report

Set `DRIFTWATCH_API_URL` if the API is hosted somewhere other than `http://127.0.0.1:8000`.

## Notes

The API creates a deterministic synthetic reference dataset if the Phase 1 pipeline has not generated one yet. Monitoring reports are saved to `artifacts/latest_drift_report.json`. This demo does not retrain the model or claim that feature drift proves model performance has fallen.
