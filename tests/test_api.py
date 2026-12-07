from fastapi.testclient import TestClient

from driftwatch.api import app

client = TestClient(app)


def test_health_endpoint_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_sample_monitoring_endpoint_returns_feature_report():
    response = client.post(
        "/monitor/sample",
        params={"shifted": "true", "rows": 300, "seed": 17},
    )
    assert response.status_code == 200
    report = response.json()
    assert report["status"] == "drift_detected"
    assert report["total_features_checked"] == 6
    assert "monthly_charges" in report["features"]


def test_monitor_endpoint_rejects_missing_features():
    response = client.post(
        "/monitor",
        json={"records": [{"monthly_charges": 70}, {"monthly_charges": 80}]},
    )
    assert response.status_code == 422
    assert "missing columns" in response.json()["detail"]


def test_sample_endpoint_rejects_out_of_range_batch_size():
    response = client.post("/monitor/sample", params={"rows": 10})
    assert response.status_code == 422


def test_latest_report_is_available_after_monitoring():
    run_response = client.post("/monitor/sample", params={"rows": 200, "seed": 23})
    assert run_response.status_code == 200
    report_response = client.get("/reports/latest")
    assert report_response.status_code == 200
    assert report_response.json()["total_features_checked"] == 6


def test_monitor_endpoint_rejects_too_few_records():
    response = client.post("/monitor", json={"records": [{"tenure_months": 12}]})
    assert response.status_code == 422
