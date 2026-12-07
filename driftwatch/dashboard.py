"""Streamlit dashboard for the DriftWatch API."""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("DRIFTWATCH_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="DriftWatch Monitor", page_icon="📡", layout="wide")
st.title("DriftWatch")
st.caption("ML model input monitoring · Statistical feature drift")

with st.sidebar:
    st.subheader("Monitoring controls")
    shifted = st.toggle("Simulate a shifted batch", value=True)
    rows = st.slider("Batch size", min_value=100, max_value=5000, value=1200, step=100)
    run_check = st.button("Run monitoring check", type="primary", use_container_width=True)
    st.caption(f"API: {API_URL}")

if run_check:
    try:
        response = requests.post(
            f"{API_URL}/monitor/sample",
            params={"shifted": str(shifted).lower(), "rows": rows},
            timeout=30,
        )
        response.raise_for_status()
        st.session_state["drift_report"] = response.json()
    except requests.RequestException as exc:
        st.error(f"Could not reach the DriftWatch API: {exc}")

report = st.session_state.get("drift_report")
if report is None:
    try:
        response = requests.get(f"{API_URL}/reports/latest", timeout=5)
        if response.ok:
            report = response.json()
            st.session_state["drift_report"] = report
    except requests.RequestException:
        pass

if report is None:
    st.info("Start the API, then select **Run monitoring check** to generate the first report.")
    st.code("uvicorn driftwatch.api:app --reload\nstreamlit run driftwatch/dashboard.py")
else:
    status = report["status"].replace("_", " ").title()
    severity = report["severity"].title()
    first, second, third, fourth = st.columns(4)
    first.metric("Drift status", status)
    second.metric("Severity", severity)
    third.metric("Drifted features", report["drifted_feature_count"])
    fourth.metric("Rows monitored", report["current_rows"])

    if report["status"] == "drift_detected":
        st.warning(report["interpretation"])
    else:
        st.success(report["interpretation"])

    st.subheader("Feature-level results")
    feature_rows = []
    for name, result in report["features"].items():
        feature_rows.append({
            "Feature": name,
            "Type": result["type"].title(),
            "PSI": result["psi"],
            "Statistical test": result["test"].replace("_", " ").title(),
            "P-value": result["p_value"],
            "Drift detected": result["drift_detected"],
        })
    results = pd.DataFrame(feature_rows).sort_values("PSI", ascending=False)
    st.dataframe(
        results.style.format({"PSI": "{:.4f}", "P-value": "{:.6f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Population Stability Index")
    st.bar_chart(results.set_index("Feature")[["PSI"]], use_container_width=True)
    st.caption("PSI ≥ 0.20 is flagged as drift. Statistical significance is evaluated at p < 0.05.")

    with st.expander("View full JSON report"):
        st.json(report)
