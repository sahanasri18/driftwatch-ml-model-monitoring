# Phase 1 and Phase 2 Completion Checklist

## Phase 1 — Baseline
- [x] Deterministic synthetic customer dataset
- [x] Data schema and quality validation
- [x] Train/test split with stratification
- [x] Preprocessing and Random Forest baseline
- [x] Accuracy, precision, recall, F1 and ROC-AUC metrics
- [x] Serialized model and feature schema
- [x] Numeric and categorical reference profile
- [x] Unit tests for generator, validation and profile

## Phase 2 — Drift monitoring
- [x] Numeric drift checks with Kolmogorov–Smirnov test
- [x] Categorical drift checks with chi-square test
- [x] PSI score for all monitored features
- [x] Drift thresholds and severity levels
- [x] CLI batch comparison and JSON report
- [x] Unit tests for drift detection and invalid inputs
