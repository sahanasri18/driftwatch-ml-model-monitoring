# DriftWatch Model and Monitoring Card

## Project purpose

DriftWatch is an educational reference implementation showing how a team can monitor input data after training a machine-learning model. It generates synthetic customer-churn records, trains a baseline classifier, and compares later feature batches with a saved reference dataset.

## Data

- Source: generated synthetic data only.
- Domain: fictional customer subscription and usage patterns.
- Target: binary churn label for the Phase 1 training exercise.
- Monitored inputs: tenure, monthly charges, support tickets, usage hours, contract type and payment method.
- No real customer records or personal data are included.

## Model

- Estimator: scikit-learn Random Forest classifier.
- Preprocessing: numeric and categorical transformations through a pipeline.
- Evaluation: accuracy, precision, recall, F1 and ROC-AUC.
- Reproducibility: fixed random seeds for data generation and model training.

## Monitoring approach

- Numeric inputs: two-sample Kolmogorov–Smirnov test and PSI.
- Categorical inputs: chi-square test and PSI.
- Default alert conditions: p-value below 0.05 or PSI at least 0.20.
- Severity: high when maximum feature PSI is at least 0.25; medium when maximum PSI is at least 0.10 or any drift is detected; otherwise low.

## Intended use

- Demonstrations of data validation and model monitoring.
- Learning and portfolio discussion.
- Testing API and dashboard workflows with synthetic batches.

## Not intended for

- Real credit, insurance, employment, healthcare or customer eligibility decisions.
- Production alerting without validation and threshold calibration.
- Claims about model accuracy based on feature drift alone.

## Known limitations

- Synthetic data does not represent every real customer population.
- A feature distribution shift does not prove model performance has declined.
- Stable feature distributions do not guarantee stable model performance.
- P-values depend on sample size and assumptions of the statistical tests.
- PSI binning and alert thresholds need domain-specific calibration.
- The project does not currently monitor delayed labels, prediction quality, latency, throughput or model retraining.

## Responsible operation

Before adapting this approach to real data, validate data permissions, privacy controls, feature definitions, reference-window selection, alert thresholds and an escalation process. Measure model performance separately when reliable ground-truth labels become available.
