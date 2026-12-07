# Phase 2 — Statistical Drift Detection

DriftWatch compares an incoming batch with the reference feature distributions established during model training.

## Tests used

| Feature type | Test | Additional score |
|---|---|---|
| Numeric | Two-sample Kolmogorov–Smirnov test | Population Stability Index (PSI) |
| Categorical | Chi-square test of independence | Population Stability Index (PSI) |

The KS test checks whether two numeric samples may come from different distributions. The chi-square test checks whether category proportions differ between reference and current batches. PSI measures the size of distribution movement.

## Alert rules

- Statistical significance: p-value below 0.05.
- PSI drift threshold: 0.20.
- Severity uses the maximum feature PSI: below 0.10 is low; 0.10–0.249999 is medium; 0.25 or higher is high.
- A statistically significant feature is also marked as drifted even if its PSI is below 0.20.

These are starting thresholds, not universal laws. They should be calibrated against historical batches, sample sizes, and the cost of false alerts.

## Run it

First create the Phase 1 reference data:

~~~bash
python -m driftwatch.pipeline
~~~

Create a sample shifted batch:

~~~bash
python -c "from driftwatch.data import generate_customers; generate_customers(1200, seed=99, shifted=True).to_csv('data/current_batch.csv', index=False)"
~~~

Compare the batch:

~~~bash
python -m driftwatch.monitor --current data/current_batch.csv
~~~

The JSON report is saved to artifacts/drift_report.json. Use --reference and --output to supply alternate paths.

## Reading the result

- status: drift_detected or no_drift.
- severity: low, medium, or high.
- drifted_features: features that crossed at least one configured rule.
- features: per-feature sample sizes, test statistic, p-value, PSI and distribution summaries.

## Important limitation

Drift is not the same as model failure. A shifted input distribution can be harmless, and model performance can fall without a large measured feature shift. Performance monitoring requires ground-truth labels once they become available. Statistical p-values are also affected by batch size, so thresholds should be reviewed before production use.
