# Phase 1 Architecture

```text
Synthetic data generator
        |
        v
Schema and quality validation
        |
        v
Train / test split
        |
        v
Preprocessing + Random Forest pipeline
        |
        +----> Evaluation metrics
        |
        +----> Serialized baseline model
        |
        +----> Reference feature profile
```

## Design decisions
- **Synthetic data:** repeatable and safe to publish; no real customer information.
- **Fixed random seed:** makes experiments reproducible.
- **Scikit-learn Pipeline:** keeps preprocessing and model inference together.
- **One-hot encoding:** supports categorical features and ignores unseen categories at inference.
- **Reference profile:** records numeric summary statistics and categorical proportions for Phase 2 comparisons.
- **Separate data and target:** feature schema is persisted to make later monitoring checks explicit.

## Important distinction
Feature drift is a change in the input distribution. It can be a warning signal, but it does not by itself establish model performance degradation. Performance needs ground-truth labels and separate evaluation.
