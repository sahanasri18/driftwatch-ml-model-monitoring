"""Deterministic synthetic customer data generation."""
import numpy as np
import pandas as pd

from .config import RANDOM_STATE


def generate_customers(n_rows: int = 1200, seed: int = RANDOM_STATE,
                       shifted: bool = False) -> pd.DataFrame:
    """Generate synthetic customer records; shifted=True simulates changed inputs."""
    if n_rows < 20:
        raise ValueError("n_rows must be at least 20")

    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n_rows)
    charges = rng.normal(72, 18, n_rows).clip(18, 150)
    tickets = rng.poisson(1.4, n_rows).clip(0, 10)
    usage = rng.normal(34, 11, n_rows).clip(1, 80)
    contracts = rng.choice(["monthly", "annual", "two_year"], n_rows,
                           p=[0.55, 0.30, 0.15])
    payments = rng.choice(["card", "bank_transfer", "wallet"], n_rows,
                          p=[0.50, 0.30, 0.20])

    if shifted:
        charges = (charges + 18).clip(18, 180)
        usage = (usage * 0.72).clip(1, 80)
        contracts = rng.choice(["monthly", "annual", "two_year"], n_rows,
                               p=[0.78, 0.16, 0.06])

    # A transparent synthetic relationship creates a learnable target.
    logit = (
        -1.35
        + 0.035 * (charges - 70)
        - 0.028 * tenure
        + 0.42 * tickets
        - 0.025 * (usage - 30)
        + 0.85 * (contracts == "monthly")
        - 0.55 * (contracts == "two_year")
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    return pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": charges.round(2),
        "support_tickets": tickets,
        "usage_hours": usage.round(2),
        "contract_type": contracts,
        "payment_method": payments,
        "churn": churn,
    })
