"""Run the complete Phase 1 baseline workflow."""
import json

from .config import ARTIFACTS_DIR, DATA_DIR
from .data import generate_customers
from .train import train_baseline
from .validation import validate_dataset


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    reference = generate_customers()
    errors = validate_dataset(reference)
    if errors:
        raise ValueError("Dataset validation failed: " + "; ".join(errors))

    reference.to_csv(DATA_DIR / "reference_customers.csv", index=False)
    metrics = train_baseline(reference)
    summary = {
        "status": "success",
        "rows": int(len(reference)),
        "features": int(reference.shape[1] - 1),
        "metrics": metrics,
        "artifacts_dir": str(ARTIFACTS_DIR),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
