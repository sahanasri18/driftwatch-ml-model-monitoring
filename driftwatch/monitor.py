"""Command-line entry point for comparing a current batch with reference data."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .config import ARTIFACTS_DIR, DATA_DIR, FEATURES
from .drift import detect_feature_drift, save_drift_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare a current customer batch with the DriftWatch reference data."
    )
    parser.add_argument("--reference", type=Path,
                        default=DATA_DIR / "reference_customers.csv")
    parser.add_argument("--current", type=Path, required=True,
                        help="Path to the incoming/current batch CSV.")
    parser.add_argument("--output", type=Path,
                        default=ARTIFACTS_DIR / "drift_report.json")
    args = parser.parse_args()

    reference = pd.read_csv(args.reference)
    current = pd.read_csv(args.current)
    report = detect_feature_drift(reference[FEATURES], current[FEATURES])
    save_drift_report(report, args.output)
    print(json.dumps({
        "status": report["status"],
        "severity": report["severity"],
        "drifted_features": report["drifted_features"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
