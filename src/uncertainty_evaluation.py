import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "reports"
    / "calibration"
    / "uncertainty"
)

INPUT_PATH = OUTPUT_DIR / "uncertainty_predictions.csv"

METHODS = {
    "predictive_entropy": "predictive_entropy",
    "raw_margin_uncertainty": "raw_margin_uncertainty",
    "boundary_uncertainty": "boundary_uncertainty"
}

REJECTION_RATES = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50
]


def load_predictions():
    df = pd.read_csv(INPUT_PATH)

    required = [
        "actual",
        "dataset",
        "sha256",
        "split",
        "predictive_entropy",
        "decision_margin",
        "boundary_uncertainty",
        "calibrated_optimized_prediction"
    ]

    if not set(required).issubset(df.columns):
        raise ValueError("Required columns missing")

    if df[required].isnull().any().any():
        raise ValueError("Missing required values")

    if not df["split"].eq("validation").all():
        raise ValueError("Non-validation samples detected")

    if df["sha256"].duplicated().any():
        raise ValueError("Duplicate samples detected")

    df["is_error"] = (
        df["actual"]
        != df["calibrated_optimized_prediction"]
    ).astype(int)

    df["raw_margin_uncertainty"] = (
        1 - df["decision_margin"]
    )

    if df["is_error"].nunique() != 2:
        raise ValueError("Both correct and incorrect predictions required")

    return df


def evaluate_methods(df):
    results = []

    for method, column in METHODS.items():
        errors = df["is_error"]
        scores = df[column]

        results.append({
            "method": method,
            "samples": len(df),
            "errors": int(errors.sum()),
            "roc_auc": roc_auc_score(errors, scores),
            "average_precision": average_precision_score(
                errors,
                scores
            ),
            "mean_correct_uncertainty": float(
                df.loc[df["is_error"] == 0, column].mean()
            ),
            "mean_incorrect_uncertainty": float(
                df.loc[df["is_error"] == 1, column].mean()
            )
        })

    return pd.DataFrame(results).sort_values(
        ["average_precision", "roc_auc"],
        ascending=False
    ).reset_index(drop=True)


def evaluate_rejection(df):
    results = []

    total_samples = len(df)
    total_errors = int(df["is_error"].sum())

    for method, column in METHODS.items():
        ranked = df.sort_values(
            [column, "sha256"],
            ascending=[False, True]
        ).reset_index(drop=True)

        for rate in REJECTION_RATES:
            rejected_count = int(
                np.floor(total_samples * rate)
            )

            rejected = ranked.iloc[:rejected_count]
            accepted = ranked.iloc[rejected_count:]

            rejected_errors = int(
                rejected["is_error"].sum()
            )

            accepted_errors = int(
                accepted["is_error"].sum()
            )

            coverage = len(accepted) / total_samples

            selective_risk = (
                accepted_errors / len(accepted)
            )

            results.append({
                "method": method,
                "rejection_rate": rate,
                "rejected_images": rejected_count,
                "accepted_images": len(accepted),
                "coverage": coverage,
                "rejected_errors": rejected_errors,
                "remaining_errors": accepted_errors,
                "error_capture_rate": (
                    rejected_errors / total_errors
                ),
                "selective_accuracy": 1 - selective_risk,
                "selective_risk": selective_risk
            })

    return pd.DataFrame(results)


def evaluate_datasets(df):
    results = []

    for dataset, group in df.groupby("dataset"):
        if group["is_error"].nunique() != 2:
            continue

        metrics = evaluate_methods(group)

        metrics.insert(0, "dataset", dataset)

        results.append(metrics)

    return pd.concat(
        results,
        ignore_index=True
    ) if results else pd.DataFrame()


def main():
    df = load_predictions()

    method_results = evaluate_methods(df)

    rejection_results = evaluate_rejection(df)

    dataset_results = evaluate_datasets(df)

    selected_method = method_results.iloc[0]["method"]

    print("=" * 70)
    print("UNCERTAINTY QUALITY EVALUATION")
    print("=" * 70)

    print("Validation Images:", len(df))
    print("Incorrect Predictions:", int(df["is_error"].sum()))
    print("Test Images Used: 0")

    print("\n" + "=" * 70)
    print("UNCERTAINTY METHOD COMPARISON")
    print("=" * 70)

    print(
        method_results.round(6).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("DATASET-WISE UNCERTAINTY QUALITY")
    print("=" * 70)

    print(
        dataset_results.round(6).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("SELECTIVE CLASSIFICATION COMPARISON")
    print("=" * 70)

    display_columns = [
        "method",
        "rejection_rate",
        "coverage",
        "rejected_errors",
        "remaining_errors",
        "error_capture_rate",
        "selective_accuracy"
    ]

    print(
        rejection_results[display_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("SELECTED UNCERTAINTY METHOD")
    print("=" * 70)

    print("Method:", selected_method)

    selected_results = rejection_results[
        rejection_results["method"] == selected_method
    ]

    print(
        selected_results.round(6).to_string(index=False)
    )

    method_results.to_csv(
        OUTPUT_DIR / "uncertainty_method_comparison.csv",
        index=False
    )

    rejection_results.to_csv(
        OUTPUT_DIR / "selective_classification.csv",
        index=False
    )

    dataset_results.to_csv(
        OUTPUT_DIR / "dataset_uncertainty_quality.csv",
        index=False
    )

    summary = {
        "validation_images": len(df),
        "incorrect_predictions": int(df["is_error"].sum()),
        "baseline_accuracy": float(1 - df["is_error"].mean()),
        "baseline_average_precision": float(df["is_error"].mean()),
        "selected_method": selected_method,
        "selection_metric": "average_precision",
        "selected_roc_auc": float(
            method_results.iloc[0]["roc_auc"]
        ),
        "selected_average_precision": float(
            method_results.iloc[0]["average_precision"]
        ),
        "test_subset_used": False
    }

    with open(
        OUTPUT_DIR / "uncertainty_evaluation.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("UNCERTAINTY EVALUATION SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nReports Saved:", OUTPUT_DIR)

    print("\nUNCERTAINTY QUALITY EVALUATION TEST PASSED")


if __name__ == "__main__":
    main()
    