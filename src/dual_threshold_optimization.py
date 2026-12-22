import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "outputs" / "reports" / "calibration"

INPUT_PATH = (
    BASE_DIR
    / "uncertainty"
    / "uncertainty_predictions.csv"
)

CONFIG_PATH = BASE_DIR / "calibrated_threshold.json"

OUTPUT_DIR = BASE_DIR / "dual_threshold"

MIN_COVERAGE = 0.90

TARGET_ACCURACY = 0.97


def load_data():
    df = pd.read_csv(INPUT_PATH)

    with open(CONFIG_PATH) as file:
        config = json.load(file)

    required = [
        "actual",
        "dataset",
        "sha256",
        "split",
        "platt_probability",
        "calibrated_optimized_prediction"
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isnull().any().any():
        raise ValueError("Missing required values")

    if not df["split"].eq("validation").all():
        raise ValueError("Non-validation samples detected")

    if df["sha256"].duplicated().any():
        raise ValueError("Duplicate samples detected")

    if not df["actual"].isin([0, 1]).all():
        raise ValueError("Invalid actual labels")

    if not df["platt_probability"].between(0, 1).all():
        raise ValueError("Invalid probabilities")

    if config["test_subset_used"]:
        raise ValueError("Test data used in previous optimization")

    if config["calibration_method"].lower() != "platt":
        raise ValueError("Unexpected calibration method")

    if len(df) != config["validation_images"]:
        raise ValueError("Validation sample count mismatch")

    threshold = float(config["selected_threshold"])

    if not 0 < threshold < 1:
        raise ValueError("Invalid decision threshold")

    expected = (
        df["platt_probability"] >= threshold
    ).astype(int)

    if not np.array_equal(
        expected.to_numpy(),
        df["calibrated_optimized_prediction"].to_numpy()
    ):
        raise ValueError("Baseline predictions mismatch")

    return df, config


def classify(probabilities, lower, upper):
    probabilities = np.asarray(probabilities)

    predictions = np.full(
        len(probabilities),
        -1,
        dtype=int
    )

    predictions[probabilities < lower] = 0

    predictions[probabilities >= upper] = 1

    return predictions


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else None


def calculate_metrics(actual, predictions):
    actual = np.asarray(actual)
    predictions = np.asarray(predictions)

    accepted = predictions != -1
    rejected = ~accepted

    total = len(actual)

    accepted_count = int(accepted.sum())
    rejected_count = int(rejected.sum())

    tp = int(((actual == 1) & (predictions == 1)).sum())
    tn = int(((actual == 0) & (predictions == 0)).sum())
    fp = int(((actual == 0) & (predictions == 1)).sum())
    fn = int(((actual == 1) & (predictions == 0)).sum())

    rejected_real = int(
        ((actual == 0) & rejected).sum()
    )

    rejected_fake = int(
        ((actual == 1) & rejected).sum()
    )

    selective_accuracy = safe_divide(
        tp + tn,
        accepted_count
    )

    return {
        "total_images": total,
        "accepted_images": accepted_count,
        "inconclusive_images": rejected_count,
        "coverage": safe_divide(accepted_count, total),
        "rejection_rate": safe_divide(rejected_count, total),
        "selective_accuracy": selective_accuracy,
        "selective_risk": (
            1 - selective_accuracy
            if selective_accuracy is not None
            else None
        ),
        "overall_correct_rate": safe_divide(tp + tn, total),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "remaining_errors": fp + fn,
        "rejected_real": rejected_real,
        "rejected_fake": rejected_fake,
        "accepted_precision": safe_divide(tp, tp + fp),
        "accepted_recall": safe_divide(tp, tp + fn),
        "accepted_specificity": safe_divide(tn, tn + fp),
        "real_coverage": safe_divide(
            tn + fp,
            tn + fp + rejected_real
        ),
        "fake_coverage": safe_divide(
            tp + fn,
            tp + fn + rejected_fake
        ),
        "overall_fake_detection_rate": safe_divide(
            tp,
            tp + fn + rejected_fake
        )
    }


def generate_candidates(probabilities, threshold):
    unique_probabilities = np.unique(probabilities)

    midpoints = (
        unique_probabilities[:-1]
        + unique_probabilities[1:]
    ) / 2

    candidates = np.unique(
        np.concatenate([
            [0.0, threshold, 1.0],
            unique_probabilities,
            midpoints
        ])
    )

    lower_values = candidates[
        candidates <= threshold
    ]

    upper_values = candidates[
        candidates >= threshold
    ]

    return lower_values, upper_values


def optimize_thresholds(df, threshold):
    actual = df["actual"].to_numpy()

    probabilities = df[
        "platt_probability"
    ].to_numpy()

    lower_values, upper_values = generate_candidates(
        probabilities,
        threshold
    )

    results = []

    for lower in lower_values:
        for upper in upper_values:
            predictions = classify(
                probabilities,
                lower,
                upper
            )

            metrics = calculate_metrics(
                actual,
                predictions
            )

            if metrics["accepted_images"] == 0:
                continue

            results.append({
                "lower_threshold": float(lower),
                "upper_threshold": float(upper),
                "uncertainty_width": float(upper - lower),
                **metrics
            })

    return pd.DataFrame(results)


def rank_configurations(results):
    return results.sort_values(
        [
            "selective_accuracy",
            "coverage",
            "false_negatives",
            "uncertainty_width",
            "lower_threshold",
            "upper_threshold"
        ],
        ascending=[
            False,
            False,
            True,
            True,
            True,
            True
        ]
    )


def select_configuration(results):
    eligible = results[
        results["coverage"] >= MIN_COVERAGE
    ]

    if eligible.empty:
        raise ValueError("Minimum coverage cannot be achieved")

    selected = rank_configurations(
        eligible
    ).iloc[0]

    target_met = bool(
        selected["selective_accuracy"] >= TARGET_ACCURACY
    )

    return selected, target_met


def evaluate_datasets(df, lower, upper):
    results = []

    for dataset, group in df.groupby("dataset"):
        predictions = classify(
            group["platt_probability"].to_numpy(),
            lower,
            upper
        )

        metrics = calculate_metrics(
            group["actual"].to_numpy(),
            predictions
        )

        results.append({
            "dataset": dataset,
            **metrics
        })

    return pd.DataFrame(results)


def compare_coverage(results):
    rows = []

    targets = [
        1.00,
        0.95,
        0.90,
        0.85,
        0.80,
        0.75,
        0.70,
        0.60
    ]

    for target in targets:
        eligible = results[
            results["coverage"] >= target
        ]

        if eligible.empty:
            continue

        selected = rank_configurations(
            eligible
        ).iloc[0]

        rows.append({
            "minimum_coverage": target,
            **selected.to_dict()
        })

    return pd.DataFrame(rows)


def validate_configuration(
    df,
    predictions,
    lower,
    upper,
    threshold
):
    if not 0 <= lower <= threshold <= upper <= 1:
        raise ValueError("Invalid threshold ordering")

    baseline = df[
        "calibrated_optimized_prediction"
    ].to_numpy()

    accepted = predictions != -1

    if not np.array_equal(
        predictions[accepted],
        baseline[accepted]
    ):
        raise ValueError("Accepted predictions changed class")

    metrics = calculate_metrics(
        df["actual"].to_numpy(),
        predictions
    )

    if metrics["coverage"] < MIN_COVERAGE:
        raise ValueError("Coverage constraint violated")

    if (
        metrics["accepted_images"]
        + metrics["inconclusive_images"]
        != len(df)
    ):
        raise ValueError("Sample count mismatch")

    return metrics


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df, config = load_data()

    threshold = float(
        config["selected_threshold"]
    )

    print("=" * 70)
    print("DUAL THRESHOLD OPTIMIZATION")
    print("=" * 70)

    print("Model:", config["model"])
    print("Calibration:", config["calibration_method"].upper())
    print("Decision Threshold:", threshold)
    print("Validation Images:", len(df))
    print("Test Images Used: 0")
    print("Minimum Coverage:", MIN_COVERAGE)
    print("Target Accuracy:", TARGET_ACCURACY)

    print("\nSearching threshold combinations...")

    results = optimize_thresholds(
        df,
        threshold
    )

    selected, target_met = select_configuration(
        results
    )

    lower = float(selected["lower_threshold"])
    upper = float(selected["upper_threshold"])

    probabilities = df[
        "platt_probability"
    ].to_numpy()

    predictions = classify(
        probabilities,
        lower,
        upper
    )

    metrics = validate_configuration(
        df,
        predictions,
        lower,
        upper,
        threshold
    )

    df["dual_threshold_prediction"] = predictions

    df["dual_threshold_label"] = df[
        "dual_threshold_prediction"
    ].map({
        -1: "INCONCLUSIVE",
        0: "REAL",
        1: "FAKE"
    })

    df["accepted"] = (
        df["dual_threshold_prediction"] != -1
    )

    df["baseline_error"] = (
        df["actual"]
        != df["calibrated_optimized_prediction"]
    )

    df["captured_error"] = (
        df["baseline_error"]
        & ~df["accepted"]
    )

    baseline_errors = int(
        df["baseline_error"].sum()
    )

    captured_errors = int(
        df["captured_error"].sum()
    )

    dataset_results = evaluate_datasets(
        df,
        lower,
        upper
    )

    coverage_results = compare_coverage(
        results
    )

    print("\n" + "=" * 70)
    print("SELECTED THRESHOLD CONFIGURATION")
    print("=" * 70)

    print(selected.round(6).to_string())

    print("\nTarget Accuracy Met:", target_met)

    print("\n" + "=" * 70)
    print("COVERAGE PERFORMANCE COMPARISON")
    print("=" * 70)

    coverage_columns = [
        "minimum_coverage",
        "lower_threshold",
        "upper_threshold",
        "coverage",
        "selective_accuracy",
        "inconclusive_images",
        "false_positives",
        "false_negatives"
    ]

    print(
        coverage_results[coverage_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("DATASET-WISE PERFORMANCE")
    print("=" * 70)

    dataset_columns = [
        "dataset",
        "total_images",
        "coverage",
        "selective_accuracy",
        "inconclusive_images",
        "false_positives",
        "false_negatives",
        "overall_fake_detection_rate"
    ]

    print(
        dataset_results[dataset_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("ERROR CAPTURE ANALYSIS")
    print("=" * 70)

    print("Baseline Errors:", baseline_errors)
    print("Captured Errors:", captured_errors)
    print("Remaining Errors:", metrics["remaining_errors"])

    print(
        "Error Capture Rate:",
        safe_divide(captured_errors, baseline_errors)
    )

    results.to_csv(
        OUTPUT_DIR / "dual_threshold_sweep.csv",
        index=False
    )

    coverage_results.to_csv(
        OUTPUT_DIR / "coverage_comparison.csv",
        index=False
    )

    dataset_results.to_csv(
        OUTPUT_DIR / "dataset_dual_threshold_metrics.csv",
        index=False
    )

    df.to_csv(
        OUTPUT_DIR / "dual_threshold_predictions.csv",
        index=False
    )

    df.loc[~df["accepted"]].to_csv(
        OUTPUT_DIR / "inconclusive_predictions.csv",
        index=False
    )

    summary = {
        "model": config["model"],
        "calibration_method": config["calibration_method"],
        "decision_threshold": threshold,
        "lower_threshold": lower,
        "upper_threshold": upper,
        "minimum_coverage": MIN_COVERAGE,
        "target_accuracy": TARGET_ACCURACY,
        "target_accuracy_met": target_met,
        "threshold_combinations_tested": len(results),
        "validation_images": len(df),
        "baseline_errors": baseline_errors,
        "captured_errors": captured_errors,
        "error_capture_rate": safe_divide(
            captured_errors,
            baseline_errors
        ),
        "test_subset_used": False,
        "metrics": metrics
    }

    with open(
        OUTPUT_DIR / "dual_threshold_config.json",
        "w"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("DUAL THRESHOLD OPTIMIZATION SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nReports Saved:", OUTPUT_DIR)

    print("\nDUAL THRESHOLD OPTIMIZATION TEST PASSED")


if __name__ == "__main__":
    main()