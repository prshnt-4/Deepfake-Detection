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

OUTPUT_DIR = BASE_DIR / "entropy_threshold"

MIN_COVERAGE = 0.90

TARGET_ACCURACY = 0.97


def calculate_entropy(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)

    entropy = np.zeros_like(probabilities)

    mask = (probabilities > 0) & (probabilities < 1)

    p = probabilities[mask]

    entropy[mask] = (
        -p * np.log2(p)
        - (1 - p) * np.log2(1 - p)
    )

    return entropy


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
        "predictive_entropy",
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
        raise ValueError("Invalid labels")

    if not df["platt_probability"].between(0, 1).all():
        raise ValueError("Invalid probabilities")

    if config["test_subset_used"]:
        raise ValueError("Test subset usage detected")

    if len(df) != config["validation_images"]:
        raise ValueError("Validation sample count mismatch")

    threshold = float(config["selected_threshold"])

    probabilities = df["platt_probability"].to_numpy()

    entropy = calculate_entropy(probabilities)

    if not np.allclose(
        entropy,
        df["predictive_entropy"].to_numpy(),
        atol=1e-8,
        rtol=1e-8
    ):
        raise ValueError("Entropy reconstruction mismatch")

    baseline = (probabilities >= threshold).astype(int)

    if not np.array_equal(
        baseline,
        df["calibrated_optimized_prediction"].to_numpy()
    ):
        raise ValueError("Baseline prediction mismatch")

    df["reconstructed_entropy"] = entropy

    return df, config


def classify(probabilities, decision_threshold, entropy_threshold):
    probabilities = np.asarray(probabilities)

    entropy = calculate_entropy(probabilities)

    predictions = (
        probabilities >= decision_threshold
    ).astype(int)

    predictions[entropy > entropy_threshold] = -1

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

    accuracy = safe_divide(
        tp + tn,
        accepted_count
    )

    return {
        "total_images": total,
        "accepted_images": accepted_count,
        "inconclusive_images": rejected_count,
        "coverage": safe_divide(accepted_count, total),
        "rejection_rate": safe_divide(rejected_count, total),
        "selective_accuracy": accuracy,
        "selective_risk": (
            1 - accuracy
            if accuracy is not None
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


def generate_candidates(entropy):
    values = np.unique(entropy)

    midpoints = (
        values[:-1] + values[1:]
    ) / 2

    return np.unique(
        np.concatenate([
            [0.0, 1.0],
            values,
            midpoints
        ])
    )


def optimize_threshold(df, decision_threshold):
    actual = df["actual"].to_numpy()

    probabilities = df["platt_probability"].to_numpy()

    entropy = df["reconstructed_entropy"].to_numpy()

    candidates = generate_candidates(entropy)

    baseline = df[
        "calibrated_optimized_prediction"
    ].to_numpy()

    baseline_errors = int(
        (actual != baseline).sum()
    )

    rows = []

    for threshold in candidates:
        predictions = classify(
            probabilities,
            decision_threshold,
            threshold
        )

        metrics = calculate_metrics(
            actual,
            predictions
        )

        if metrics["accepted_images"] == 0:
            continue

        captured_errors = int(
            (
                (actual != baseline)
                & (predictions == -1)
            ).sum()
        )

        rows.append({
            "entropy_threshold": float(threshold),
            "captured_errors": captured_errors,
            "error_capture_rate": safe_divide(
                captured_errors,
                baseline_errors
            ),
            **metrics
        })

    return pd.DataFrame(rows)


def rank_configurations(results):
    return results.sort_values(
        [
            "selective_accuracy",
            "coverage",
            "false_negatives",
            "entropy_threshold"
        ],
        ascending=[
            False,
            False,
            True,
            False
        ]
    )


def select_configuration(results):
    eligible = results[
        results["coverage"] >= MIN_COVERAGE
    ]

    if eligible.empty:
        raise ValueError("Minimum coverage cannot be achieved")

    return rank_configurations(
        eligible
    ).iloc[0]


def compare_coverage(results):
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

    rows = []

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


def evaluate_datasets(
    df,
    decision_threshold,
    entropy_threshold
):
    rows = []

    for dataset, group in df.groupby("dataset"):
        predictions = classify(
            group["platt_probability"].to_numpy(),
            decision_threshold,
            entropy_threshold
        )

        metrics = calculate_metrics(
            group["actual"].to_numpy(),
            predictions
        )

        rows.append({
            "dataset": dataset,
            **metrics
        })

    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df, config = load_data()

    decision_threshold = float(
        config["selected_threshold"]
    )

    print("=" * 70)
    print("FIXED ENTROPY THRESHOLD OPTIMIZATION")
    print("=" * 70)

    print("Model:", config["model"])
    print("Calibration:", config["calibration_method"])
    print("Decision Threshold:", decision_threshold)
    print("Validation Images:", len(df))
    print("Test Images Used: 0")
    print("Minimum Coverage:", MIN_COVERAGE)
    print("Target Accuracy:", TARGET_ACCURACY)

    results = optimize_threshold(
        df,
        decision_threshold
    )

    selected = select_configuration(results)

    entropy_threshold = float(
        selected["entropy_threshold"]
    )

    predictions = classify(
        df["platt_probability"].to_numpy(),
        decision_threshold,
        entropy_threshold
    )

    metrics = calculate_metrics(
        df["actual"].to_numpy(),
        predictions
    )

    baseline = df[
        "calibrated_optimized_prediction"
    ].to_numpy()

    accepted = predictions != -1

    if not np.array_equal(
        predictions[accepted],
        baseline[accepted]
    ):
        raise ValueError("Accepted predictions changed class")

    if metrics["coverage"] < MIN_COVERAGE:
        raise ValueError("Coverage constraint violated")

    df["entropy_threshold_prediction"] = predictions

    df["entropy_threshold_label"] = df[
        "entropy_threshold_prediction"
    ].map({
        -1: "INCONCLUSIVE",
        0: "REAL",
        1: "FAKE"
    })

    df["accepted"] = accepted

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

    target_met = bool(
        metrics["selective_accuracy"]
        >= TARGET_ACCURACY
    )

    coverage_results = compare_coverage(results)

    dataset_results = evaluate_datasets(
        df,
        decision_threshold,
        entropy_threshold
    )

    print("\n" + "=" * 70)
    print("SELECTED ENTROPY CONFIGURATION")
    print("=" * 70)

    print(selected.round(6).to_string())

    print("\nTarget Accuracy Met:", target_met)

    print("\n" + "=" * 70)
    print("COVERAGE PERFORMANCE COMPARISON")
    print("=" * 70)

    columns = [
        "minimum_coverage",
        "entropy_threshold",
        "coverage",
        "selective_accuracy",
        "inconclusive_images",
        "remaining_errors",
        "error_capture_rate"
    ]

    print(
        coverage_results[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("DATASET-WISE PERFORMANCE")
    print("=" * 70)

    columns = [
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
        dataset_results[columns]
        .round(6)
        .to_string(index=False)
    )

    summary = {
        "model": config["model"],
        "calibration_method": config["calibration_method"],
        "uncertainty_method": "predictive_entropy",
        "entropy_log_base": 2,
        "decision_threshold": decision_threshold,
        "entropy_threshold": entropy_threshold,
        "minimum_coverage": MIN_COVERAGE,
        "target_accuracy": TARGET_ACCURACY,
        "target_accuracy_met": target_met,
        "thresholds_tested": len(results),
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

    results.to_csv(
        OUTPUT_DIR / "entropy_threshold_sweep.csv",
        index=False
    )

    coverage_results.to_csv(
        OUTPUT_DIR / "coverage_comparison.csv",
        index=False
    )

    dataset_results.to_csv(
        OUTPUT_DIR / "dataset_entropy_metrics.csv",
        index=False
    )

    df.to_csv(
        OUTPUT_DIR / "entropy_threshold_predictions.csv",
        index=False
    )

    df.loc[~df["accepted"]].to_csv(
        OUTPUT_DIR / "inconclusive_predictions.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "entropy_threshold_config.json",
        "w"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("ENTROPY THRESHOLD OPTIMIZATION SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nReports Saved:", OUTPUT_DIR)

    print("\nFIXED ENTROPY THRESHOLD OPTIMIZATION PASSED")


if __name__ == "__main__":
    main()