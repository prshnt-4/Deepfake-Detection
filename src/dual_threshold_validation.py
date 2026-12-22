import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "outputs" / "reports" / "calibration"

REPORT_DIR = BASE_DIR / "dual_threshold"

CONFIG_PATH = REPORT_DIR / "dual_threshold_config.json"

PREDICTIONS_PATH = REPORT_DIR / "dual_threshold_predictions.csv"

SWEEP_PATH = REPORT_DIR / "dual_threshold_sweep.csv"

SOURCE_PATH = (
    BASE_DIR
    / "uncertainty"
    / "uncertainty_predictions.csv"
)


def load_artifacts():
    with open(CONFIG_PATH) as file:
        config = json.load(file)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    sweep = pd.read_csv(SWEEP_PATH)

    source = pd.read_csv(SOURCE_PATH)

    return config, predictions, sweep, source


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classify_probability(probability, lower, upper):
    if not np.isfinite(probability):
        raise ValueError("Non-finite probability")

    if not 0 <= probability <= 1:
        raise ValueError("Probability outside valid range")

    if probability < lower:
        return 0

    if probability >= upper:
        return 1

    return -1


def validate_thresholds(config):
    lower = config["lower_threshold"]
    upper = config["upper_threshold"]
    threshold = config["decision_threshold"]

    require(
        0 <= lower <= threshold <= upper <= 1,
        "Invalid threshold ordering"
    )

    require(
        config["calibration_method"] == "platt",
        "Invalid calibration method"
    )

    require(
        config["test_subset_used"] is False,
        "Test subset usage detected"
    )

    print("Threshold Configuration: PASSED")


def validate_boundary_behavior(config):
    lower = config["lower_threshold"]
    upper = config["upper_threshold"]

    cases = [
        (0.0, 0 if lower > 0 else -1),
        (np.nextafter(lower, -np.inf), 0),
        (lower, -1),
        ((lower + upper) / 2, -1),
        (np.nextafter(upper, -np.inf), -1),
        (upper, 1),
        (np.nextafter(upper, np.inf), 1),
        (1.0, 1)
    ]

    require(
        lower < upper,
        "Non-empty rejection interval required"
    )

    results = []

    for probability, expected in cases:
        if not 0 <= probability <= 1:
            continue

        prediction = classify_probability(
            probability,
            lower,
            upper
        )

        require(
            prediction == expected,
            f"Boundary test failed at {probability}"
        )

        results.append({
            "probability": probability,
            "expected": expected,
            "prediction": prediction,
            "passed": True
        })

    print("Boundary Behavior: PASSED")

    return pd.DataFrame(results)


def validate_source_data(predictions, source, config):
    require(
        len(predictions) == len(source),
        "Source sample count mismatch"
    )

    require(
        len(predictions) == config["validation_images"],
        "Configuration sample count mismatch"
    )

    require(
        predictions["split"].eq("validation").all(),
        "Non-validation samples detected"
    )

    require(
        source["split"].eq("validation").all(),
        "Invalid source split"
    )

    require(
        not predictions["sha256"].duplicated().any(),
        "Duplicate prediction samples"
    )

    require(
        not source["sha256"].duplicated().any(),
        "Duplicate source samples"
    )

    columns = [
        "sha256",
        "actual",
        "dataset",
        "platt_probability",
        "calibrated_optimized_prediction"
    ]

    saved = predictions[columns].sort_values(
        "sha256"
    ).reset_index(drop=True)

    original = source[columns].sort_values(
        "sha256"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        saved,
        original,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12
    )

    print("Source Data Integrity: PASSED")


def validate_predictions(df, config):
    lower = config["lower_threshold"]
    upper = config["upper_threshold"]

    probabilities = df["platt_probability"].to_numpy()

    reconstructed = np.array([
        classify_probability(probability, lower, upper)
        for probability in probabilities
    ])

    saved = df["dual_threshold_prediction"].to_numpy()

    require(
        np.array_equal(reconstructed, saved),
        "Reconstructed predictions mismatch"
    )

    labels = pd.Series(reconstructed).map({
        -1: "INCONCLUSIVE",
        0: "REAL",
        1: "FAKE"
    })

    require(
        np.array_equal(
            labels.to_numpy(),
            df["dual_threshold_label"].to_numpy()
        ),
        "Prediction label mismatch"
    )

    accepted = reconstructed != -1

    baseline = df[
        "calibrated_optimized_prediction"
    ].to_numpy()

    require(
        np.array_equal(
            reconstructed[accepted],
            baseline[accepted]
        ),
        "Accepted predictions changed class"
    )

    print("Prediction Reconstruction: PASSED")

    return reconstructed


def reconstruct_metrics(actual, predictions):
    accepted = predictions != -1

    tp = int(((actual == 1) & (predictions == 1)).sum())
    tn = int(((actual == 0) & (predictions == 0)).sum())
    fp = int(((actual == 0) & (predictions == 1)).sum())
    fn = int(((actual == 1) & (predictions == 0)).sum())

    accepted_count = int(accepted.sum())

    total = len(actual)

    return {
        "total_images": total,
        "accepted_images": accepted_count,
        "inconclusive_images": total - accepted_count,
        "coverage": accepted_count / total,
        "selective_accuracy": (tp + tn) / accepted_count,
        "selective_risk": (fp + fn) / accepted_count,
        "overall_correct_rate": (tp + tn) / total,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "remaining_errors": fp + fn
    }


def validate_metrics(df, predictions, config):
    actual = df["actual"].to_numpy()

    reconstructed = reconstruct_metrics(
        actual,
        predictions
    )

    saved = config["metrics"]

    results = []

    for metric, value in reconstructed.items():
        passed = bool(
            np.isclose(
                value,
                saved[metric],
                rtol=1e-12,
                atol=1e-12
            )
        )

        require(
            passed,
            f"Metric mismatch: {metric}"
        )

        results.append({
            "metric": metric,
            "saved_value": saved[metric],
            "reconstructed_value": value,
            "passed": passed
        })

    require(
        reconstructed["coverage"] >= config["minimum_coverage"],
        "Minimum coverage violated"
    )

    target_met = (
        reconstructed["selective_accuracy"]
        >= config["target_accuracy"]
    )

    require(
        target_met == config["target_accuracy_met"],
        "Target accuracy status mismatch"
    )

    baseline_errors = int(
        (
            actual
            != df["calibrated_optimized_prediction"].to_numpy()
        ).sum()
    )

    captured_errors = int(
        (
            (actual != df["calibrated_optimized_prediction"].to_numpy())
            & (predictions == -1)
        ).sum()
    )

    require(
        baseline_errors == config["baseline_errors"],
        "Baseline error count mismatch"
    )

    require(
        captured_errors == config["captured_errors"],
        "Captured error count mismatch"
    )

    require(
        baseline_errors
        == captured_errors + reconstructed["remaining_errors"],
        "Error accounting mismatch"
    )

    print("Metric Reconstruction: PASSED")
    print("Error Accounting: PASSED")

    return pd.DataFrame(results)


def validate_optimization(sweep, config):
    require(
        len(sweep) == config["threshold_combinations_tested"],
        "Threshold combination count mismatch"
    )

    eligible = sweep[
        sweep["coverage"] >= config["minimum_coverage"]
    ]

    require(
        not eligible.empty,
        "No eligible threshold configurations"
    )

    best_accuracy = eligible[
        "selective_accuracy"
    ].max()

    require(
        np.isclose(
            best_accuracy,
            config["metrics"]["selective_accuracy"],
            rtol=1e-12,
            atol=1e-12
        ),
        "Selected configuration is not optimal"
    )

    best_accuracy_rows = eligible[
        np.isclose(
            eligible["selective_accuracy"],
            best_accuracy,
            rtol=1e-12,
            atol=1e-12
        )
    ]

    require(
        np.isclose(
            best_accuracy_rows["coverage"].max(),
            config["metrics"]["coverage"],
            rtol=1e-12,
            atol=1e-12
        ),
        "Coverage tie-breaker failed"
    )

    print("Optimization Verification: PASSED")


def main():
    config, df, sweep, source = load_artifacts()

    print("=" * 70)
    print("DUAL THRESHOLD CONFIGURATION VALIDATION")
    print("=" * 70)

    print("Model:", config["model"])
    print("Validation Images:", len(df))
    print("Test Images Used: 0")

    print("\n" + "=" * 70)
    print("VALIDATION CHECKS")
    print("=" * 70)

    validate_thresholds(config)

    boundary_results = validate_boundary_behavior(config)

    validate_source_data(df, source, config)

    predictions = validate_predictions(df, config)

    metric_results = validate_metrics(
        df,
        predictions,
        config
    )

    validate_optimization(sweep, config)

    print("\n" + "=" * 70)
    print("BOUNDARY TEST RESULTS")
    print("=" * 70)

    print(
        boundary_results.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("METRIC VERIFICATION")
    print("=" * 70)

    print(
        metric_results.round(8).to_string(index=False)
    )

    boundary_results.to_csv(
        REPORT_DIR / "boundary_validation.csv",
        index=False
    )

    metric_results.to_csv(
        REPORT_DIR / "metric_validation.csv",
        index=False
    )

    summary = {
        "configuration_valid": True,
        "source_data_integrity": True,
        "boundary_tests_passed": len(boundary_results),
        "metrics_verified": len(metric_results),
        "predictions_reconstructed": len(df),
        "optimization_verified": True,
        "coverage_target_met": True,
        "accuracy_target_met": config["target_accuracy_met"],
        "test_subset_used": False
    }

    with open(
        REPORT_DIR / "configuration_validation.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nDUAL THRESHOLD CONFIGURATION VALIDATION PASSED")


if __name__ == "__main__":
    main()