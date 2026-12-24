import json
import numpy as np
import pandas as pd

from pathlib import Path

from inference_config import InferenceConfig
from probability_calibrator import ProbabilityCalibrator
from uncertainty_decision import UncertaintyDecisionEngine


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = (
    ROOT
    / "outputs"
    / "reports"
    / "calibration"
)

SOURCE_PATH = (
    REPORT_DIR
    / "entropy_threshold"
    / "entropy_threshold_predictions.csv"
)

OUTPUT_DIR = (
    REPORT_DIR
    / "runtime_reproduction"
)

TOLERANCE = 1e-12


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def load_validation_data(config):

    require(
        SOURCE_PATH.is_file(),
        f"Missing validation predictions: {SOURCE_PATH}"
    )

    data = pd.read_csv(
        SOURCE_PATH,
    )

    required_columns = {
        "sha256",
        "dataset",
        "split",
        "actual",
        "fake_score",
        "platt_probability",
        "predictive_entropy",
        "calibrated_optimized_prediction",
        "entropy_threshold_prediction"
    }

    missing = required_columns - set(data.columns)

    require(
        not missing,
        f"Missing columns: {missing}"
    )

    require(
        len(data) == config.data["validation"]["images"],
        "Validation sample count mismatch"
    )

    require(
        data["split"].eq("validation").all(),
        "Non-validation samples detected"
    )

    require(
        data["sha256"].notna().all(),
        "Missing sample identifiers"
    )

    require(
        not data["sha256"].duplicated().any(),
        "Duplicate validation samples detected"
    )

    require(
        data["actual"].isin([0, 1]).all(),
        "Invalid ground truth labels"
    )

    require(
        data["entropy_threshold_prediction"]
        .isin([-1, 0, 1]).all(),
        "Invalid saved predictions"
    )

    for column in [
        "fake_score",
        "platt_probability",
        "predictive_entropy"
    ]:

        values = data[column].to_numpy(
            dtype=np.float64
        )

        require(
            np.isfinite(values).all(),
            f"Non-finite values in {column}"
        )

        require(
            np.all(
                (values >= 0)
                & (values <= 1)
            ),
            f"Invalid values in {column}"
        )

    return data


def reproduce_predictions(
    data,
    calibrator,
    engine
):

    data = data.copy()

    raw = data["fake_score"].to_numpy(
        dtype=np.float64
    )

    calibrated = calibrator.calibrate_batch(
        raw
    )

    entropy = engine.calculate_entropy_batch(
        calibrated
    )

    binary = engine.binary_prediction_batch(
        calibrated
    )

    predictions = engine.predict_batch(
        calibrated
    )

    data["runtime_calibrated_probability"] = calibrated

    data["runtime_predictive_entropy"] = entropy

    data["runtime_binary_prediction"] = binary

    data["runtime_prediction"] = predictions

    data["runtime_prediction_label"] = (
        data["runtime_prediction"].map(
            engine.labels
        )
    )

    data["calibration_absolute_error"] = np.abs(
        calibrated
        - data["platt_probability"].to_numpy()
    )

    data["entropy_absolute_error"] = np.abs(
        entropy
        - data["predictive_entropy"].to_numpy()
    )

    data["binary_prediction_match"] = (
        data["runtime_binary_prediction"]
        == data["calibrated_optimized_prediction"]
    )

    data["final_prediction_match"] = (
        data["runtime_prediction"]
        == data["entropy_threshold_prediction"]
    )

    data["runtime_accepted"] = (
        data["runtime_prediction"] != -1
    )

    data["runtime_correct"] = (
        data["runtime_accepted"]
        & (
            data["runtime_prediction"]
            == data["actual"]
        )
    )

    return data


def calculate_metrics(data):

    actual = data["actual"].to_numpy()

    predicted = data["runtime_prediction"].to_numpy()

    binary = data["runtime_binary_prediction"].to_numpy()

    accepted = predicted != -1

    correct = accepted & (predicted == actual)

    baseline_errors = binary != actual

    captured_errors = baseline_errors & ~accepted

    tp = int(np.sum(
        (actual == 1) & (predicted == 1)
    ))

    tn = int(np.sum(
        (actual == 0) & (predicted == 0)
    ))

    fp = int(np.sum(
        (actual == 0) & (predicted == 1)
    ))

    fn = int(np.sum(
        (actual == 1) & (predicted == 0)
    ))

    total = len(data)

    accepted_count = int(accepted.sum())

    correct_count = int(correct.sum())

    baseline_error_count = int(
        baseline_errors.sum()
    )

    captured_error_count = int(
        captured_errors.sum()
    )

    selective_accuracy = (
        correct_count / accepted_count
        if accepted_count
        else 0.0
    )

    return {
        "total_images": total,
        "accepted_images": accepted_count,
        "inconclusive_images": total - accepted_count,
        "correct_accepted_predictions": correct_count,
        "remaining_errors": fp + fn,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "coverage": accepted_count / total,
        "selective_accuracy": selective_accuracy,
        "selective_risk": 1 - selective_accuracy,
        "overall_correct_rate": correct_count / total,
        "overall_fake_detection_rate": (
            tp / int(np.sum(actual == 1))
            if np.any(actual == 1)
            else 0.0
        ),
        "baseline_errors": baseline_error_count,
        "captured_errors": captured_error_count,
        "error_capture_rate": (
            captured_error_count / baseline_error_count
            if baseline_error_count
            else 0.0
        )
    }


def compare_metrics(metrics, config):

    saved = config.data["validation"]

    rows = []

    keys = [
        "accepted_images",
        "inconclusive_images",
        "remaining_errors",
        "coverage",
        "selective_accuracy",
        "selective_risk",
        "overall_correct_rate",
        "overall_fake_detection_rate",
        "error_capture_rate"
    ]

    for key in keys:

        expected = saved[key]

        actual = metrics[key]

        difference = abs(
            actual - expected
        )

        rows.append({
            "metric": key,
            "expected": expected,
            "runtime": actual,
            "absolute_difference": difference,
            "match": bool(
                np.isclose(
                    actual,
                    expected,
                    atol=TOLERANCE,
                    rtol=0
                )
            )
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 70)
    print("VALIDATION PREDICTION REPRODUCTION")
    print("=" * 70)

    config = InferenceConfig()

    calibrator = ProbabilityCalibrator(
        config
    )

    engine = UncertaintyDecisionEngine(
        config
    )

    print("Runtime Initialization: PASSED")

    data = load_validation_data(
        config
    )

    print("Validation Data Integrity: PASSED")
    print("Validation Images:", len(data))
    print("Test Images Used: 0")

    data = reproduce_predictions(
        data,
        calibrator,
        engine
    )

    max_calibration_error = float(
        data["calibration_absolute_error"].max()
    )

    max_entropy_error = float(
        data["entropy_absolute_error"].max()
    )

    binary_matches = int(
        data["binary_prediction_match"].sum()
    )

    final_matches = int(
        data["final_prediction_match"].sum()
    )

    mismatches = data.loc[
        ~data["binary_prediction_match"]
        | ~data["final_prediction_match"]
        | (
            data["calibration_absolute_error"]
            > TOLERANCE
        )
        | (
            data["entropy_absolute_error"]
            > TOLERANCE
        )
    ].copy()

    metrics = calculate_metrics(
        data
    )

    metric_comparison = compare_metrics(
        metrics,
        config
    )

    dataset_rows = []

    for dataset, group in data.groupby(
        "dataset"
    ):

        result = calculate_metrics(
            group
        )

        result["dataset"] = dataset

        dataset_rows.append(
            result
        )

    dataset_metrics = pd.DataFrame(
        dataset_rows
    )

    passed = bool(
        max_calibration_error <= TOLERANCE
        and max_entropy_error <= TOLERANCE
        and binary_matches == len(data)
        and final_matches == len(data)
        and metric_comparison["match"].all()
    )

    summary = {
        "model": config.model_name,
        "strategy": config.strategy,
        "configuration_version": (
            config.configuration_version
        ),
        "validation_images": len(data),
        "test_images_used": 0,
        "numerical_tolerance": TOLERANCE,
        "max_calibration_absolute_error": (
            max_calibration_error
        ),
        "max_entropy_absolute_error": (
            max_entropy_error
        ),
        "binary_prediction_matches": binary_matches,
        "final_prediction_matches": final_matches,
        "final_prediction_agreement": (
            final_matches / len(data)
        ),
        "mismatch_samples": len(mismatches),
        "metrics_verified": int(
            metric_comparison["match"].sum()
        ),
        "metrics_total": len(metric_comparison),
        "reproduction_passed": passed,
        "production_validated": False,
        "metrics": metrics
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        OUTPUT_DIR / "runtime_predictions.csv",
        index=False
    )

    mismatches.to_csv(
        OUTPUT_DIR / "prediction_mismatches.csv",
        index=False
    )

    metric_comparison.to_csv(
        OUTPUT_DIR / "metric_comparison.csv",
        index=False
    )

    dataset_metrics.to_csv(
        OUTPUT_DIR / "dataset_runtime_metrics.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "reproduction_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("NUMERICAL REPRODUCTION")
    print("=" * 70)

    print(
        "Maximum Calibration Error:",
        max_calibration_error
    )

    print(
        "Maximum Entropy Error:",
        max_entropy_error
    )

    print(
        "Binary Prediction Matches:",
        f"{binary_matches}/{len(data)}"
    )

    print(
        "Final Prediction Matches:",
        f"{final_matches}/{len(data)}"
    )

    print(
        "Mismatch Samples:",
        len(mismatches)
    )

    print("\n" + "=" * 70)
    print("METRIC REPRODUCTION")
    print("=" * 70)

    print(
        metric_comparison.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("DATASET-WISE REPRODUCTION")
    print("=" * 70)

    print(
        dataset_metrics[
            [
                "dataset",
                "total_images",
                "coverage",
                "selective_accuracy",
                "false_positives",
                "false_negatives",
                "inconclusive_images"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("REPRODUCTION SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nReports Saved:", OUTPUT_DIR)

    require(
        passed,
        "Validation prediction reproduction failed"
    )

    print(
        "\nVALIDATION PREDICTION REPRODUCTION PASSED"
    )


if __name__ == "__main__":

    main()
