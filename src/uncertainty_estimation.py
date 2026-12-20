import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "outputs" / "reports" / "calibration"

PREDICTIONS_PATH = REPORT_DIR / "threshold_validation_predictions.csv"

CONFIG_PATH = REPORT_DIR / "calibrated_threshold.json"

OUTPUT_DIR = REPORT_DIR / "uncertainty"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    df = pd.read_csv(PREDICTIONS_PATH)

    with open(CONFIG_PATH, "r") as file:
        config = json.load(file)

    required_columns = [
        "actual",
        "dataset",
        "sha256",
        "split",
        "platt_probability",
        "calibrated_optimized_prediction"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values in required columns")

    if not df["split"].eq("validation").all():
        raise ValueError("Non-validation samples detected")

    if df["sha256"].duplicated().any():
        raise ValueError("Duplicate samples detected")

    if not df["actual"].isin([0, 1]).all():
        raise ValueError("Invalid actual labels")

    if not df["platt_probability"].between(0, 1).all():
        raise ValueError("Invalid calibrated probabilities")

    if config["calibration_method"].lower() != "platt":
        raise ValueError("Unexpected calibration method")

    if config["test_subset_used"]:
        raise ValueError("Test subset was used during optimization")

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
        raise ValueError("Saved predictions do not match threshold")

    return df, config


def predictive_entropy(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)

    safe = np.clip(probabilities, 1e-12, 1 - 1e-12)

    entropy = -(
        safe * np.log2(safe)
        + (1 - safe) * np.log2(1 - safe)
    )

    entropy = np.where(
        (probabilities == 0) | (probabilities == 1),
        0.0,
        entropy
    )

    return entropy


def decision_margin(probabilities, threshold):
    probabilities = np.asarray(probabilities, dtype=float)

    return np.abs(probabilities - threshold)


def normalized_margin(probabilities, threshold):
    probabilities = np.asarray(probabilities, dtype=float)

    return np.where(
        probabilities < threshold,
        (threshold - probabilities) / threshold,
        (probabilities - threshold) / (1 - threshold)
    )


def calculate_uncertainty(df, threshold):
    df = df.copy()

    probabilities = df["platt_probability"].to_numpy()

    df["predictive_entropy"] = predictive_entropy(
        probabilities
    )

    df["decision_margin"] = decision_margin(
        probabilities,
        threshold
    )

    df["normalized_margin"] = normalized_margin(
        probabilities,
        threshold
    )

    df["boundary_uncertainty"] = (
        1 - df["normalized_margin"]
    )

    df["optimized_correct"] = (
        df["actual"]
        == df["calibrated_optimized_prediction"]
    )

    return df


def validate_uncertainty(df):
    columns = [
        "predictive_entropy",
        "decision_margin",
        "normalized_margin",
        "boundary_uncertainty"
    ]

    for column in columns:
        if not np.isfinite(df[column]).all():
            raise ValueError(f"Non-finite values in {column}")

        if not df[column].between(0, 1).all():
            raise ValueError(f"Invalid range in {column}")

    if not np.allclose(
        predictive_entropy([0, 0.5, 1]),
        [0, 1, 0]
    ):
        raise ValueError("Entropy verification failed")


def print_summary(df, config):
    print("=" * 70)
    print("UNCERTAINTY ESTIMATION")
    print("=" * 70)

    print("Model:", config["model"])
    print("Calibration:", config["calibration_method"].upper())
    print("Decision Threshold:", config["selected_threshold"])
    print("Validation Images:", len(df))
    print("Test Images Used: 0")

    print("\n" + "=" * 70)
    print("UNCERTAINTY STATISTICS")
    print("=" * 70)

    columns = [
        "predictive_entropy",
        "decision_margin",
        "normalized_margin",
        "boundary_uncertainty"
    ]

    print(df[columns].describe().round(6))

    print("\n" + "=" * 70)
    print("CORRECT VS INCORRECT PREDICTIONS")
    print("=" * 70)

    comparison = df.groupby("optimized_correct").agg(
        samples=("actual", "size"),
        mean_entropy=("predictive_entropy", "mean"),
        mean_margin=("decision_margin", "mean"),
        mean_normalized_margin=("normalized_margin", "mean"),
        mean_boundary_uncertainty=("boundary_uncertainty", "mean")
    )

    print(comparison.round(6).to_string())

    print("\n" + "=" * 70)
    print("DATASET-WISE UNCERTAINTY")
    print("=" * 70)

    dataset_summary = df.groupby("dataset").agg(
        samples=("actual", "size"),
        accuracy=("optimized_correct", "mean"),
        mean_entropy=("predictive_entropy", "mean"),
        mean_margin=("decision_margin", "mean"),
        mean_boundary_uncertainty=("boundary_uncertainty", "mean")
    )

    print(dataset_summary.round(6).to_string())

    print("\n" + "=" * 70)
    print("TOP 10 MOST BOUNDARY-UNCERTAIN IMAGES")
    print("=" * 70)

    display_columns = [
        "filename",
        "dataset",
        "actual",
        "platt_probability",
        "predictive_entropy",
        "boundary_uncertainty",
        "optimized_correct"
    ]

    uncertain = df.sort_values(
        "boundary_uncertainty",
        ascending=False
    ).head(10)

    print(
        uncertain[display_columns]
        .round(6)
        .to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR / "correct_incorrect_uncertainty.csv"
    )

    dataset_summary.to_csv(
        OUTPUT_DIR / "dataset_uncertainty.csv"
    )


def main():
    df, config = load_data()

    threshold = float(config["selected_threshold"])

    df = calculate_uncertainty(df, threshold)

    validate_uncertainty(df)

    print_summary(df, config)

    df.to_csv(
        OUTPUT_DIR / "uncertainty_predictions.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("UNCERTAINTY ESTIMATION SUMMARY")
    print("=" * 70)

    print("Images Processed:", len(df))
    print("Correct Predictions:", int(df["optimized_correct"].sum()))
    print("Incorrect Predictions:", int((~df["optimized_correct"]).sum()))
    print("Mean Entropy:", round(df["predictive_entropy"].mean(), 6))
    print("Mean Decision Margin:", round(df["decision_margin"].mean(), 6))
    print("Reports Saved:", OUTPUT_DIR)
    print("Test Subset Used: False")

    print("\nUNCERTAINTY ESTIMATION TEST PASSED")


if __name__ == "__main__":
    main()