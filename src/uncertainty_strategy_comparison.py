import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "outputs" / "reports" / "calibration"

DUAL_DIR = BASE_DIR / "dual_threshold"

ENTROPY_DIR = BASE_DIR / "entropy_threshold"

OUTPUT_DIR = BASE_DIR / "strategy_comparison"

MIN_COVERAGE = 0.90

TARGET_ACCURACY = 0.97


def load_json(path):
    with open(path) as file:
        return json.load(file)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_artifacts():
    dual_config = load_json(
        DUAL_DIR / "dual_threshold_config.json"
    )

    entropy_config = load_json(
        ENTROPY_DIR / "entropy_threshold_config.json"
    )

    dual_df = pd.read_csv(
        DUAL_DIR / "dual_threshold_predictions.csv"
    )

    entropy_df = pd.read_csv(
        ENTROPY_DIR / "entropy_threshold_predictions.csv"
    )

    return dual_config, entropy_config, dual_df, entropy_df


def validate_artifacts(
    dual_config,
    entropy_config,
    dual_df,
    entropy_df
):
    for config in [dual_config, entropy_config]:
        require(
            config["test_subset_used"] is False,
            "Test subset usage detected"
        )

    for key in [
        "model",
        "calibration_method",
        "decision_threshold",
        "validation_images",
        "baseline_errors"
    ]:
        require(
            dual_config[key] == entropy_config[key],
            f"Configuration mismatch: {key}"
        )

    require(
        len(dual_df) == len(entropy_df),
        "Prediction count mismatch"
    )

    require(
        len(dual_df) == dual_config["validation_images"],
        "Validation count mismatch"
    )

    for df in [dual_df, entropy_df]:
        require(
            df["split"].eq("validation").all(),
            "Non-validation samples detected"
        )

        require(
            not df["sha256"].duplicated().any(),
            "Duplicate samples detected"
        )

        require(
            df["actual"].isin([0, 1]).all(),
            "Invalid actual labels"
        )

    columns = [
        "sha256",
        "dataset",
        "actual",
        "platt_probability",
        "calibrated_optimized_prediction"
    ]

    left = dual_df[columns].sort_values(
        "sha256"
    ).reset_index(drop=True)

    right = entropy_df[columns].sort_values(
        "sha256"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        left,
        right,
        check_exact=False,
        atol=1e-12,
        rtol=1e-12
    )

    print("Artifact Compatibility: PASSED")


def merge_predictions(dual_df, entropy_df):
    columns = [
        "sha256",
        "entropy_threshold_prediction"
    ]

    merged = dual_df.merge(
        entropy_df[columns],
        on="sha256",
        how="inner",
        validate="one_to_one"
    )

    require(
        len(merged) == len(dual_df),
        "Merged prediction count mismatch"
    )

    return merged


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else None


def calculate_metrics(actual, predictions, baseline):
    actual = np.asarray(actual)

    predictions = np.asarray(predictions)

    baseline = np.asarray(baseline)

    require(
        np.isin(predictions, [-1, 0, 1]).all(),
        "Invalid predictions"
    )

    accepted = predictions != -1

    rejected = ~accepted

    require(
        np.array_equal(
            predictions[accepted],
            baseline[accepted]
        ),
        "Accepted predictions changed class"
    )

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

    baseline_errors = int(
        (actual != baseline).sum()
    )

    captured_errors = int(
        ((actual != baseline) & rejected).sum()
    )

    accuracy = safe_divide(
        tp + tn,
        accepted_count
    )

    require(
        baseline_errors == captured_errors + fp + fn,
        "Error accounting mismatch"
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
        "baseline_errors": baseline_errors,
        "captured_errors": captured_errors,
        "error_capture_rate": safe_divide(
            captured_errors,
            baseline_errors
        ),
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


def compare_strategies(df):
    actual = df["actual"].to_numpy()

    baseline = df[
        "calibrated_optimized_prediction"
    ].to_numpy()

    strategies = {
        "binary": baseline,
        "dual_threshold": df[
            "dual_threshold_prediction"
        ].to_numpy(),
        "fixed_entropy": df[
            "entropy_threshold_prediction"
        ].to_numpy()
    }

    rows = []

    for name, predictions in strategies.items():
        metrics = calculate_metrics(
            actual,
            predictions,
            baseline
        )

        coverage_met = (
            metrics["coverage"] >= MIN_COVERAGE
        )

        accuracy_met = (
            metrics["selective_accuracy"] >= TARGET_ACCURACY
        )

        rows.append({
            "strategy": name,
            "single_image_compatible": True,
            "coverage_target_met": coverage_met,
            "accuracy_target_met": accuracy_met,
            "all_targets_met": coverage_met and accuracy_met,
            **metrics
        })

    return pd.DataFrame(rows)


def verify_saved_metrics(
    comparison,
    dual_config,
    entropy_config
):
    configs = {
        "dual_threshold": dual_config,
        "fixed_entropy": entropy_config
    }

    for strategy, config in configs.items():
        row = comparison.loc[
            comparison["strategy"] == strategy
        ].iloc[0]

        for metric, expected in config["metrics"].items():
            if expected is None:
                require(
                    pd.isna(row[metric]),
                    f"Metric mismatch: {strategy}, {metric}"
                )
            else:
                require(
                    np.isclose(
                        row[metric],
                        expected,
                        atol=1e-12,
                        rtol=1e-12
                    ),
                    f"Metric mismatch: {strategy}, {metric}"
                )

    print("Saved Metrics Verification: PASSED")


def compare_datasets(df):
    rows = []

    for dataset, group in df.groupby("dataset"):
        results = compare_strategies(group)

        results.insert(0, "dataset", dataset)

        rows.append(results)

    return pd.concat(
        rows,
        ignore_index=True
    )


def compare_disagreements(df):
    dual = df["dual_threshold_prediction"]

    entropy = df["entropy_threshold_prediction"]

    disagreements = df.loc[
        dual != entropy
    ].copy()

    labels = {
        -1: "INCONCLUSIVE",
        0: "REAL",
        1: "FAKE"
    }

    disagreements["dual_label"] = disagreements[
        "dual_threshold_prediction"
    ].map(labels)

    disagreements["entropy_label"] = disagreements[
        "entropy_threshold_prediction"
    ].map(labels)

    disagreements["dual_correct"] = (
        disagreements["actual"]
        == disagreements["dual_threshold_prediction"]
    )

    disagreements["entropy_correct"] = (
        disagreements["actual"]
        == disagreements["entropy_threshold_prediction"]
    )

    return disagreements


def select_strategy(comparison):
    eligible = comparison[
        comparison["single_image_compatible"]
        & comparison["coverage_target_met"]
    ]

    require(
        not eligible.empty,
        "No strategy satisfies coverage requirement"
    )

    qualified = eligible[
        eligible["accuracy_target_met"]
    ]

    if not qualified.empty:
        eligible = qualified

    ranked = eligible.sort_values(
        [
            "selective_accuracy",
            "false_negatives",
            "coverage",
            "strategy"
        ],
        ascending=[
            False,
            True,
            False,
            True
        ]
    )

    return ranked.iloc[0]


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        dual_config,
        entropy_config,
        dual_df,
        entropy_df
    ) = load_artifacts()

    print("=" * 70)
    print("UNCERTAINTY STRATEGY COMPARISON")
    print("=" * 70)

    validate_artifacts(
        dual_config,
        entropy_config,
        dual_df,
        entropy_df
    )

    df = merge_predictions(
        dual_df,
        entropy_df
    )

    comparison = compare_strategies(df)

    verify_saved_metrics(
        comparison,
        dual_config,
        entropy_config
    )

    dataset_results = compare_datasets(df)

    disagreements = compare_disagreements(df)

    selected = select_strategy(comparison)

    print("\n" + "=" * 70)
    print("OVERALL STRATEGY COMPARISON")
    print("=" * 70)

    columns = [
        "strategy",
        "coverage",
        "selective_accuracy",
        "selective_risk",
        "inconclusive_images",
        "remaining_errors",
        "error_capture_rate",
        "overall_fake_detection_rate",
        "all_targets_met"
    ]

    print(
        comparison[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("DATASET-WISE STRATEGY COMPARISON")
    print("=" * 70)

    columns = [
        "dataset",
        "strategy",
        "coverage",
        "selective_accuracy",
        "false_positives",
        "false_negatives",
        "overall_fake_detection_rate"
    ]

    print(
        dataset_results[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("STRATEGY DISAGREEMENT ANALYSIS")
    print("=" * 70)

    print("Disagreement Samples:", len(disagreements))

    print(
        "Agreement Rate:",
        1 - len(disagreements) / len(df)
    )

    print("\n" + "=" * 70)
    print("SELECTED STRATEGY")
    print("=" * 70)

    print(selected.to_string())

    comparison.to_csv(
        OUTPUT_DIR / "overall_strategy_comparison.csv",
        index=False
    )

    dataset_results.to_csv(
        OUTPUT_DIR / "dataset_strategy_comparison.csv",
        index=False
    )

    disagreements.to_csv(
        OUTPUT_DIR / "strategy_disagreements.csv",
        index=False
    )

    df.to_csv(
        OUTPUT_DIR / "combined_strategy_predictions.csv",
        index=False
    )

    summary = {
        "model": entropy_config["model"],
        "calibration_method": entropy_config["calibration_method"],
        "selected_strategy": str(selected["strategy"]),
        "selection_status": "provisional_validation_selection",
        "minimum_coverage": MIN_COVERAGE,
        "target_accuracy": TARGET_ACCURACY,
        "all_targets_met": bool(selected["all_targets_met"]),
        "coverage": float(selected["coverage"]),
        "selective_accuracy": float(
            selected["selective_accuracy"]
        ),
        "selective_risk": float(selected["selective_risk"]),
        "remaining_errors": int(selected["remaining_errors"]),
        "validation_images": len(df),
        "disagreement_samples": len(disagreements),
        "test_subset_used": False
    }

    with open(
        OUTPUT_DIR / "strategy_selection.json",
        "w"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("STRATEGY SELECTION SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nReports Saved:", OUTPUT_DIR)

    print("\nUNCERTAINTY STRATEGY COMPARISON PASSED")


if __name__ == "__main__":
    main()