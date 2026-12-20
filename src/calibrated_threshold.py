from pathlib import Path

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports" / "calibration"

VISUAL_DIR = REPORT_DIR / "calibrated_threshold_visualizations"

MODEL_DIR = BASE_DIR / "models" / "calibration"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "community_forensics"

RAW_THRESHOLD = 0.26

DEFAULT_THRESHOLD = 0.50

predictions = pd.read_csv(
    REPORT_DIR / "calibrated_validation_predictions.csv"
)

with open(
    REPORT_DIR / "probability_calibration.json"
) as file:

    calibration_report = json.load(file)

method = calibration_report["selected_method"]

assert method in [
    "platt",
    "isotonic",
    "uncalibrated"
]

assert len(predictions) == 180

assert predictions["model"].eq(MODEL).all()

assert predictions["split"].eq("validation").all()

assert predictions["sha256"].is_unique

assert predictions["actual"].isin([0, 1]).all()

assert predictions["actual"].value_counts().to_dict() == {
    0: 90,
    1: 90
}

y_true = predictions["actual"].to_numpy()

raw_scores = predictions["uncalibrated_probability"].to_numpy()

calibrated_scores = predictions[
    f"{method}_probability"
].to_numpy()

for scores in [raw_scores, calibrated_scores]:

    assert np.isfinite(scores).all()

    assert ((scores >= 0) & (scores <= 1)).all()


def evaluate_threshold(actual, scores, threshold):

    predicted = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(actual, predicted)
        ),
        "precision": float(
            precision_score(
                actual,
                predicted,
                zero_division=0
            )
        ),
        "recall": float(recall),
        "f1_score": float(
            f1_score(
                actual,
                predicted,
                zero_division=0
            )
        ),
        "specificity": float(specificity),
        "youden_j": float(
            recall + specificity - 1
        ),
        "false_positive_rate": float(
            fp / (fp + tn)
        ),
        "false_negative_rate": float(
            fn / (fn + tp)
        ),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn)
    }


print("=" * 70)
print("CALIBRATED DECISION THRESHOLD OPTIMIZATION")
print("=" * 70)

print("Model:", MODEL)
print("Calibration Method:", method.upper())
print("Validation Images:", len(predictions))
print("Test Images Used: 0")

if method == "platt":

    calibrator = joblib.load(
        MODEL_DIR / "platt_scaler.joblib"
    )

    epsilon = calibration_report[
        "logit_clipping_epsilon"
    ]

    score = np.clip(
        RAW_THRESHOLD,
        epsilon,
        1 - epsilon
    )

    logit = np.log(
        score / (1 - score)
    )

    mapped_threshold = float(
        calibrator.predict_proba(
            [[logit]]
        )[0, 1]
    )

elif method == "isotonic":

    calibrator = joblib.load(
        MODEL_DIR / "isotonic_regressor.joblib"
    )

    mapped_threshold = float(
        calibrator.predict(
            [RAW_THRESHOLD]
        )[0]
    )

else:

    mapped_threshold = RAW_THRESHOLD

thresholds = np.unique(
    np.concatenate([
        np.linspace(0.001, 0.999, 999),
        [DEFAULT_THRESHOLD, mapped_threshold]
    ])
)

threshold_results = []

for threshold in thresholds:

    threshold_results.append(
        evaluate_threshold(
            y_true,
            calibrated_scores,
            threshold
        )
    )

threshold_df = pd.DataFrame(
    threshold_results
)

threshold_df["distance_from_default"] = abs(
    threshold_df["threshold"] - DEFAULT_THRESHOLD
)

ranked = threshold_df.sort_values(
    [
        "balanced_accuracy",
        "f1_score",
        "specificity",
        "distance_from_default"
    ],
    ascending=[
        False,
        False,
        False,
        True
    ]
)

best = ranked.iloc[0]

optimized_threshold = float(
    best["threshold"]
)

print("\n" + "=" * 70)
print("TOP 10 CALIBRATED THRESHOLDS")
print("=" * 70)

print(
    ranked[
        [
            "threshold",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1_score",
            "specificity",
            "youden_j"
        ]
    ].head(10).round(6).to_string(index=False)
)

configurations = {
    "raw_default": (
        raw_scores,
        DEFAULT_THRESHOLD
    ),
    "raw_optimized": (
        raw_scores,
        RAW_THRESHOLD
    ),
    "calibrated_default": (
        calibrated_scores,
        DEFAULT_THRESHOLD
    ),
    "calibrated_optimized": (
        calibrated_scores,
        optimized_threshold
    )
}

comparison_records = []

for name, (scores, threshold) in configurations.items():

    metrics = evaluate_threshold(
        y_true,
        scores,
        threshold
    )

    comparison_records.append({
        "configuration": name,
        **metrics,
        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),
        "average_precision": float(
            average_precision_score(y_true, scores)
        )
    })

comparison = pd.DataFrame(
    comparison_records
)

print("\n" + "=" * 70)
print("FOUR-CONFIGURATION COMPARISON")
print("=" * 70)

print(
    comparison[
        [
            "configuration",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "specificity",
            "false_positives",
            "false_negatives"
        ]
    ].round(6).to_string(index=False)
)

dataset_records = []

for dataset in sorted(
    predictions["dataset"].unique()
):

    mask = predictions["dataset"].eq(
        dataset
    ).to_numpy()

    for name, (scores, threshold) in configurations.items():

        metrics = evaluate_threshold(
            y_true[mask],
            scores[mask],
            threshold
        )

        dataset_records.append({
            "dataset": dataset,
            "configuration": name,
            "images": int(mask.sum()),
            **metrics
        })

dataset_results = pd.DataFrame(
    dataset_records
)

print("\n" + "=" * 70)
print("DATASET-WISE PERFORMANCE")
print("=" * 70)

print(
    dataset_results[
        [
            "dataset",
            "configuration",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "specificity"
        ]
    ].round(6).to_string(index=False)
)

threshold_df.to_csv(
    REPORT_DIR / "calibrated_threshold_sweep.csv",
    index=False
)

comparison.to_csv(
    REPORT_DIR / "calibrated_threshold_comparison.csv",
    index=False
)

dataset_results.to_csv(
    REPORT_DIR / "calibrated_dataset_comparison.csv",
    index=False
)

final_predictions = predictions.copy()

for name, (scores, threshold) in configurations.items():

    final_predictions[
        f"{name}_prediction"
    ] = (scores >= threshold).astype(int)

final_predictions.to_csv(
    REPORT_DIR / "threshold_validation_predictions.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(13, 8)
)

for metric in [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1_score",
    "specificity"
]:

    ax.plot(
        threshold_df["threshold"],
        threshold_df[metric],
        label=metric.replace("_", " ").title()
    )

ax.axvline(
    DEFAULT_THRESHOLD,
    linestyle="--",
    label="Default Threshold"
)

ax.axvline(
    optimized_threshold,
    linestyle=":",
    linewidth=2,
    label=f"Optimized ({optimized_threshold:.4f})"
)

ax.set_xlabel("Calibrated Decision Threshold")
ax.set_ylabel("Metric Value")
ax.set_title("Calibrated Threshold Optimization")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "calibrated_threshold_metrics.png",
    dpi=200
)

fig, ax = plt.subplots(
    figsize=(11, 7)
)

ax.plot(
    threshold_df["threshold"],
    threshold_df["false_positive_rate"],
    label="False Positive Rate"
)

ax.plot(
    threshold_df["threshold"],
    threshold_df["false_negative_rate"],
    label="False Negative Rate"
)

ax.axvline(
    optimized_threshold,
    linestyle="--",
    label=f"Selected ({optimized_threshold:.4f})"
)

ax.set_xlabel("Calibrated Threshold")
ax.set_ylabel("Error Rate")
ax.set_title("Calibrated Error Trade-off")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "calibrated_error_tradeoff.png",
    dpi=200
)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

ax.plot(
    threshold_df["threshold"],
    threshold_df["youden_j"]
)

ax.axvline(
    optimized_threshold,
    linestyle="--",
    label=f"Selected ({optimized_threshold:.4f})"
)

ax.set_xlabel("Calibrated Threshold")
ax.set_ylabel("Youden's J Statistic")
ax.set_title("Calibrated Youden's J Analysis")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "calibrated_youden_j.png",
    dpi=200
)

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "specificity"
]

labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "Specificity"
]

x = np.arange(len(metrics))

width = 0.19

fig, ax = plt.subplots(
    figsize=(15, 8)
)

for i, row in comparison.iterrows():

    values = [
        row[metric] * 100
        for metric in metrics
    ]

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=row["configuration"].replace("_", " ").title()
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=9
    )

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 115)
ax.set_ylabel("Performance (%)")
ax.set_title("Four-Configuration Performance Comparison")
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "four_configuration_comparison.png",
    dpi=200
)

for name, (scores, threshold) in configurations.items():

    predicted = (
        scores >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Real", "Fake"]
    )

    display.plot(
        ax=ax,
        colorbar=False
    )

    ax.set_title(
        f"{name.replace('_', ' ').title()}\n"
        f"Threshold: {threshold:.4f}"
    )

    fig.tight_layout()

    fig.savefig(
        VISUAL_DIR / f"{name}_confusion.png",
        dpi=200
    )

fig, ax = plt.subplots(
    figsize=(11, 7)
)

ax.hist(
    calibrated_scores[y_true == 0],
    bins=np.linspace(0, 1, 21),
    alpha=0.6,
    label="Actual Real"
)

ax.hist(
    calibrated_scores[y_true == 1],
    bins=np.linspace(0, 1, 21),
    alpha=0.6,
    label="Actual Fake"
)

ax.axvline(
    DEFAULT_THRESHOLD,
    linestyle="--",
    label="Default Threshold"
)

ax.axvline(
    optimized_threshold,
    linestyle=":",
    linewidth=2,
    label=f"Optimized ({optimized_threshold:.4f})"
)

ax.set_xlabel("Calibrated Fake Probability")
ax.set_ylabel("Number of Images")
ax.set_title("Calibrated Decision Boundary")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "calibrated_decision_boundary.png",
    dpi=200
)

raw_best = comparison_records[1]

calibrated_best = comparison_records[3]

report = {
    "model": MODEL,
    "calibration_method": method,
    "validation_images": len(predictions),
    "thresholds_tested": len(thresholds),
    "selection_metric": "balanced_accuracy",
    "raw_default_threshold": DEFAULT_THRESHOLD,
    "raw_optimized_threshold": RAW_THRESHOLD,
    "mapped_raw_threshold": mapped_threshold,
    "calibrated_default_threshold": DEFAULT_THRESHOLD,
    "calibrated_optimized_threshold": optimized_threshold,
    "selected_threshold": optimized_threshold,
    "selected_accuracy": calibrated_best["accuracy"],
    "selected_precision": calibrated_best["precision"],
    "selected_recall": calibrated_best["recall"],
    "selected_f1_score": calibrated_best["f1_score"],
    "selected_specificity": calibrated_best["specificity"],
    "selected_false_positives": calibrated_best["false_positives"],
    "selected_false_negatives": calibrated_best["false_negatives"],
    "accuracy_change_vs_raw_optimized": (
        calibrated_best["accuracy"] - raw_best["accuracy"]
    ),
    "test_subset_used": False,
    "results": comparison_records
}

with open(
    REPORT_DIR / "calibrated_threshold.json",
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

assert len(comparison) == 4

assert len(dataset_results) == 8

assert 0 <= optimized_threshold <= 1

print("\n" + "=" * 70)
print("CALIBRATED THRESHOLD SUMMARY")
print("=" * 70)

print("Model:", MODEL)

print("Calibration Method:", method.upper())

print("Thresholds Tested:", len(thresholds))

print("Original Optimized Threshold:", RAW_THRESHOLD)

print(
    "Mapped Raw Threshold:",
    f"{mapped_threshold:.6f}"
)

print(
    "Optimized Calibrated Threshold:",
    f"{optimized_threshold:.6f}"
)

print(
    "Selected Accuracy:",
    f"{calibrated_best['accuracy']:.2%}"
)

print(
    "Selected Recall:",
    f"{calibrated_best['recall']:.2%}"
)

print(
    "Selected Precision:",
    f"{calibrated_best['precision']:.2%}"
)

print(
    "Selected F1-score:",
    f"{calibrated_best['f1_score']:.2%}"
)

print(
    "Selected Specificity:",
    f"{calibrated_best['specificity']:.2%}"
)

print(
    "False Positives:",
    calibrated_best["false_positives"]
)

print(
    "False Negatives:",
    calibrated_best["false_negatives"]
)

print("Test Subset Used: False")

print("Reports Saved:", REPORT_DIR)

print("Visualizations Saved:", VISUAL_DIR)

print("\nCALIBRATED THRESHOLD OPTIMIZATION TEST PASSED")

plt.show()

