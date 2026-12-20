from pathlib import Path

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports" / "calibration"

VISUAL_DIR = REPORT_DIR / "threshold_visualizations"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "community_forensics"

DEFAULT_THRESHOLD = 0.50

validation = pd.read_csv(
    REPORT_DIR / "validation_predictions.csv"
)

assert len(validation) == 180

assert validation["sha256"].is_unique

assert validation["model"].eq(MODEL).all()

assert validation["actual"].isin([0, 1]).all()

assert validation["fake_score"].between(0, 1).all()

assert validation["split"].eq("validation").all()

actual = validation["actual"].to_numpy()

scores = validation["fake_score"].to_numpy()

thresholds = np.round(
    np.arange(0.01, 1.00, 0.01),
    2
)


def evaluate_threshold(y_true, y_scores, threshold):

    predicted = (
        y_scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1]
    ).ravel()

    sensitivity = recall_score(
        y_true,
        predicted,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predicted
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),
        "recall": float(sensitivity),
        "f1_score": float(
            f1_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),
        "specificity": float(specificity),
        "youden_j": float(
            sensitivity + specificity - 1
        ),
        "false_positive_rate": float(
            1 - specificity
        ),
        "false_negative_rate": float(
            1 - sensitivity
        ),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn)
    }


print("=" * 70)
print("DECISION THRESHOLD OPTIMIZATION")
print("=" * 70)

print("Model:", MODEL)
print("Validation Images:", len(validation))
print("Thresholds Tested:", len(thresholds))

records = []

for threshold in thresholds:

    records.append(
        evaluate_threshold(
            actual,
            scores,
            threshold
        )
    )

results = pd.DataFrame(records)

results["distance_from_default"] = (
    results["threshold"] - DEFAULT_THRESHOLD
).abs()

ranked = results.sort_values(
    [
        "balanced_accuracy",
        "f1_score",
        "distance_from_default"
    ],
    ascending=[False, False, True]
)

best = ranked.iloc[0]

best_threshold = float(
    best["threshold"]
)

default_results = evaluate_threshold(
    actual,
    scores,
    DEFAULT_THRESHOLD
)

optimized_results = evaluate_threshold(
    actual,
    scores,
    best_threshold
)

print("\n" + "=" * 70)
print("TOP 10 DECISION THRESHOLDS")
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
    ]
    .head(10)
    .round(4)
    .to_string(index=False)
)

comparison = pd.DataFrame([
    {
        "configuration": "default",
        **default_results
    },
    {
        "configuration": "optimized",
        **optimized_results
    }
])

print("\n" + "=" * 70)
print("DEFAULT VS OPTIMIZED THRESHOLD")
print("=" * 70)

print(
    comparison[
        [
            "configuration",
            "threshold",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1_score",
            "specificity",
            "false_positives",
            "false_negatives"
        ]
    ]
    .round(4)
    .to_string(index=False)
)

dataset_records = []

for dataset in ["deepguard", "stylegan"]:

    subset = validation[
        validation["dataset"] == dataset
    ]

    for name, threshold in [
        ("default", DEFAULT_THRESHOLD),
        ("optimized", best_threshold)
    ]:

        dataset_records.append({
            "dataset": dataset,
            "configuration": name,
            "images": len(subset),
            **evaluate_threshold(
                subset["actual"].to_numpy(),
                subset["fake_score"].to_numpy(),
                threshold
            )
        })

dataset_results = pd.DataFrame(
    dataset_records
)

print("\n" + "=" * 70)
print("DATASET-WISE THRESHOLD PERFORMANCE")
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
    ]
    .round(4)
    .to_string(index=False)
)

results.to_csv(
    REPORT_DIR / "threshold_sweep.csv",
    index=False
)

comparison.to_csv(
    REPORT_DIR / "threshold_comparison.csv",
    index=False
)

dataset_results.to_csv(
    REPORT_DIR / "dataset_threshold_comparison.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(12, 7)
)

for metric, name in [
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Balanced Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1_score", "F1-score"),
    ("specificity", "Specificity")
]:

    ax.plot(
        results["threshold"],
        results[metric],
        linewidth=2,
        label=name
    )

ax.axvline(
    DEFAULT_THRESHOLD,
    linestyle="--",
    label="Default Threshold"
)

ax.axvline(
    best_threshold,
    linestyle=":",
    linewidth=2,
    label=f"Optimized Threshold ({best_threshold:.2f})"
)

ax.set_xlabel("Decision Threshold")

ax.set_ylabel("Metric Value")

ax.set_title(
    "CommunityForensics Threshold Optimization"
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "threshold_metric_curves.png",
    dpi=200
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.plot(
    results["threshold"],
    results["false_positive_rate"],
    linewidth=2,
    label="False Positive Rate"
)

ax.plot(
    results["threshold"],
    results["false_negative_rate"],
    linewidth=2,
    label="False Negative Rate"
)

ax.axvline(
    best_threshold,
    linestyle="--",
    label="Optimized Threshold"
)

ax.set_xlabel("Decision Threshold")

ax.set_ylabel("Error Rate")

ax.set_title(
    "False Positive vs False Negative Trade-off"
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "threshold_error_tradeoff.png",
    dpi=200
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.plot(
    results["threshold"],
    results["youden_j"],
    linewidth=2
)

ax.axvline(
    best_threshold,
    linestyle="--",
    label=f"Selected Threshold ({best_threshold:.2f})"
)

ax.set_xlabel("Decision Threshold")

ax.set_ylabel("Youden's J Statistic")

ax.set_title(
    "Youden's J Threshold Analysis"
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "youden_threshold_analysis.png",
    dpi=200
)

for name, threshold in [
    ("default", DEFAULT_THRESHOLD),
    ("optimized", best_threshold)
]:

    predicted = (
        scores >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Real", "Fake"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{name.title()} Threshold: {threshold:.2f}"
    )

    fig.tight_layout()

    fig.savefig(
        VISUAL_DIR / f"{name}_threshold_confusion.png",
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

width = 0.35

fig, ax = plt.subplots(
    figsize=(12, 7)
)

default_bars = ax.bar(
    x - width / 2,
    [
        default_results[metric] * 100
        for metric in metrics
    ],
    width,
    label=f"Default ({DEFAULT_THRESHOLD:.2f})"
)

optimized_bars = ax.bar(
    x + width / 2,
    [
        optimized_results[metric] * 100
        for metric in metrics
    ],
    width,
    label=f"Optimized ({best_threshold:.2f})"
)

ax.bar_label(
    default_bars,
    fmt="%.2f%%",
    padding=3
)

ax.bar_label(
    optimized_bars,
    fmt="%.2f%%",
    padding=3
)

ax.set_xticks(x)

ax.set_xticklabels(labels)

ax.set_ylim(0, 115)

ax.set_ylabel("Performance (%)")

ax.set_title(
    "Default vs Optimized Threshold Performance"
)

ax.legend()

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "threshold_performance_comparison.png",
    dpi=200
)

report = {
    "model": MODEL,
    "subset": "validation",
    "validation_images": len(validation),
    "thresholds_evaluated": len(thresholds),
    "selection_metric": "balanced_accuracy",
    "default_threshold": DEFAULT_THRESHOLD,
    "optimized_threshold": best_threshold,
    "default_metrics": default_results,
    "optimized_metrics": optimized_results,
    "accuracy_improvement_percentage_points": (
        optimized_results["accuracy"]
        - default_results["accuracy"]
    ) * 100,
    "balanced_accuracy_improvement_percentage_points": (
        optimized_results["balanced_accuracy"]
        - default_results["balanced_accuracy"]
    ) * 100,
    "test_subset_used": False,
    "score_type": "uncalibrated"
}

with open(
    REPORT_DIR / "threshold_optimization.json",
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

assert len(results) == 99

assert 0 < best_threshold < 1

assert (
    optimized_results["balanced_accuracy"]
    >= default_results["balanced_accuracy"] - 1e-10
)

assert (
    optimized_results["true_positives"]
    + optimized_results["true_negatives"]
    + optimized_results["false_positives"]
    + optimized_results["false_negatives"]
    == len(validation)
)

print("\n" + "=" * 70)
print("THRESHOLD OPTIMIZATION SUMMARY")
print("=" * 70)

print("Default Threshold:", DEFAULT_THRESHOLD)

print("Optimized Threshold:", best_threshold)

print(
    "Default Accuracy:",
    f"{default_results['accuracy']:.2%}"
)

print(
    "Optimized Accuracy:",
    f"{optimized_results['accuracy']:.2%}"
)

print(
    "Accuracy Improvement:",
    f"{report['accuracy_improvement_percentage_points']:.2f}",
    "percentage points"
)

print(
    "Optimized Recall:",
    f"{optimized_results['recall']:.2%}"
)

print(
    "Optimized Specificity:",
    f"{optimized_results['specificity']:.2%}"
)

print("Test Subset Used: False")

print("Reports Saved:", REPORT_DIR)

print("Visualizations Saved:", VISUAL_DIR)

print("\nTHRESHOLD OPTIMIZATION TEST PASSED")

plt.show()