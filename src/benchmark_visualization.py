from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"

PREDICTIONS_PATH = REPORT_DIR / "benchmark_predictions.csv"

METRICS_PATH = REPORT_DIR / "benchmark_metrics.csv"

predictions = pd.read_csv(PREDICTIONS_PATH)

metrics = pd.read_csv(METRICS_PATH)

MODEL_NAMES = {
    "vit_baseline": "ViT Baseline",
    "vit_v2": "ViT V2",
    "siglip": "SigLIP"
}

models = metrics["model"].tolist()

print("=" * 70)
print("BENCHMARK VISUALIZATION")
print("=" * 70)

print("Total Predictions:", len(predictions))
print("Total Models:", len(models))

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    assert len(subset) == 200

    matrix = confusion_matrix(
        subset["actual"],
        subset["prediction"],
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Real", "Fake"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{MODEL_NAMES[model]} - Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / f"{model}_confusion_matrix.png",
        dpi=200
    )

    print("\nModel:", MODEL_NAMES[model])
    print(matrix)

fig, ax = plt.subplots(figsize=(9, 7))

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    y_true = subset["actual"]

    y_score = subset["fake_score"]

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_score
    )

    auc = roc_auc_score(
        y_true,
        y_score
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{MODEL_NAMES[model]} (AUC={auc:.4f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax.set_xlabel("False Positive Rate")

ax.set_ylabel("True Positive Rate")

ax.set_title("Deepfake Detection - ROC Curve")

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "benchmark_roc_curve.png",
    dpi=200
)

fig, ax = plt.subplots(figsize=(9, 7))

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    precision, recall, thresholds = precision_recall_curve(
        subset["actual"],
        subset["fake_score"]
    )

    average_precision = average_precision_score(
        subset["actual"],
        subset["fake_score"]
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=(
            f"{MODEL_NAMES[model]} "
            f"(AP={average_precision:.4f})"
        )
    )

ax.axhline(
    0.5,
    linestyle="--",
    label="Positive Class Prevalence"
)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.set_title("Precision-Recall Curve")

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "benchmark_precision_recall_curve.png",
    dpi=200
)

metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "specificity",
    "roc_auc"
]

metric_labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "Specificity",
    "ROC-AUC"
]

fig, ax = plt.subplots(figsize=(14, 7))

x = np.arange(len(metric_columns))

width = 0.8 / len(models)

for index, model in enumerate(models):

    row = metrics[
        metrics["model"] == model
    ].iloc[0]

    values = row[metric_columns].to_numpy(
        dtype=float
    ) * 100

    offset = (
        index - (len(models) - 1) / 2
    ) * width

    bars = ax.bar(
        x + offset,
        values,
        width,
        label=MODEL_NAMES[model]
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_xticks(x)

ax.set_xticklabels(metric_labels)

ax.set_ylabel("Metric Value × 100")

ax.set_ylim(0, 110)

ax.set_title(
    "Deepfake Detection - Benchmark Performance Comparison"
)

ax.legend()

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "benchmark_metrics_comparison.png",
    dpi=200
)

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    real_scores = subset.loc[
        subset["actual"] == 0,
        "fake_score"
    ]

    fake_scores = subset.loc[
        subset["actual"] == 1,
        "fake_score"
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    bins = np.linspace(0, 1, 21)

    ax.hist(
        real_scores,
        bins=bins,
        alpha=0.6,
        label="Actual Real"
    )

    ax.hist(
        fake_scores,
        bins=bins,
        alpha=0.6,
        label="Actual Fake"
    )

    ax.axvline(
        0.5,
        linestyle="--",
        label="Decision Threshold"
    )

    ax.set_xlabel("Manipulation Score")

    ax.set_ylabel("Number of Images")

    ax.set_title(
        f"{MODEL_NAMES[model]} - Score Distribution"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / f"{model}_score_distribution.png",
        dpi=200
    )

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(
    [
        MODEL_NAMES[model]
        for model in metrics["model"]
    ],
    metrics["median_inference_ms"]
)

ax.bar_label(
    bars,
    fmt="%.2f ms",
    padding=3
)

ax.set_ylabel("Median Inference Time (ms)")

ax.set_title("Model Inference Speed Comparison")

ax.margins(y=0.2)

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "benchmark_inference_speed.png",
    dpi=200
)

print("\n" + "=" * 70)
print("VISUALIZATION SUMMARY")
print("=" * 70)

print("Confusion Matrices:", len(models))
print("ROC Curves: 1")
print("Precision-Recall Curves: 1")
print("Metrics Comparison: 1")
print("Score Distributions:", len(models))
print("Inference Speed Comparison: 1")

print("Reports Saved:", REPORT_DIR)

print("\nBENCHMARK VISUALIZATION TEST PASSED")

plt.show()