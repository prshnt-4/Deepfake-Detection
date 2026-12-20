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

predictions = pd.read_csv(
    REPORT_DIR / "four_model_benchmark_predictions.csv"
)

metrics = pd.read_csv(
    REPORT_DIR / "four_model_benchmark_metrics.csv"
)

MODEL_NAMES = {
    "community_forensics": "CommunityForensics",
    "vit_v2": "ViT V2",
    "vit_baseline": "ViT Baseline",
    "siglip": "SigLIP"
}

models = (
    metrics.sort_values("accuracy", ascending=False)
    ["model"].tolist()
)

assert len(predictions) == 800
assert len(models) == 4

assert not predictions.duplicated(
    ["model", "sha256"]
).any()

expected_hashes = set(
    predictions["sha256"]
)

assert len(expected_hashes) == 200

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    assert len(subset) == 200

    assert set(subset["sha256"]) == expected_hashes

assert (
    predictions.groupby("sha256")["actual"]
    .nunique()
    .eq(1)
    .all()
)

print("=" * 70)
print("FOUR-MODEL BENCHMARK VISUALIZATION")
print("=" * 70)

print("Models:", len(models))
print("Predictions:", len(predictions))

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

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
        REPORT_DIR / f"final_{model}_confusion_matrix.png",
        dpi=200
    )

fig, ax = plt.subplots(figsize=(10, 8))

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    fpr, tpr, _ = roc_curve(
        subset["actual"],
        subset["fake_score"]
    )

    auc = roc_auc_score(
        subset["actual"],
        subset["fake_score"]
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
ax.set_title("Four-Model Deepfake Detection ROC Comparison")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "four_model_roc_curve.png",
    dpi=200
)

fig, ax = plt.subplots(figsize=(10, 8))

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    precision, recall, _ = precision_recall_curve(
        subset["actual"],
        subset["fake_score"]
    )

    ap = average_precision_score(
        subset["actual"],
        subset["fake_score"]
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{MODEL_NAMES[model]} (AP={ap:.4f})"
    )

ax.axhline(
    0.5,
    linestyle="--",
    label="Positive Class Prevalence"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Four-Model Precision-Recall Comparison")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "four_model_precision_recall.png",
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

metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "Specificity",
    "ROC-AUC"
]

fig, ax = plt.subplots(figsize=(16, 8))

x = np.arange(len(metric_columns))

width = 0.19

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
ax.set_xticklabels(metric_names)
ax.set_ylabel("Metric Value × 100")
ax.set_ylim(0, 110)
ax.set_title("Four-Model Deepfake Detection Benchmark")
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "four_model_metrics_comparison.png",
    dpi=200
)

fig, ax = plt.subplots(figsize=(10, 6))

ordered_metrics = metrics.set_index(
    "model"
).loc[models]

bars = ax.bar(
    [MODEL_NAMES[model] for model in models],
    ordered_metrics["median_inference_ms"]
)

ax.bar_label(
    bars,
    fmt="%.2f ms",
    padding=3
)

ax.set_ylabel("Median Inference Time (ms)")
ax.set_title("Four-Model Inference Speed Comparison")
ax.margins(y=0.2)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "four_model_inference_speed.png",
    dpi=200
)

subset = predictions[
    predictions["model"] == "community_forensics"
]

fig, ax = plt.subplots(figsize=(10, 6))

bins = np.linspace(0, 1, 21)

for actual, label in [
    (0, "Actual Real"),
    (1, "Actual Fake")
]:

    ax.hist(
        subset.loc[
            subset["actual"] == actual,
            "fake_score"
        ],
        bins=bins,
        alpha=0.6,
        label=label
    )

ax.axvline(
    0.5,
    linestyle="--",
    label="Decision Threshold"
)

ax.set_xlabel("Manipulation Score")
ax.set_ylabel("Number of Images")
ax.set_title("CommunityForensics Score Distribution")
ax.legend()

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "community_forensics_score_distribution.png",
    dpi=200
)

fig, ax = plt.subplots(figsize=(10, 6))

high_confidence_errors = []

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    count = (
        (subset["actual"] != subset["prediction"])
        & (subset["confidence"] >= 0.90)
    ).sum()

    high_confidence_errors.append(int(count))

bars = ax.bar(
    [MODEL_NAMES[model] for model in models],
    high_confidence_errors
)

ax.bar_label(bars, padding=3)

ax.set_ylabel("Number of Incorrect Predictions")
ax.set_title("High-Confidence Error Comparison")
ax.margins(y=0.2)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "four_model_high_confidence_errors.png",
    dpi=200
)

print("\n" + "=" * 70)
print("VISUALIZATION SUMMARY")
print("=" * 70)

print("Confusion Matrices: 4")
print("ROC Comparison: 1")
print("Precision-Recall Comparison: 1")
print("Metrics Comparison: 1")
print("Inference Speed Comparison: 1")
print("CommunityForensics Score Distribution: 1")
print("High-Confidence Error Comparison: 1")
print("Total Graphs: 10")

print("Reports Saved:", REPORT_DIR)

print("\nFOUR-MODEL VISUALIZATION TEST PASSED")

plt.show()