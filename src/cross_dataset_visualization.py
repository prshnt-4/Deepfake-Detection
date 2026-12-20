from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"

VISUAL_DIR = REPORT_DIR / "cross_dataset_visualizations"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)

predictions = pd.read_csv(
    REPORT_DIR / "cross_dataset_predictions.csv"
)

metrics = pd.read_csv(
    REPORT_DIR / "cross_dataset_metrics.csv"
)

ranking = pd.read_csv(
    REPORT_DIR / "cross_dataset_model_ranking.csv"
)

MODELS = [
    "community_forensics",
    "vit_v2",
    "vit_baseline",
    "siglip"
]

MODEL_NAMES = {
    "community_forensics": "CommunityForensics",
    "vit_v2": "ViT V2",
    "vit_baseline": "ViT Baseline",
    "siglip": "SigLIP"
}

DATASETS = [
    "deepguard",
    "stylegan"
]

DATASET_NAMES = {
    "deepguard": "DeepGuard",
    "stylegan": "StyleGAN"
}

assert len(predictions) == 2400

assert len(metrics) == 8

assert not predictions.duplicated(
    ["dataset", "model", "sha256"]
).any()

for dataset in DATASETS:

    expected_count = (
        200 if dataset == "deepguard" else 400
    )

    reference_hashes = set(
        predictions.loc[
            predictions["dataset"] == dataset,
            "sha256"
        ]
    )

    assert len(reference_hashes) == expected_count

    for model in MODELS:

        subset = predictions[
            (predictions["dataset"] == dataset)
            & (predictions["model"] == model)
        ]

        assert len(subset) == expected_count

        assert set(subset["sha256"]) == reference_hashes

assert (
    predictions.groupby("sha256")["actual"]
    .nunique()
    .eq(1)
    .all()
)

assert predictions["sha256"].nunique() == 600

assert predictions["fake_score"].between(0, 1).all()

graph_count = 0


def save_figure(fig, filename):

    global graph_count

    fig.tight_layout()

    fig.savefig(
        VISUAL_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    graph_count += 1

    print("Saved:", filename)


print("=" * 70)
print("CROSS-DATASET VISUALIZATION")
print("=" * 70)

print("Datasets:", len(DATASETS))
print("Models:", len(MODELS))
print("Predictions:", len(predictions))

metric_pivot = metrics.pivot(
    index="model",
    columns="dataset",
    values="accuracy"
).reindex(MODELS)

x = np.arange(len(MODELS))

width = 0.35

fig, ax = plt.subplots(figsize=(12, 7))

for index, dataset in enumerate(DATASETS):

    values = metric_pivot[dataset] * 100

    offset = (index - 0.5) * width

    bars = ax.bar(
        x + offset,
        values,
        width,
        label=DATASET_NAMES[dataset]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

ax.set_xticks(x)

ax.set_xticklabels([
    MODEL_NAMES[model]
    for model in MODELS
])

ax.set_ylabel("Accuracy (%)")

ax.set_ylim(0, 110)

ax.set_title(
    "Cross-Dataset Accuracy Comparison"
)

ax.axhline(
    50,
    linestyle="--",
    alpha=0.5,
    label="Random Classification Baseline"
)

ax.legend()

ax.grid(axis="y", alpha=0.3)

save_figure(
    fig,
    "cross_dataset_accuracy.png"
)

fig, ax = plt.subplots(figsize=(12, 7))

auc_pivot = metrics.pivot(
    index="model",
    columns="dataset",
    values="roc_auc"
).reindex(MODELS)

for index, dataset in enumerate(DATASETS):

    offset = (index - 0.5) * width

    bars = ax.bar(
        x + offset,
        auc_pivot[dataset],
        width,
        label=DATASET_NAMES[dataset]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3
    )

ax.set_xticks(x)

ax.set_xticklabels([
    MODEL_NAMES[model]
    for model in MODELS
])

ax.set_ylim(0, 1.12)

ax.set_ylabel("ROC-AUC")

ax.set_title(
    "Cross-Dataset ROC-AUC Comparison"
)

ax.axhline(
    0.5,
    linestyle="--",
    label="Random Classifier"
)

ax.legend()

ax.grid(axis="y", alpha=0.3)

save_figure(
    fig,
    "cross_dataset_auc.png"
)

fig, ax = plt.subplots(figsize=(12, 7))

f1_pivot = metrics.pivot(
    index="model",
    columns="dataset",
    values="f1_score"
).reindex(MODELS)

for index, dataset in enumerate(DATASETS):

    offset = (index - 0.5) * width

    bars = ax.bar(
        x + offset,
        f1_pivot[dataset] * 100,
        width,
        label=DATASET_NAMES[dataset]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

ax.set_xticks(x)

ax.set_xticklabels([
    MODEL_NAMES[model]
    for model in MODELS
])

ax.set_ylim(0, 110)

ax.set_ylabel("F1-score (%)")

ax.set_title(
    "Cross-Dataset F1-score Comparison"
)

ax.legend()

ax.grid(axis="y", alpha=0.3)

save_figure(
    fig,
    "cross_dataset_f1.png"
)

for dataset in DATASETS:

    fig, ax = plt.subplots(figsize=(9, 8))

    for model in MODELS:

        subset = predictions[
            (predictions["dataset"] == dataset)
            & (predictions["model"] == model)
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
            label=(
                f"{MODEL_NAMES[model]} "
                f"(AUC={auc:.4f})"
            )
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        f"{DATASET_NAMES[dataset]} ROC Comparison"
    )

    ax.legend()

    ax.grid(alpha=0.3)

    save_figure(
        fig,
        f"{dataset}_roc_comparison.png"
    )

for dataset in DATASETS:

    fig, ax = plt.subplots(figsize=(9, 8))

    for model in MODELS:

        subset = predictions[
            (predictions["dataset"] == dataset)
            & (predictions["model"] == model)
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
            label=(
                f"{MODEL_NAMES[model]} "
                f"(AP={ap:.4f})"
            )
        )

    ax.axhline(
        0.5,
        linestyle="--",
        label="Positive Class Prevalence"
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        f"{DATASET_NAMES[dataset]} Precision-Recall Comparison"
    )

    ax.legend()

    ax.grid(alpha=0.3)

    save_figure(
        fig,
        f"{dataset}_precision_recall.png"
    )

for dataset in DATASETS:

    subset = predictions[
        (predictions["dataset"] == dataset)
        & (
            predictions["model"]
            == "community_forensics"
        )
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
        f"CommunityForensics - {DATASET_NAMES[dataset]}"
    )

    save_figure(
        fig,
        f"community_{dataset}_confusion.png"
    )

community = predictions[
    predictions["model"] == "community_forensics"
]

matrix = confusion_matrix(
    community["actual"],
    community["prediction"],
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Real", "Fake"]
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    "CommunityForensics - Combined 600 Images"
)

save_figure(
    fig,
    "community_combined_confusion.png"
)

fig, ax = plt.subplots(figsize=(10, 7))

ordered_ranking = ranking.set_index(
    "model"
).reindex(MODELS)

bars = ax.bar(
    [MODEL_NAMES[model] for model in MODELS],
    ordered_ranking["mean_dataset_accuracy"] * 100
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

ax.set_ylim(0, 110)

ax.set_ylabel("Mean Dataset Accuracy (%)")

ax.set_title(
    "Overall Model Generalization Ranking"
)

ax.grid(axis="y", alpha=0.3)

save_figure(
    fig,
    "generalization_ranking.png"
)

fig, ax = plt.subplots(figsize=(10, 7))

changes = (
    metric_pivot["stylegan"]
    - metric_pivot["deepguard"]
) * 100

bars = ax.bar(
    [MODEL_NAMES[model] for model in MODELS],
    changes
)

ax.bar_label(
    bars,
    fmt="%+.2f",
    padding=3
)

ax.axhline(
    0,
    linewidth=1
)

ax.set_ylabel(
    "Accuracy Change (Percentage Points)"
)

ax.set_title(
    "Accuracy Shift Between Evaluation Datasets"
)

ax.margins(y=0.2)

ax.grid(axis="y", alpha=0.3)

save_figure(
    fig,
    "cross_dataset_accuracy_shift.png"
)

for dataset in DATASETS:

    subset = community[
        community["dataset"] == dataset
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(0, 1, 21)

    for label, name in [
        (0, "Actual Real"),
        (1, "Actual Fake")
    ]:

        ax.hist(
            subset.loc[
                subset["actual"] == label,
                "fake_score"
            ],
            bins=bins,
            alpha=0.6,
            label=name
        )

    ax.axvline(
        0.5,
        linestyle="--",
        label="Decision Threshold"
    )

    ax.set_xlabel("Manipulation Score")

    ax.set_ylabel("Number of Images")

    ax.set_title(
        f"CommunityForensics Score Distribution - "
        f"{DATASET_NAMES[dataset]}"
    )

    ax.legend()

    save_figure(
        fig,
        f"community_{dataset}_score_distribution.png"
    )

error_records = []

for dataset in DATASETS:

    for model in MODELS:

        subset = predictions[
            (predictions["dataset"] == dataset)
            & (predictions["model"] == model)
        ]

        errors = (
            (subset["actual"] != subset["prediction"])
            & (subset["confidence"] >= 0.90)
        ).sum()

        error_records.append({
            "dataset": dataset,
            "model": model,
            "high_confidence_error_rate": (
                errors / len(subset)
            )
        })

error_frame = pd.DataFrame(error_records)

error_pivot = error_frame.pivot(
    index="model",
    columns="dataset",
    values="high_confidence_error_rate"
).reindex(MODELS)

fig, ax = plt.subplots(figsize=(12, 7))

for index, dataset in enumerate(DATASETS):

    bars = ax.bar(
        x + (index - 0.5) * width,
        error_pivot[dataset] * 100,
        width,
        label=DATASET_NAMES[dataset]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

ax.set_xticks(x)

ax.set_xticklabels([
    MODEL_NAMES[model]
    for model in MODELS
])

ax.set_ylabel("High-Confidence Error Rate (%)")

ax.set_title(
    "Cross-Dataset High-Confidence Errors"
)

ax.legend()

ax.margins(y=0.2)

ax.grid(axis="y", alpha=0.3)

save_figure(
    fig,
    "cross_dataset_high_confidence_errors.png"
)

combined_records = []

for model in MODELS:

    subset = predictions[
        predictions["model"] == model
    ]

    actual = subset["actual"]

    predicted = subset["prediction"]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    combined_records.append({
        "model": model,
        "total_images": len(subset),
        "correct_predictions": int(tp + tn),
        "incorrect_predictions": int(fp + fn),
        "accuracy": accuracy_score(
            actual,
            predicted
        ),
        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),
        "recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),
        "f1_score": f1_score(
            actual,
            predicted,
            zero_division=0
        ),
        "specificity": tn / (tn + fp),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "high_confidence_errors": int(
            (
                (actual != predicted)
                & (subset["confidence"] >= 0.90)
            ).sum()
        )
    })

combined = pd.DataFrame(combined_records)

combined = combined.sort_values(
    "accuracy",
    ascending=False
)

combined.to_csv(
    REPORT_DIR / "combined_600_image_metrics.csv",
    index=False
)

error_frame.to_csv(
    REPORT_DIR / "cross_dataset_error_rates.csv",
    index=False
)

print("\n" + "=" * 70)
print("COMBINED 600-IMAGE PERFORMANCE")
print("=" * 70)

print(
    combined.round(4).to_string(index=False)
)

print("\n" + "=" * 70)
print("VISUALIZATION SUMMARY")
print("=" * 70)

print("Datasets:", len(DATASETS))
print("Models:", len(MODELS))
print("Total Unique Images:", 600)
print("Total Predictions:", len(predictions))
print("Graphs Generated:", graph_count)
print("Graphs Saved:", VISUAL_DIR)

assert graph_count == 15

print("\nCROSS-DATASET VISUALIZATION TEST PASSED")

plt.show()