from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "outputs" / "reports"

INPUT_PATH = REPORT_DIR / "benchmark_predictions.csv"

df = pd.read_csv(INPUT_PATH)

HIGH_CONFIDENCE_THRESHOLD = 0.90

if df.duplicated(["model", "sha256"]).any():
    raise ValueError("Duplicate model predictions found")

if not df["fake_score"].between(0, 1).all():
    raise ValueError("Invalid model scores")

if not df["actual"].isin([0, 1]).all():
    raise ValueError("Invalid ground-truth labels")

df["correct"] = df["actual"] == df["prediction"]

df["error_type"] = np.select(
    [
        (df["actual"] == 0) & (df["prediction"] == 0),
        (df["actual"] == 0) & (df["prediction"] == 1),
        (df["actual"] == 1) & (df["prediction"] == 0),
        (df["actual"] == 1) & (df["prediction"] == 1)
    ],
    [
        "TRUE_NEGATIVE",
        "FALSE_POSITIVE",
        "FALSE_NEGATIVE",
        "TRUE_POSITIVE"
    ],
    default="UNKNOWN"
)

df["high_confidence_error"] = (
    (~df["correct"])
    & (df["confidence"] >= HIGH_CONFIDENCE_THRESHOLD)
)

models = df["model"].unique().tolist()

diagnostics = []

print("=" * 70)
print("MODEL FAILURE ANALYSIS")
print("=" * 70)

for model in models:

    subset = df[df["model"] == model].copy()

    real = subset[subset["actual"] == 0]
    fake = subset[subset["actual"] == 1]

    errors = subset[~subset["correct"]]

    high_confidence_errors = subset[
        subset["high_confidence_error"]
    ]

    original_auc = roc_auc_score(
        subset["actual"],
        subset["fake_score"]
    )

    reversed_scores = 1.0 - subset["fake_score"]

    reversed_auc = roc_auc_score(
        subset["actual"],
        reversed_scores
    )

    reversed_predictions = (
        reversed_scores >= 0.5
    ).astype(int)

    reversed_accuracy = accuracy_score(
        subset["actual"],
        reversed_predictions
    )

    tn, fp, fn, tp = confusion_matrix(
        subset["actual"],
        subset["prediction"],
        labels=[0, 1]
    ).ravel()

    result = {
        "model": model,
        "total_images": len(subset),
        "correct_predictions": int(subset["correct"].sum()),
        "incorrect_predictions": len(errors),
        "high_confidence_errors": len(high_confidence_errors),
        "high_confidence_error_rate": (
            len(high_confidence_errors) / len(subset)
        ),
        "mean_real_image_fake_score": float(
            real["fake_score"].mean()
        ),
        "mean_fake_image_fake_score": float(
            fake["fake_score"].mean()
        ),
        "median_real_image_fake_score": float(
            real["fake_score"].median()
        ),
        "median_fake_image_fake_score": float(
            fake["fake_score"].median()
        ),
        "mean_correct_confidence": (
            float(subset.loc[subset["correct"], "confidence"].mean())
            if subset["correct"].any()
            else None
        ),
        "mean_incorrect_confidence": (
            float(errors["confidence"].mean())
            if not errors.empty
            else None
        ),
        "original_accuracy": float(
            accuracy_score(
                subset["actual"],
                subset["prediction"]
            )
        ),
        "original_auc": float(original_auc),
        "reversed_auc_diagnostic": float(reversed_auc),
        "reversed_accuracy_diagnostic": float(reversed_accuracy),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn)
    }

    diagnostics.append(result)

    print("\n" + "=" * 70)
    print("MODEL:", model)
    print("=" * 70)

    for key, value in result.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")

        else:
            print(f"{key}: {value}")

    print("\nTOP HIGH-CONFIDENCE ERRORS")

    columns = [
        "filename",
        "actual_label",
        "predicted_label",
        "confidence",
        "error_type"
    ]

    print(
        errors.sort_values(
            "confidence",
            ascending=False
        )[columns].head(5).to_string(index=False)
    )

diagnostics_df = pd.DataFrame(diagnostics)

diagnostics_df.to_csv(
    REPORT_DIR / "model_failure_diagnostics.csv",
    index=False
)

errors_df = df[~df["correct"]].copy()

errors_df.to_csv(
    REPORT_DIR / "incorrect_predictions.csv",
    index=False
)

high_confidence_df = df[
    df["high_confidence_error"]
].copy()

high_confidence_df.to_csv(
    REPORT_DIR / "high_confidence_errors.csv",
    index=False
)

prediction_matrix = df.pivot(
    index="sha256",
    columns="model",
    values="prediction"
)

actual_labels = df.groupby("sha256")["actual"]

if (actual_labels.nunique() != 1).any():
    raise ValueError("Inconsistent labels for the same image")

if prediction_matrix.isna().any().any():
    raise ValueError("Missing model predictions")

prediction_matrix["actual"] = actual_labels.first()

prediction_matrix["agreement"] = (
    prediction_matrix[models].nunique(axis=1) == 1
)

prediction_matrix["all_correct"] = (
    prediction_matrix[models]
    .eq(prediction_matrix["actual"], axis=0)
    .all(axis=1)
)

prediction_matrix["all_wrong"] = (
    prediction_matrix[models]
    .ne(prediction_matrix["actual"], axis=0)
    .all(axis=1)
)

prediction_matrix.to_csv(
    REPORT_DIR / "model_disagreement_analysis.csv"
)

total_images = len(prediction_matrix)

unanimous = int(
    prediction_matrix["agreement"].sum()
)

disagreement = total_images - unanimous

all_correct = int(
    prediction_matrix["all_correct"].sum()
)

all_wrong = int(
    prediction_matrix["all_wrong"].sum()
)

summary = {
    "total_images": total_images,
    "total_predictions": len(df),
    "models": len(models),
    "high_confidence_threshold": HIGH_CONFIDENCE_THRESHOLD,
    "total_errors": len(errors_df),
    "high_confidence_errors": len(high_confidence_df),
    "unanimous_predictions": unanimous,
    "disagreement_images": disagreement,
    "all_models_correct": all_correct,
    "all_models_wrong": all_wrong,
    "model_diagnostics": diagnostics
}

with open(
    REPORT_DIR / "model_failure_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(models))
width = 0.35

bars_real = ax.bar(
    x - width / 2,
    diagnostics_df["mean_real_image_fake_score"],
    width,
    label="Actual Real"
)

bars_fake = ax.bar(
    x + width / 2,
    diagnostics_df["mean_fake_image_fake_score"],
    width,
    label="Actual Fake"
)

ax.bar_label(bars_real, fmt="%.3f", padding=3)
ax.bar_label(bars_fake, fmt="%.3f", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Mean Manipulation Score")
ax.set_title("Class-wise Model Score Analysis")
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "classwise_score_analysis.png",
    dpi=200
)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    models,
    diagnostics_df["high_confidence_errors"]
)

ax.bar_label(bars, padding=3)

ax.set_ylabel("Incorrect Predictions")
ax.set_title("High-Confidence Errors at 90% Threshold")
ax.margins(y=0.2)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "high_confidence_error_comparison.png",
    dpi=200
)

fig, ax = plt.subplots(figsize=(10, 6))

bars_original = ax.bar(
    x - width / 2,
    diagnostics_df["original_auc"],
    width,
    label="Original ROC-AUC"
)

bars_reversed = ax.bar(
    x + width / 2,
    diagnostics_df["reversed_auc_diagnostic"],
    width,
    label="Reversed Score Diagnostic"
)

ax.bar_label(bars_original, fmt="%.3f", padding=3)
ax.bar_label(bars_reversed, fmt="%.3f", padding=3)

ax.axhline(
    0.5,
    linestyle="--",
    label="Random Ranking"
)

ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 1.1)
ax.set_ylabel("ROC-AUC")
ax.set_title("Score Direction Diagnostic")
ax.legend()

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "score_direction_diagnostic.png",
    dpi=200
)

fig, ax = plt.subplots(figsize=(9, 6))

categories = [
    "All Models Correct",
    "All Models Wrong",
    "Model Disagreement"
]

values = [
    all_correct,
    all_wrong,
    disagreement
]

bars = ax.bar(categories, values)

ax.bar_label(bars, padding=3)

ax.set_ylabel("Number of Images")
ax.set_title("Multi-Model Agreement Analysis")
ax.margins(y=0.2)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "model_disagreement_analysis.png",
    dpi=200
)

print("\n" + "=" * 70)
print("FAILURE ANALYSIS SUMMARY")
print("=" * 70)

for key, value in summary.items():

    if key != "model_diagnostics":
        print(f"{key}: {value}")

print("Reports Saved:", REPORT_DIR)

assert all_correct + all_wrong == unanimous

print("\nMODEL FAILURE ANALYSIS TEST PASSED")

plt.show()