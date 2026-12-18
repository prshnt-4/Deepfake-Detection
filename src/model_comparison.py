import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT_DIR / "outputs" / "reports"

INPUT_PATH = REPORT_DIR / "multi_model_inference_results.json"

with open(INPUT_PATH, "r") as file:
    data = json.load(file)

records = []

for image_name, predictions in data["results"].items():

    if image_name.lower().startswith("fake"):
        actual = "MANIPULATED"
    elif image_name.lower().startswith("real"):
        actual = "REAL"
    else:
        actual = "UNKNOWN"

    for result in predictions:

        records.append({
            "image": image_name,
            "actual": actual,
            "model": result["model_key"],
            "prediction": result["prediction"],
            "confidence": result.get("confidence"),
            "real_score": result.get("real_score"),
            "manipulated_score": result.get("manipulated_score"),
            "inference_time_ms": result["inference_time_ms"],
            "status": result["status"]
        })

df = pd.DataFrame(records)

df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

verified = df[df["status"] == "SUCCESS"].copy()

if verified.empty:
    raise RuntimeError("No standardized predictions found")

score_matrix = verified.pivot(
    index="image",
    columns="model",
    values="manipulated_score"
)

prediction_matrix = verified.pivot(
    index="image",
    columns="model",
    values="prediction"
)

print("=" * 70)
print("MULTI-MODEL COMPARISON")
print("=" * 70)

print("\nPREDICTION MATRIX")
print(prediction_matrix.to_string())

print("\nMANIPULATION SCORE MATRIX (%)")
print((score_matrix * 100).round(2).to_string())

models = prediction_matrix.columns.tolist()

agreement = pd.DataFrame(
    np.nan,
    index=models,
    columns=models
)

for model_a in models:
    for model_b in models:

        valid = (
            prediction_matrix[model_a].notna()
            & prediction_matrix[model_b].notna()
        )

        if valid.any():
            agreement.loc[model_a, model_b] = (
                prediction_matrix.loc[valid, model_a]
                == prediction_matrix.loc[valid, model_b]
            ).mean() * 100

print("\nMODEL AGREEMENT MATRIX (%)")
print(agreement.round(2).to_string())

agreement.to_csv(
    REPORT_DIR / "model_agreement_matrix.csv"
)

labeled = verified[
    verified["actual"] != "UNKNOWN"
].copy()

labeled["correct"] = (
    labeled["actual"] == labeled["prediction"]
)

accuracy = (
    labeled.groupby("model")["correct"].mean() * 100
)

sample_counts = labeled.groupby("model").size()

timing = df.groupby("model")["inference_time_ms"].agg(
    ["mean", "median", "min", "max"]
)

print("\nPRELIMINARY ACCURACY")

for model, value in accuracy.items():
    print(
        f"{model}: {value:.2f}% "
        f"({sample_counts[model]} labeled images)"
    )

print("\nINFERENCE TIME SUMMARY (ms)")
print(timing.round(2).to_string())

timing.to_csv(
    REPORT_DIR / "model_inference_timing.csv"
)

accuracy_report = pd.DataFrame({
    "accuracy_percent": accuracy,
    "labeled_images": sample_counts
})

accuracy_report.to_csv(
    REPORT_DIR / "preliminary_model_accuracy.csv"
)

fig, ax = plt.subplots(figsize=(10, 7))

values = score_matrix.to_numpy() * 100

heatmap = ax.imshow(
    values,
    cmap="RdYlGn_r",
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(range(len(score_matrix.columns)))
ax.set_xticklabels(
    score_matrix.columns,
    rotation=20,
    ha="right"
)

ax.set_yticks(range(len(score_matrix.index)))
ax.set_yticklabels(score_matrix.index)

for i in range(values.shape[0]):
    for j in range(values.shape[1]):

        value = values[i, j]

        if np.isfinite(value):
            ax.text(
                j,
                i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color="black"
            )

fig.colorbar(
    heatmap,
    ax=ax,
    label="Manipulation Score (%)"
)

ax.set_title("Multi-Model Manipulation Score Heatmap")

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "model_score_heatmap.png",
    dpi=150
)

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(score_matrix.index))
width = 0.8 / len(models)

for i, model in enumerate(models):

    offset = (i - (len(models) - 1) / 2) * width

    ax.bar(
        x + offset,
        score_matrix[model] * 100,
        width,
        label=model
    )

ax.axhline(
    50,
    linestyle="--",
    color="black",
    label="Decision Threshold"
)

ax.set_xticks(x)
ax.set_xticklabels(
    score_matrix.index,
    rotation=30,
    ha="right"
)

ax.set_ylabel("Manipulation Score (%)")
ax.set_ylim(0, 110)
ax.set_title("Model-wise Prediction Score Comparison")
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "model_prediction_comparison.png",
    dpi=150
)

fig, ax = plt.subplots(figsize=(8, 6))

matrix = agreement.to_numpy()

heatmap = ax.imshow(
    matrix,
    cmap="Blues",
    vmin=0,
    vmax=100
)

ax.set_xticks(range(len(models)))
ax.set_yticks(range(len(models)))

ax.set_xticklabels(
    models,
    rotation=30,
    ha="right"
)

ax.set_yticklabels(models)

for i in range(len(models)):
    for j in range(len(models)):

        value = matrix[i, j]

        if np.isfinite(value):
            ax.text(
                j,
                i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color="white" if value > 60 else "black"
            )

fig.colorbar(
    heatmap,
    ax=ax,
    label="Agreement (%)"
)

ax.set_title("Model Agreement Matrix")

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "model_agreement_heatmap.png",
    dpi=150
)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    timing.index,
    timing["median"],
    color="steelblue"
)

ax.bar_label(bars, fmt="%.2f ms", padding=3)

ax.set_ylabel("Median Inference Time (ms)")
ax.set_title("Model Inference Time Comparison")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.3)
ax.margins(y=0.15)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "model_inference_comparison.png",
    dpi=150
)

if not accuracy.empty:

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        accuracy.index,
        accuracy.values,
        color="seagreen"
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=3)

    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Preliminary Accuracy on Labeled Test Images")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "model_accuracy_comparison.png",
        dpi=150
    )

print("\n" + "=" * 70)
print("COMPARISON SUMMARY")
print("=" * 70)

print("Total Records:", len(df))
print("Standardized Records:", len(verified))
print("Compared Models:", len(models))
print("Labeled Images:", labeled["image"].nunique())
print("Reports Saved:", REPORT_DIR)

assert len(verified) > 0
assert not score_matrix.empty

print("\nMODEL COMPARISON TEST PASSED")

plt.show()