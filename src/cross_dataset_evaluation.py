import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"

MANIFEST_PATH = (
    REPORT_DIR / "stylegan_validated_manifest.csv"
)

THRESHOLD = 0.5

MODEL_IDS = {
    "community_forensics":
        "buildborderless/CommunityForensics-DeepfakeDet-ViT",
    "vit_baseline":
        "dima806/deepfake_vs_real_image_detection",
    "vit_v2":
        "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "siglip":
        "prithivMLmods/AI-vs-Deepfake-vs-Real-Siglip2"
}

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def synchronize():

    if device.type == "cuda":
        torch.cuda.synchronize()

    elif device.type == "mps":
        torch.mps.synchronize()


def clear_memory():

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    elif device.type == "mps":
        torch.mps.empty_cache()


def get_scores(model_key, logits, labels):

    if model_key == "community_forensics":

        fake_score = torch.sigmoid(
            logits.reshape(-1)[0]
        ).item()

        return 1 - fake_score, fake_score

    probabilities = torch.softmax(
        logits,
        dim=-1
    )[0].cpu().tolist()

    label_scores = {
        str(labels[index]).lower().strip(): score
        for index, score in enumerate(probabilities)
    }

    if model_key == "vit_baseline":

        return (
            label_scores["real"],
            label_scores["fake"]
        )

    if model_key == "vit_v2":

        return (
            label_scores["realism"],
            label_scores["deepfake"]
        )

    if model_key == "siglip":

        real_score = label_scores["real"]

        fake_score = (
            label_scores["ai"]
            + label_scores["deepfake"]
        )

        return real_score, fake_score

    raise ValueError(f"Unsupported model: {model_key}")


def predict(image, model_key, model, processor):

    synchronize()

    start = time.perf_counter()

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        logits = model(**inputs).logits

    real_score, fake_score = get_scores(
        model_key,
        logits,
        model.config.id2label
    )

    synchronize()

    inference_ms = (
        time.perf_counter() - start
    ) * 1000

    if not np.isfinite(fake_score):
        raise ValueError("Non-finite prediction")

    if not 0 <= fake_score <= 1:
        raise ValueError("Invalid fake score")

    if not np.isclose(
        real_score + fake_score,
        1.0,
        atol=1e-5
    ):
        raise ValueError("Invalid score distribution")

    return {
        "real_score": float(real_score),
        "fake_score": float(fake_score),
        "prediction": int(fake_score >= THRESHOLD),
        "confidence": float(
            max(real_score, fake_score)
        ),
        "inference_ms": inference_ms
    }


def calculate_metrics(model_key, records):

    frame = pd.DataFrame(records)

    y_true = frame["actual"].to_numpy()

    y_pred = frame["prediction"].to_numpy()

    y_score = frame["fake_score"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    high_confidence_errors = (
        (frame["actual"] != frame["prediction"])
        & (frame["confidence"] >= 0.90)
    ).sum()

    return {
        "dataset": "stylegan",
        "model": model_key,
        "evaluated_images": len(frame),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "specificity": float(
            tn / (tn + fp)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_score)
        ),
        "average_precision": float(
            average_precision_score(y_true, y_score)
        ),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "high_confidence_errors": int(
            high_confidence_errors
        ),
        "mean_inference_ms": float(
            frame["inference_ms"].mean()
        ),
        "median_inference_ms": float(
            frame["inference_ms"].median()
        )
    }


df = pd.read_csv(MANIFEST_PATH)

assert len(df) == 400

assert df["sha256"].is_unique

assert df["numeric_label"].value_counts().to_dict() == {
    0: 200,
    1: 200
}

assert df["validation_status"].eq("VALID").all()

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

all_predictions = []

all_metrics = []

failures = []

evaluation_start = time.perf_counter()

print("=" * 70)
print("CROSS-DATASET FOUR-MODEL EVALUATION")
print("=" * 70)

print("Dataset: StyleGAN")
print("Device:", device)
print("Images:", len(df))
print("Models:", len(MODEL_IDS))

print(
    "Expected Predictions:",
    len(df) * len(MODEL_IDS)
)

for model_key, model_id in MODEL_IDS.items():

    print("\n" + "=" * 70)
    print("Evaluating:", model_key)
    print("=" * 70)

    model = None
    processor = None
    model_records = []

    try:

        processor = AutoImageProcessor.from_pretrained(
            model_id
        )

        model = (
            AutoModelForImageClassification
            .from_pretrained(model_id)
            .to(device)
        )

        model.eval()

        print("Model Loaded:", model_id)

        print(
            "Labels:",
            model.config.id2label
        )

        warmup_path = (
            BASE_DIR / df.iloc[0]["local_path"]
        )

        with Image.open(warmup_path) as source:

            warmup_image = source.convert("RGB")

        for _ in range(3):

            predict(
                warmup_image,
                model_key,
                model,
                processor
            )

        print("GPU Warm-up Completed")

        for index, row in df.iterrows():

            try:

                path = BASE_DIR / row["local_path"]

                with Image.open(path) as source:

                    image = source.convert("RGB")

                result = predict(
                    image,
                    model_key,
                    model,
                    processor
                )

                actual = int(row["numeric_label"])

                prediction = result["prediction"]

                record = {
                    "dataset": "stylegan",
                    "model": model_key,
                    "filename": row["filename"],
                    "sha256": row["sha256"],
                    "actual": actual,
                    "prediction": prediction,
                    "actual_label": (
                        "FAKE" if actual else "REAL"
                    ),
                    "predicted_label": (
                        "FAKE" if prediction else "REAL"
                    ),
                    "real_score": result["real_score"],
                    "fake_score": result["fake_score"],
                    "confidence": result["confidence"],
                    "inference_ms": result["inference_ms"],
                    "correct": actual == prediction
                }

                model_records.append(record)

                all_predictions.append(record)

                if (
                    (index + 1) % 50 == 0
                    or index + 1 == len(df)
                ):

                    running_accuracy = np.mean([
                        item["correct"]
                        for item in model_records
                    ])

                    print(
                        f"[{index + 1}/{len(df)}] "
                        f"Running Accuracy: "
                        f"{running_accuracy:.2%}"
                    )

            except Exception as error:

                failures.append({
                    "model": model_key,
                    "filename": row["filename"],
                    "error": str(error)
                })

                print(
                    "FAILED:",
                    row["filename"],
                    error
                )

        if len(model_records) != len(df):

            raise RuntimeError(
                "Incomplete model evaluation"
            )

        metrics = calculate_metrics(
            model_key,
            model_records
        )

        all_metrics.append(metrics)

        print("\nMODEL RESULTS")

        for key, value in metrics.items():

            if isinstance(value, float):

                print(f"{key}: {value:.4f}")

            else:

                print(f"{key}: {value}")

    except Exception as error:

        failures.append({
            "model": model_key,
            "error": str(error)
        })

        print("MODEL FAILED:", error)

    finally:

        del model
        del processor

        clear_memory()

predictions_df = pd.DataFrame(all_predictions)

metrics_df = pd.DataFrame(all_metrics)

predictions_df.to_csv(
    REPORT_DIR / "stylegan_benchmark_predictions.csv",
    index=False
)

metrics_df.to_csv(
    REPORT_DIR / "stylegan_benchmark_metrics.csv",
    index=False
)

with open(
    REPORT_DIR / "stylegan_benchmark_failures.json",
    "w"
) as file:

    json.dump(failures, file, indent=4)

assert len(predictions_df) == 1600

assert len(metrics_df) == 4

assert not failures

assert not predictions_df.duplicated(
    ["model", "sha256"]
).any()

for model_key, group in predictions_df.groupby("model"):

    assert len(group) == 400

    assert set(group["sha256"]) == set(df["sha256"])

previous_metrics = pd.read_csv(
    REPORT_DIR / "four_model_benchmark_metrics.csv"
)

previous_metrics["dataset"] = "deepguard"

previous_predictions = pd.read_csv(
    REPORT_DIR / "four_model_benchmark_predictions.csv"
)

previous_predictions["dataset"] = "deepguard"

assert len(previous_predictions) == 800

assert len(previous_metrics) == 4

assert set(previous_metrics["model"]) == set(MODEL_IDS)

assert not set(
    previous_predictions["sha256"]
).intersection(
    predictions_df["sha256"]
)

combined_predictions = pd.concat(
    [
        previous_predictions,
        predictions_df
    ],
    ignore_index=True
)

combined_metrics = pd.concat(
    [
        previous_metrics,
        metrics_df
    ],
    ignore_index=True
)

assert len(combined_predictions) == 2400

assert len(combined_metrics) == 8

combined_predictions.to_csv(
    REPORT_DIR / "cross_dataset_predictions.csv",
    index=False
)

combined_metrics.to_csv(
    REPORT_DIR / "cross_dataset_metrics.csv",
    index=False
)

comparison = combined_metrics.pivot(
    index="model",
    columns="dataset",
    values=[
        "accuracy",
        "f1_score",
        "roc_auc"
    ]
)

comparison.columns = [
    f"{metric}_{dataset}"
    for metric, dataset in comparison.columns
]

comparison["mean_dataset_accuracy"] = (
    comparison["accuracy_deepguard"]
    + comparison["accuracy_stylegan"]
) / 2

comparison["mean_dataset_f1"] = (
    comparison["f1_score_deepguard"]
    + comparison["f1_score_stylegan"]
) / 2

comparison["mean_dataset_auc"] = (
    comparison["roc_auc_deepguard"]
    + comparison["roc_auc_stylegan"]
) / 2

comparison["accuracy_change"] = (
    comparison["accuracy_stylegan"]
    - comparison["accuracy_deepguard"]
)

comparison["worst_dataset_accuracy"] = (
    comparison[
        [
            "accuracy_deepguard",
            "accuracy_stylegan"
        ]
    ].min(axis=1)
)

comparison = comparison.sort_values(
    "mean_dataset_auc",
    ascending=False
)

comparison.to_csv(
    REPORT_DIR / "cross_dataset_model_ranking.csv"
)

print("\n" + "=" * 70)
print("STYLEGAN BENCHMARK SUMMARY")
print("=" * 70)

columns = [
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "median_inference_ms"
]

print(
    metrics_df[columns]
    .sort_values(
        "roc_auc",
        ascending=False
    )
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("CROSS-DATASET MODEL RANKING")
print("=" * 70)

print(
    comparison.round(4).to_string()
)

print("\n" + "=" * 70)
print("FINAL EVALUATION SUMMARY")
print("=" * 70)

print("Evaluation Datasets: 2")
print("Total Unique Images: 600")
print("Total Models: 4")
print("Previous Predictions: 800")
print("New Predictions:", len(predictions_df))

print(
    "Combined Predictions:",
    len(combined_predictions)
)

print("Failures:", len(failures))

print(
    f"Evaluation Time: "
    f"{time.perf_counter() - evaluation_start:.2f} seconds"
)

print("Reports Saved:", REPORT_DIR)

print("\nCROSS-DATASET EVALUATION TEST PASSED")