import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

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

from community_forensics import CommunityForensicsDetector

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"

MANIFEST_PATH = REPORT_DIR / "validated_dataset_manifest.csv"

DECISION_THRESHOLD = 0.5

MODEL_KEY = "community_forensics"

df = pd.read_csv(MANIFEST_PATH)

if len(df) != 200:
    raise ValueError("Expected 200 validated images")

if df["numeric_label"].value_counts().to_dict() != {0: 100, 1: 100}:
    raise ValueError("Unexpected class distribution")

if not df["sha256"].is_unique:
    raise ValueError("Duplicate image hashes found")

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

detector = CommunityForensicsDetector()

records = []
failures = []

start_time = time.perf_counter()

print("=" * 70)
print("COMMUNITYFORENSICS BENCHMARK EVALUATION")
print("=" * 70)

print("Dataset Images:", len(df))
print("Decision Threshold:", DECISION_THRESHOLD)

try:

    detector.load()

    warmup_path = BASE_DIR / df.iloc[0]["local_path"]

    with Image.open(warmup_path) as source:
        warmup_image = source.convert("RGB")

    for _ in range(3):
        detector.predict(warmup_image)

    print("GPU Warm-up Completed")

    for index, row in df.iterrows():

        try:

            image_path = BASE_DIR / row["local_path"]

            with Image.open(image_path) as source:
                image = source.convert("RGB")

            result = detector.predict(image)

            if result["status"] != "SUCCESS":
                raise RuntimeError("Prediction failed")

            fake_score = float(
                result["manipulated_score"]
            )

            real_score = float(
                result["real_score"]
            )

            if not np.isfinite(fake_score):
                raise ValueError("Non-finite model score")

            if not 0 <= fake_score <= 1:
                raise ValueError("Invalid model score")

            actual = int(row["numeric_label"])

            prediction = int(
                fake_score >= DECISION_THRESHOLD
            )

            record = {
                "model": MODEL_KEY,
                "filename": row["filename"],
                "source_path": row["source_path"],
                "sha256": row["sha256"],
                "actual": actual,
                "prediction": prediction,
                "actual_label": (
                    "FAKE" if actual == 1 else "REAL"
                ),
                "predicted_label": (
                    "FAKE" if prediction == 1 else "REAL"
                ),
                "real_score": real_score,
                "fake_score": fake_score,
                "confidence": max(
                    real_score,
                    fake_score
                ),
                "inference_ms": result[
                    "inference_time_ms"
                ],
                "correct": actual == prediction,
                "logit": result["logit"]
            }

            records.append(record)

            if (
                (index + 1) % 20 == 0
                or index + 1 == len(df)
            ):

                running_accuracy = np.mean([
                    item["correct"]
                    for item in records
                ])

                print(
                    f"[{index + 1}/{len(df)}] "
                    f"Running Accuracy: "
                    f"{running_accuracy:.2%}"
                )

        except Exception as error:

            failures.append({
                "filename": row["filename"],
                "error": str(error)
            })

            print(
                "FAILED:",
                row["filename"],
                error
            )

finally:

    detector.unload()

predictions_df = pd.DataFrame(records)

predictions_df.to_csv(
    REPORT_DIR / "community_forensics_predictions.csv",
    index=False
)

with open(
    REPORT_DIR / "community_forensics_failures.json",
    "w"
) as file:

    json.dump(failures, file, indent=4)

if len(records) != len(df) or failures:
    raise RuntimeError(
        "Incomplete CommunityForensics evaluation"
    )

y_true = predictions_df["actual"].to_numpy()

y_pred = predictions_df["prediction"].to_numpy()

y_score = predictions_df["fake_score"].to_numpy()

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

high_confidence_errors = predictions_df[
    (~predictions_df["correct"])
    & (predictions_df["confidence"] >= 0.90)
]

metrics = {
    "model": MODEL_KEY,
    "evaluated_images": len(predictions_df),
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
    "false_positive_rate": float(
        fp / (fp + tn)
    ),
    "false_negative_rate": float(
        fn / (fn + tp)
    ),
    "true_positives": int(tp),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "high_confidence_errors": len(
        high_confidence_errors
    ),
    "mean_inference_ms": float(
        predictions_df["inference_ms"].mean()
    ),
    "median_inference_ms": float(
        predictions_df["inference_ms"].median()
    ),
    "evaluation_seconds": (
        time.perf_counter() - start_time
    )
}

metrics_df = pd.DataFrame([metrics])

metrics_df.to_csv(
    REPORT_DIR / "community_forensics_metrics.csv",
    index=False
)

with open(
    REPORT_DIR / "community_forensics_summary.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

print("\n" + "=" * 70)
print("COMMUNITYFORENSICS EVALUATION RESULTS")
print("=" * 70)

print(f"Accuracy: {metrics['accuracy']:.2%}")
print(f"Precision: {metrics['precision']:.2%}")
print(f"Recall: {metrics['recall']:.2%}")
print(f"F1-score: {metrics['f1_score']:.2%}")
print(f"Specificity: {metrics['specificity']:.2%}")
print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
print(f"Average Precision: {metrics['average_precision']:.4f}")

print("\nTrue Positives:", tp)
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)

print(
    "High-Confidence Errors:",
    metrics["high_confidence_errors"]
)

print(
    f"Median Inference: "
    f"{metrics['median_inference_ms']:.2f} ms"
)

print(
    f"Evaluation Time: "
    f"{metrics['evaluation_seconds']:.2f} seconds"
)

previous_metrics = pd.read_csv(
    REPORT_DIR / "benchmark_metrics.csv"
)

previous_predictions = pd.read_csv(
    REPORT_DIR / "benchmark_predictions.csv"
)

expected_hashes = set(df["sha256"])

for model, group in previous_predictions.groupby("model"):

    if len(group) != len(df):
        raise ValueError(
            f"Incomplete previous benchmark: {model}"
        )

    if set(group["sha256"]) != expected_hashes:
        raise ValueError(
            f"Dataset mismatch: {model}"
        )

    previous_labels = group.set_index("sha256")["actual"]

    current_labels = df.set_index("sha256")["numeric_label"]

    if not previous_labels.sort_index().equals(
        current_labels.sort_index()
    ):
        raise ValueError(
            f"Ground-truth mismatch: {model}"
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

if combined_predictions.duplicated(
    ["model", "sha256"]
).any():
    raise ValueError("Duplicate benchmark predictions")

assert len(combined_predictions) == 800
assert len(combined_metrics) == 4

combined_predictions.to_csv(
    REPORT_DIR / "four_model_benchmark_predictions.csv",
    index=False
)

combined_metrics.to_csv(
    REPORT_DIR / "four_model_benchmark_metrics.csv",
    index=False
)

columns = [
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "median_inference_ms"
]

print("\n" + "=" * 70)
print("FOUR-MODEL BENCHMARK COMPARISON")
print("=" * 70)

print(
    combined_metrics[columns]
    .sort_values(
        "f1_score",
        ascending=False
    )
    .round(4)
    .to_string(index=False)
)

print("\nTotal Models:", len(combined_metrics))

print(
    "Total Predictions:",
    len(combined_predictions)
)

print("Failed Predictions:", len(failures))
print("Reports Saved:", REPORT_DIR)

print("\nFOUR-MODEL BENCHMARK TEST PASSED")