import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    balanced_accuracy_score
)

from multi_model_inference import MultiModelInferenceEngine

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports"

MANIFEST_PATH = REPORT_DIR / "validated_dataset_manifest.csv"

MODEL_KEYS = [
    "vit_baseline",
    "vit_v2",
    "siglip"
]

DECISION_THRESHOLD = 0.5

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

all_predictions = []
model_metrics = []
failures = []

total_start = time.perf_counter()

print("=" * 70)
print("AUTOMATED MULTI-MODEL EVALUATION")
print("=" * 70)

print("Dataset Images:", len(df))
print("Models:", len(MODEL_KEYS))
print("Expected Predictions:", len(df) * len(MODEL_KEYS))

for model_key in MODEL_KEYS:

    print("\n" + "=" * 70)
    print("Evaluating Model:", model_key)
    print("=" * 70)

    engine = MultiModelInferenceEngine(model_key)

    model_predictions = []

    model_start = time.perf_counter()

    try:

        engine.load()

        warmup_path = BASE_DIR / df.iloc[0]["local_path"]

        with Image.open(warmup_path) as source:
            warmup_image = source.convert("RGB")

        for _ in range(3):
            engine.predict(warmup_image)

        print("GPU Warm-up Completed")

        for index, row in df.iterrows():

            try:

                image_path = BASE_DIR / row["local_path"]

                with Image.open(image_path) as source:
                    image = source.convert("RGB")

                result = engine.predict(image)

                if result["status"] != "SUCCESS":
                    raise RuntimeError("Prediction not standardized")

                actual = int(row["numeric_label"])

                fake_score = float(
                    result["manipulated_score"]
                )

                real_score = float(
                    result["real_score"]
                )

                if not np.isfinite(fake_score):
                    raise ValueError("Invalid manipulation score")

                if not 0 <= fake_score <= 1:
                    raise ValueError("Score outside valid range")

                prediction = int(
                    fake_score >= DECISION_THRESHOLD
                )

                record = {
                    "model": model_key,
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
                    "correct": actual == prediction
                }

                model_predictions.append(record)

                all_predictions.append(record)

                if (
                    (index + 1) % 20 == 0
                    or index + 1 == len(df)
                ):

                    running_accuracy = np.mean([
                        item["correct"]
                        for item in model_predictions
                    ])

                    print(
                        f"[{index + 1}/{len(df)}] "
                        f"Running Accuracy: "
                        f"{running_accuracy:.2%}"
                    )

            except Exception as error:

                failures.append({
                    "model": model_key,
                    "image": row["filename"],
                    "error": str(error)
                })

                print("FAILED:", row["filename"], error)

        if len(model_predictions) != len(df):
            print("Incomplete evaluation:", model_key)
            continue

        predictions_df = pd.DataFrame(
            model_predictions
        )

        y_true = predictions_df["actual"].to_numpy()

        y_pred = predictions_df["prediction"].to_numpy()

        y_score = predictions_df["fake_score"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        specificity = tn / (tn + fp)

        false_positive_rate = fp / (fp + tn)

        false_negative_rate = fn / (fn + tp)

        metrics = {
            "model": model_key,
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
            "specificity": float(specificity),
            "roc_auc": float(
                roc_auc_score(y_true, y_score)
            ),
            "false_positive_rate": float(
                false_positive_rate
            ),
            "false_negative_rate": float(
                false_negative_rate
            ),
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "mean_inference_ms": float(
                predictions_df["inference_ms"].mean()
            ),
            "median_inference_ms": float(
                predictions_df["inference_ms"].median()
            ),
            "evaluation_seconds": (
                time.perf_counter() - model_start
            )
        }

        model_metrics.append(metrics)

        print("\nMODEL EVALUATION RESULTS")

        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(f"Precision: {metrics['precision']:.2%}")
        print(f"Recall: {metrics['recall']:.2%}")
        print(f"F1-score: {metrics['f1_score']:.2%}")
        print(f"Specificity: {metrics['specificity']:.2%}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

        print("True Positives:", tp)
        print("True Negatives:", tn)
        print("False Positives:", fp)
        print("False Negatives:", fn)

        print(
            f"Median Inference: "
            f"{metrics['median_inference_ms']:.2f} ms"
        )

    except Exception as error:

        failures.append({
            "model": model_key,
            "error": str(error)
        })

        print("MODEL ERROR:", error)

    finally:

        engine.unload()

predictions_df = pd.DataFrame(all_predictions)

metrics_df = pd.DataFrame(model_metrics)

predictions_df.to_csv(
    REPORT_DIR / "benchmark_predictions.csv",
    index=False
)

metrics_df.to_csv(
    REPORT_DIR / "benchmark_metrics.csv",
    index=False
)

summary = {
    "dataset": "DeepGuard",
    "dataset_revision": str(df.iloc[0]["revision"]),
    "total_images": len(df),
    "total_models": len(MODEL_KEYS),
    "expected_predictions": len(df) * len(MODEL_KEYS),
    "completed_predictions": len(all_predictions),
    "completed_models": len(model_metrics),
    "decision_threshold": DECISION_THRESHOLD,
    "warmup_iterations": 3,
    "metrics": model_metrics,
    "failures": failures,
    "total_evaluation_seconds": (
        time.perf_counter() - total_start
    )
}

with open(
    REPORT_DIR / "benchmark_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("FINAL MODEL EVALUATION SUMMARY")
print("=" * 70)

if not metrics_df.empty:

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
            "f1_score",
            ascending=False
        )
        .round(4)
        .to_string(index=False)
    )

print("\nExpected Predictions:", summary["expected_predictions"])
print("Completed Predictions:", len(all_predictions))
print("Completed Models:", len(model_metrics))
print("Failures:", len(failures))

print(
    f"Total Evaluation Time: "
    f"{summary['total_evaluation_seconds']:.2f} seconds"
)

print("Reports Saved:", REPORT_DIR)

if (
    len(all_predictions) == len(df) * len(MODEL_KEYS)
    and len(model_metrics) == len(MODEL_KEYS)
    and not failures
):

    print("\nMODEL EVALUATION TEST PASSED")

else:

    print("\nMODEL EVALUATION INCOMPLETE")