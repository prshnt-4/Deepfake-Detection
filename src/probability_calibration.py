from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "outputs" / "reports" / "calibration"

VISUAL_DIR = REPORT_DIR / "probability_visualizations"

MODEL_DIR = BASE_DIR / "models" / "calibration"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "community_forensics"

EPSILON = 1e-7

N_BINS = 10

calibration = pd.read_csv(
    REPORT_DIR / "calibration_predictions.csv"
)

validation = pd.read_csv(
    REPORT_DIR / "validation_predictions.csv"
)

assert len(calibration) == 240

assert len(validation) == 180

for frame, split in [
    (calibration, "calibration"),
    (validation, "validation")
]:

    assert frame["model"].eq(MODEL).all()

    assert frame["sha256"].is_unique

    assert frame["actual"].isin([0, 1]).all()

    assert frame["fake_score"].between(0, 1).all()

    assert frame["split"].eq(split).all()

assert not set(
    calibration["sha256"]
).intersection(
    validation["sha256"]
)

y_calibration = calibration["actual"].to_numpy()

p_calibration = calibration["fake_score"].to_numpy()

y_validation = validation["actual"].to_numpy()

p_validation = validation["fake_score"].to_numpy()


def probability_to_logit(probabilities):

    probabilities = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )

    return np.log(
        probabilities / (1 - probabilities)
    ).reshape(-1, 1)


def expected_calibration_error(
    actual,
    probabilities,
    n_bins=10
):

    edges = np.linspace(
        0,
        1,
        n_bins + 1
    )

    total = len(actual)

    ece = 0.0

    records = []

    for i in range(n_bins):

        lower = edges[i]

        upper = edges[i + 1]

        if i == n_bins - 1:

            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )

        else:

            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        count = int(mask.sum())

        if count == 0:

            continue

        mean_probability = float(
            probabilities[mask].mean()
        )

        actual_fraction = float(
            actual[mask].mean()
        )

        gap = abs(
            actual_fraction - mean_probability
        )

        ece += (count / total) * gap

        records.append({
            "bin_lower": float(lower),
            "bin_upper": float(upper),
            "count": count,
            "mean_probability": mean_probability,
            "actual_fraction": actual_fraction,
            "calibration_gap": float(gap)
        })

    return float(ece), records


def evaluate_probabilities(
    actual,
    probabilities
):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    clipped = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    ).ravel()

    ece, bins = expected_calibration_error(
        actual,
        probabilities,
        N_BINS
    )

    metrics = {
        "brier_score": float(
            brier_score_loss(actual, probabilities)
        ),
        "log_loss": float(
            log_loss(
                actual,
                clipped,
                labels=[0, 1]
            )
        ),
        "ece": ece,
        "roc_auc": float(
            roc_auc_score(actual, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                actual,
                probabilities
            )
        ),
        "accuracy": float(
            accuracy_score(actual, predictions)
        ),
        "precision": float(
            precision_score(
                actual,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                actual,
                predictions,
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                actual,
                predictions,
                zero_division=0
            )
        ),
        "specificity": float(
            tn / (tn + fp)
        ),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn)
    }

    return metrics, bins


print("=" * 70)
print("PROBABILITY CALIBRATION")
print("=" * 70)

print("Model:", MODEL)

print("Calibration Images:", len(calibration))

print("Validation Images:", len(validation))

print("Test Images Used: 0")

print("\nFitting Platt Scaling...")

platt = LogisticRegression(
    random_state=42,
    max_iter=2000
)

platt.fit(
    probability_to_logit(p_calibration),
    y_calibration
)

p_platt = platt.predict_proba(
    probability_to_logit(p_validation)
)[:, 1]

print("Platt Scaling Completed")

print("\nFitting Isotonic Regression...")

isotonic = IsotonicRegression(
    increasing=True,
    out_of_bounds="clip",
    y_min=0,
    y_max=1
)

isotonic.fit(
    p_calibration,
    y_calibration
)

p_isotonic = isotonic.predict(
    p_validation
)

print("Isotonic Regression Completed")

methods = {
    "uncalibrated": p_validation,
    "platt": p_platt,
    "isotonic": p_isotonic
}

results = []

bin_records = []

for method, probabilities in methods.items():

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    metrics, bins = evaluate_probabilities(
        y_validation,
        probabilities
    )

    results.append({
        "method": method,
        **metrics
    })

    for row in bins:

        bin_records.append({
            "method": method,
            **row
        })

    print("\n" + "=" * 70)

    print("METHOD:", method.upper())

    print("=" * 70)

    for key, value in metrics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

results_df = pd.DataFrame(results)

ranked = results_df.sort_values(
    ["brier_score", "log_loss", "ece"],
    ascending=True
)

best_method = str(
    ranked.iloc[0]["method"]
)

print("\n" + "=" * 70)
print("CALIBRATION PERFORMANCE COMPARISON")
print("=" * 70)

print(
    ranked[
        [
            "method",
            "brier_score",
            "log_loss",
            "ece",
            "roc_auc",
            "accuracy",
            "f1_score"
        ]
    ].round(6).to_string(index=False)
)

dataset_records = []

for dataset in sorted(
    validation["dataset"].unique()
):

    mask = validation["dataset"].eq(
        dataset
    ).to_numpy()

    for method, probabilities in methods.items():

        metrics, _ = evaluate_probabilities(
            y_validation[mask],
            probabilities[mask]
        )

        dataset_records.append({
            "dataset": dataset,
            "method": method,
            "images": int(mask.sum()),
            **metrics
        })

dataset_results = pd.DataFrame(
    dataset_records
)

print("\n" + "=" * 70)
print("DATASET-WISE CALIBRATION")
print("=" * 70)

print(
    dataset_results[
        [
            "dataset",
            "method",
            "brier_score",
            "log_loss",
            "ece",
            "roc_auc",
            "accuracy"
        ]
    ].round(6).to_string(index=False)
)

predictions_df = validation.copy()

for method, probabilities in methods.items():

    predictions_df[
        f"{method}_probability"
    ] = probabilities

    predictions_df[
        f"{method}_prediction"
    ] = (
        probabilities >= 0.5
    ).astype(int)

results_df.to_csv(
    REPORT_DIR / "probability_calibration_metrics.csv",
    index=False
)

dataset_results.to_csv(
    REPORT_DIR / "dataset_calibration_metrics.csv",
    index=False
)

predictions_df.to_csv(
    REPORT_DIR / "calibrated_validation_predictions.csv",
    index=False
)

pd.DataFrame(bin_records).to_csv(
    REPORT_DIR / "calibration_bins.csv",
    index=False
)

joblib.dump(
    platt,
    MODEL_DIR / "platt_scaler.joblib"
)

joblib.dump(
    isotonic,
    MODEL_DIR / "isotonic_regressor.joblib"
)

fig, ax = plt.subplots(
    figsize=(9, 8)
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

for method, probabilities in methods.items():

    fraction_positive, mean_predicted = (
        calibration_curve(
            y_validation,
            probabilities,
            n_bins=N_BINS,
            strategy="uniform"
        )
    )

    ax.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        linewidth=2,
        label=method.title()
    )

ax.set_xlabel("Mean Predicted Fake Probability")

ax.set_ylabel("Observed Fake Fraction")

ax.set_title(
    "CommunityForensics Reliability Diagram"
)

ax.set_xlim(0, 1)

ax.set_ylim(0, 1)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "reliability_diagram.png",
    dpi=200
)

grid = np.linspace(
    0,
    1,
    1000
)

grid_platt = platt.predict_proba(
    probability_to_logit(grid)
)[:, 1]

grid_isotonic = isotonic.predict(grid)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

ax.plot(
    grid,
    grid,
    linestyle="--",
    label="Original Score"
)

ax.plot(
    grid,
    grid_platt,
    linewidth=2,
    label="Platt Scaling"
)

ax.plot(
    grid,
    grid_isotonic,
    linewidth=2,
    label="Isotonic Regression"
)

ax.set_xlabel("Original Fake Score")

ax.set_ylabel("Calibrated Fake Probability")

ax.set_title(
    "Probability Calibration Mapping"
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    VISUAL_DIR / "calibration_mapping.png",
    dpi=200
)

for metric, title in [
    ("brier_score", "Brier Score"),
    ("log_loss", "Log Loss"),
    ("ece", "Expected Calibration Error")
]:

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.bar(
        results_df["method"],
        results_df[metric]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_ylabel(title)

    ax.set_title(
        f"{title} Comparison — Lower Is Better"
    )

    ax.set_ylim(
        0,
        max(results_df[metric].max() * 1.20, 0.001)
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        VISUAL_DIR / f"{metric}_comparison.png",
        dpi=200
    )

for method, probabilities in methods.items():

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.hist(
        probabilities[y_validation == 0],
        bins=np.linspace(0, 1, 21),
        alpha=0.6,
        label="Actual Real"
    )

    ax.hist(
        probabilities[y_validation == 1],
        bins=np.linspace(0, 1, 21),
        alpha=0.6,
        label="Actual Fake"
    )

    ax.axvline(
        0.5,
        linestyle="--",
        label="Reference Threshold"
    )

    ax.set_xlabel("Fake Probability")

    ax.set_ylabel("Number of Images")

    ax.set_title(
        f"{method.title()} Probability Distribution"
    )

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        VISUAL_DIR / f"{method}_distribution.png",
        dpi=200
    )

baseline = results_df[
    results_df["method"] == "uncalibrated"
].iloc[0]

selected = ranked.iloc[0]

report = {
    "model": MODEL,
    "calibration_images": len(calibration),
    "validation_images": len(validation),
    "test_images_used": 0,
    "selection_metric": "brier_score",
    "selected_method": best_method,
    "platt_coefficient": float(
        platt.coef_[0][0]
    ),
    "platt_intercept": float(
        platt.intercept_[0]
    ),
    "isotonic_thresholds": len(
        isotonic.X_thresholds_
    ),
    "logit_clipping_epsilon": EPSILON,
    "ece_bins": N_BINS,
    "baseline_brier_score": float(
        baseline["brier_score"]
    ),
    "selected_brier_score": float(
        selected["brier_score"]
    ),
    "brier_score_reduction": float(
        baseline["brier_score"]
        - selected["brier_score"]
    ),
    "results": results,
    "test_subset_used": False
}

with open(
    REPORT_DIR / "probability_calibration.json",
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

assert len(results) == 3

assert len(predictions_df) == 180

assert len(dataset_results) == 6

print("\n" + "=" * 70)
print("PROBABILITY CALIBRATION SUMMARY")
print("=" * 70)

print("Selected Method:", best_method.upper())

print(
    "Original Brier Score:",
    f"{baseline['brier_score']:.6f}"
)

print(
    "Selected Brier Score:",
    f"{selected['brier_score']:.6f}"
)

print(
    "Brier Score Reduction:",
    f"{report['brier_score_reduction']:.6f}"
)

print(
    "Original ECE:",
    f"{baseline['ece']:.6f}"
)

print(
    "Selected ECE:",
    f"{selected['ece']:.6f}"
)

print("Calibration Models Saved:", MODEL_DIR)

print("Reports Saved:", REPORT_DIR)

print("Visualizations Saved:", VISUAL_DIR)

print("Test Subset Used: False")

print("\nPROBABILITY CALIBRATION TEST PASSED")

plt.show()