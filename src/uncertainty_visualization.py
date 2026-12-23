import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "outputs" / "reports" / "calibration"

UNCERTAINTY_DIR = BASE_DIR / "uncertainty"

DUAL_DIR = BASE_DIR / "dual_threshold"

OUTPUT_DIR = BASE_DIR / "uncertainty_visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 120,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def load_data():
    predictions = pd.read_csv(
        DUAL_DIR / "dual_threshold_predictions.csv"
    )

    sweep = pd.read_csv(
        DUAL_DIR / "dual_threshold_sweep.csv"
    )

    datasets = pd.read_csv(
        DUAL_DIR / "dataset_dual_threshold_metrics.csv"
    )

    selective = pd.read_csv(
        UNCERTAINTY_DIR / "selective_classification.csv"
    )

    with open(
        DUAL_DIR / "dual_threshold_config.json"
    ) as file:
        config = json.load(file)

    if not predictions["split"].eq("validation").all():
        raise ValueError("Non-validation samples detected")

    if config["test_subset_used"]:
        raise ValueError("Test subset usage detected")

    return predictions, sweep, datasets, selective, config


def save_figure(filename):
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


def build_ranked_curve(df, method):
    ranked = df.sort_values(
        [method, "sha256"],
        ascending=[True, True]
    ).reset_index(drop=True)

    errors = (
        ranked["actual"]
        != ranked["calibrated_optimized_prediction"]
    ).astype(int).to_numpy()

    accepted = np.arange(1, len(ranked) + 1)

    cumulative_errors = np.cumsum(errors)

    total_errors = int(errors.sum())

    return pd.DataFrame({
        "coverage": accepted / len(ranked),
        "selective_risk": cumulative_errors / accepted,
        "selective_accuracy": 1 - cumulative_errors / accepted,
        "rejection_rate": 1 - accepted / len(ranked),
        "error_capture_rate": (
            (total_errors - cumulative_errors) / total_errors
        )
    })


def build_dual_frontier(sweep):
    frontier = (
        sweep.sort_values(
            ["coverage", "selective_risk"],
            ascending=[True, True]
        )
        .drop_duplicates("coverage")
        .sort_values("coverage")
        .reset_index(drop=True)
    )

    return frontier


def plot_risk_coverage(curves, frontier, config):
    plt.figure()

    for name, curve in curves.items():
        plt.plot(
            curve["coverage"] * 100,
            curve["selective_risk"] * 100,
            label=name,
            linewidth=2
        )

    plt.plot(
        frontier["coverage"] * 100,
        frontier["selective_risk"] * 100,
        label="Optimized Dual Threshold",
        linewidth=2.5,
        linestyle="--"
    )

    plt.scatter(
        config["metrics"]["coverage"] * 100,
        config["metrics"]["selective_risk"] * 100,
        s=100,
        marker="D",
        label="Selected Dual Threshold",
        zorder=5
    )

    plt.axvline(
        90,
        linestyle=":",
        label="90% Coverage Target"
    )

    plt.xlabel("Coverage (%)")
    plt.ylabel("Selective Risk (%)")
    plt.title("Risk-Coverage Analysis")
    plt.xlim(50, 101)
    plt.legend()

    save_figure("01_risk_coverage.png")


def plot_accuracy_coverage(curves, frontier):
    plt.figure()

    for name, curve in curves.items():
        plt.plot(
            curve["coverage"] * 100,
            curve["selective_accuracy"] * 100,
            linewidth=2,
            label=name
        )

    plt.plot(
        frontier["coverage"] * 100,
        frontier["selective_accuracy"] * 100,
        linestyle="--",
        linewidth=2.5,
        label="Optimized Dual Threshold"
    )

    plt.axhline(
        97,
        linestyle=":",
        label="97% Accuracy Target"
    )

    plt.axvline(90, linestyle=":")

    plt.xlabel("Coverage (%)")
    plt.ylabel("Selective Accuracy (%)")
    plt.title("Selective Accuracy vs Coverage")
    plt.xlim(50, 101)
    plt.legend()

    save_figure("02_accuracy_coverage.png")


def plot_error_capture(curves, frontier, config):
    plt.figure()

    for name, curve in curves.items():
        plt.plot(
            curve["rejection_rate"] * 100,
            curve["error_capture_rate"] * 100,
            linewidth=2,
            label=name
        )

    dual_capture = (
        config["baseline_errors"]
        - frontier["remaining_errors"]
    ) / config["baseline_errors"]

    plt.plot(
        frontier["rejection_rate"] * 100,
        dual_capture * 100,
        linestyle="--",
        linewidth=2.5,
        label="Optimized Dual Threshold"
    )

    plt.xlabel("Rejected Images (%)")
    plt.ylabel("Captured Errors (%)")
    plt.title("Error Capture Efficiency")
    plt.xlim(0, 50)
    plt.ylim(0, 105)
    plt.legend()

    save_figure("03_error_capture.png")


def plot_threshold_heatmap(sweep, config):
    eligible = sweep[
        sweep["coverage"] >= config["minimum_coverage"]
    ]

    plt.figure(figsize=(11, 7))

    scatter = plt.scatter(
        eligible["lower_threshold"],
        eligible["upper_threshold"],
        c=eligible["selective_accuracy"] * 100,
        s=18,
        cmap="viridis",
        alpha=0.8
    )

    plt.colorbar(
        scatter,
        label="Selective Accuracy (%)"
    )

    plt.scatter(
        config["lower_threshold"],
        config["upper_threshold"],
        marker="*",
        s=300,
        color="red",
        edgecolors="black",
        label="Selected Configuration"
    )

    plt.xlabel("Lower Threshold")
    plt.ylabel("Upper Threshold")
    plt.title("Dual Threshold Search: Coverage ≥ 90%")
    plt.legend()

    save_figure("04_threshold_heatmap.png")


def plot_probability_distribution(df, config):
    plt.figure(figsize=(11, 6))

    bins = np.linspace(0, 1, 31)

    for label, name in [(0, "Real"), (1, "Fake")]:
        values = df.loc[
            df["actual"] == label,
            "platt_probability"
        ]

        plt.hist(
            values,
            bins=bins,
            alpha=0.55,
            label=name
        )

    lower = config["lower_threshold"]
    upper = config["upper_threshold"]

    plt.axvspan(
        lower,
        upper,
        color="orange",
        alpha=0.15,
        label="Inconclusive Region"
    )

    plt.axvline(
        lower,
        linestyle="--",
        label=f"Lower = {lower:.4f}"
    )

    plt.axvline(
        upper,
        linestyle="--",
        label=f"Upper = {upper:.4f}"
    )

    plt.xlabel("Calibrated Fake Probability")
    plt.ylabel("Number of Images")
    plt.title("Probability Distribution and Rejection Region")
    plt.legend()

    save_figure("05_probability_distribution.png")


def plot_ternary_confusion_matrix(df):
    matrix = pd.crosstab(
        df["actual"],
        df["dual_threshold_prediction"]
    ).reindex(
        index=[0, 1],
        columns=[0, -1, 1],
        fill_value=0
    )

    values = matrix.to_numpy()

    plt.figure(figsize=(8, 5))

    plt.imshow(
        values,
        cmap="Blues"
    )

    plt.colorbar(label="Number of Images")

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            plt.text(
                j,
                i,
                str(values[i, j]),
                ha="center",
                va="center",
                fontsize=16,
                color=(
                    "white"
                    if values[i, j] > values.max() / 2
                    else "black"
                )
            )

    plt.xticks(
        [0, 1, 2],
        ["REAL", "INCONCLUSIVE", "FAKE"]
    )

    plt.yticks(
        [0, 1],
        ["REAL", "FAKE"]
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.title("Ternary Confusion Matrix")
    plt.grid(False)

    save_figure("06_ternary_confusion_matrix.png")


def plot_dataset_performance(datasets):
    positions = np.arange(len(datasets))

    width = 0.25

    plt.figure(figsize=(10, 6))

    plt.bar(
        positions - width,
        datasets["coverage"] * 100,
        width,
        label="Coverage"
    )

    plt.bar(
        positions,
        datasets["selective_accuracy"] * 100,
        width,
        label="Selective Accuracy"
    )

    plt.bar(
        positions + width,
        datasets["overall_fake_detection_rate"] * 100,
        width,
        label="Overall Fake Detection Rate"
    )

    plt.xticks(
        positions,
        datasets["dataset"]
    )

    plt.ylabel("Performance (%)")
    plt.title("Dataset-wise Uncertainty Performance")
    plt.ylim(0, 110)
    plt.legend()

    save_figure("07_dataset_performance.png")


def plot_outcome_distribution(config):
    metrics = config["metrics"]

    labels = [
        "Correct Definitive",
        "Incorrect Definitive",
        "Inconclusive"
    ]

    values = [
        metrics["true_positives"] + metrics["true_negatives"],
        metrics["remaining_errors"],
        metrics["inconclusive_images"]
    ]

    plt.figure(figsize=(8, 7))

    plt.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white"}
    )

    plt.title("Dual Threshold Classification Outcomes")

    save_figure("08_outcome_distribution.png")


def plot_strategy_comparison(selective, config):
    entropy = selective[
        (selective["method"] == "predictive_entropy")
        & np.isclose(selective["coverage"], 0.90)
    ].iloc[0]

    strategies = [
        "Binary",
        "Predictive Entropy",
        "Dual Threshold"
    ]

    coverage = [
        100,
        entropy["coverage"] * 100,
        config["metrics"]["coverage"] * 100
    ]

    accuracy = [
        (
            1 - config["baseline_errors"]
            / config["validation_images"]
        ) * 100,
        entropy["selective_accuracy"] * 100,
        config["metrics"]["selective_accuracy"] * 100
    ]

    capture = [
        0,
        entropy["error_capture_rate"] * 100,
        config["error_capture_rate"] * 100
    ]

    positions = np.arange(len(strategies))

    width = 0.25

    plt.figure(figsize=(11, 6))

    plt.bar(
        positions - width,
        coverage,
        width,
        label="Coverage"
    )

    plt.bar(
        positions,
        accuracy,
        width,
        label="Selective Accuracy"
    )

    plt.bar(
        positions + width,
        capture,
        width,
        label="Error Capture Rate"
    )

    plt.xticks(positions, strategies)
    plt.ylabel("Percentage (%)")
    plt.title("Uncertainty Strategy Comparison")
    plt.ylim(0, 110)
    plt.legend()

    save_figure("09_strategy_comparison.png")


def main():
    df, sweep, datasets, selective, config = load_data()

    df["raw_margin_uncertainty"] = (
        1 - df["decision_margin"]
    )

    methods = {
        "Predictive Entropy": "predictive_entropy",
        "Boundary Uncertainty": "boundary_uncertainty",
        "Raw Margin Uncertainty": "raw_margin_uncertainty"
    }

    curves = {
        name: build_ranked_curve(df, column)
        for name, column in methods.items()
    }

    frontier = build_dual_frontier(sweep)

    print("=" * 70)
    print("UNCERTAINTY VISUALIZATION")
    print("=" * 70)

    print("Validation Images:", len(df))
    print("Threshold Configurations:", len(sweep))
    print("Test Images Used: 0")

    plot_risk_coverage(curves, frontier, config)

    plot_accuracy_coverage(curves, frontier)

    plot_error_capture(curves, frontier, config)

    plot_threshold_heatmap(sweep, config)

    plot_probability_distribution(df, config)

    plot_ternary_confusion_matrix(df)

    plot_dataset_performance(datasets)

    plot_outcome_distribution(config)

    plot_strategy_comparison(selective, config)

    frontier.to_csv(
        OUTPUT_DIR / "dual_threshold_frontier.csv",
        index=False
    )

    for name, curve in curves.items():
        filename = (
            name.lower().replace(" ", "_")
            + "_risk_coverage.csv"
        )

        curve.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

    print("\n" + "=" * 70)
    print("VISUALIZATION SUMMARY")
    print("=" * 70)

    print("Figures Generated: 9")
    print("CSV Reports Generated: 4")
    print("Output Directory:", OUTPUT_DIR)
    print("Test Subset Used: False")

    print("\nUNCERTAINTY VISUALIZATION COMPLETED")


if __name__ == "__main__":
    main()