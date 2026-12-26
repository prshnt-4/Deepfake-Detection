import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from pixel_duplicate_audit import calculate_file_hash


ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = (
    ROOT
    / "outputs"
    / "reports"
    / "calibration"
    / "perceptual_audit"
)

SOURCE_PATH = (
    AUDIT_DIR / "similarity_candidates.csv"
)

OUTPUT_DIR = AUDIT_DIR / "visual_review"

PRIORITY_DIR = OUTPUT_DIR / "priority_pairs"

CONTACT_DIR = OUTPUT_DIR / "contact_sheets"

COMPARISON_SIZE = 256

PRIORITY_THRESHOLD = 8

PAIRS_PER_SHEET = 8


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def load_candidates():

    require(
        SOURCE_PATH.is_file(),
        "Similarity candidate report missing"
    )

    data = pd.read_csv(SOURCE_PATH)

    required = {
        "first_filename",
        "second_filename",
        "first_path",
        "second_path",
        "first_sha256",
        "second_sha256",
        "first_dataset",
        "second_dataset",
        "first_split",
        "second_split",
        "first_label",
        "second_label",
        "hamming_distance",
        "cross_split",
        "cross_dataset",
        "conflicting_labels"
    }

    require(
        required.issubset(data.columns),
        "Missing candidate columns"
    )

    require(
        data["hamming_distance"].between(
            0, 12
        ).all(),
        "Unexpected Hamming distance"
    )

    for column in [
        "first_label",
        "second_label"
    ]:

        require(
            data[column].isin([0, 1]).all(),
            f"Invalid labels: {column}"
        )

    data = data.sort_values(
        [
            "hamming_distance",
            "cross_split",
            "conflicting_labels",
            "first_sha256",
            "second_sha256"
        ],
        ascending=[
            True,
            False,
            False,
            True,
            True
        ]
    ).reset_index(drop=True)

    data.insert(
        0,
        "pair_id",
        [
            f"PAIR_{index + 1:03d}"
            for index in range(len(data))
        ]
    )

    return data


def load_image(relative_path, expected_hash):

    path = (
        ROOT / str(relative_path)
    ).resolve()

    require(
        path.is_relative_to(
            (ROOT / "data" / "evaluation").resolve()
        ),
        f"Unexpected image path: {path}"
    )

    require(
        path.is_file(),
        f"Missing image: {path}"
    )

    require(
        calculate_file_hash(path)
        == str(expected_hash).lower(),
        f"File integrity mismatch: {path}"
    )

    with Image.open(path) as source:

        return source.convert("RGB")


def prepare_comparison(image):

    resized = image.resize(
        (
            COMPARISON_SIZE,
            COMPARISON_SIZE
        ),
        Image.Resampling.LANCZOS
    )

    return np.asarray(
        resized,
        dtype=np.float32
    ) / 255.0


def calculate_difference(first, second):

    first_array = prepare_comparison(
        first
    )

    second_array = prepare_comparison(
        second
    )

    difference = np.abs(
        first_array - second_array
    )

    mae = float(
        difference.mean()
    )

    mse = float(
        np.mean(
            (first_array - second_array) ** 2
        )
    )

    rmse = float(
        np.sqrt(mse)
    )

    return {
        "difference": difference,
        "mean_absolute_difference": mae,
        "mean_squared_error": mse,
        "root_mean_squared_error": rmse
    }


def label_name(value):

    return "FAKE" if int(value) == 1 else "REAL"


def image_title(row, side):

    return (
        f"{row[f'{side}_filename']}\n"
        f"{row[f'{side}_dataset']} | "
        f"{label_name(row[f'{side}_label'])}\n"
        f"Split: {row[f'{side}_split']}"
    )


def generate_priority_figure(
    row,
    first,
    second,
    metrics
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 6)
    )

    axes[0].imshow(first)

    axes[0].set_title(
        image_title(row, "first"),
        fontsize=10
    )

    axes[1].imshow(second)

    axes[1].set_title(
        image_title(row, "second"),
        fontsize=10
    )

    axes[2].imshow(
        metrics["difference"]
    )

    axes[2].set_title(
        "Absolute RGB Difference\n"
        f"MAE: "
        f"{metrics['mean_absolute_difference']:.4f}",
        fontsize=10
    )

    for axis in axes:

        axis.axis("off")

    fig.suptitle(
        f"{row['pair_id']} | "
        f"Hamming Distance: "
        f"{row['hamming_distance']}\n"
        f"Cross-Split: {row['cross_split']} | "
        f"Different Labels: "
        f"{row['conflicting_labels']}",
        fontsize=14,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.88]
    )

    output_path = (
        PRIORITY_DIR
        / f"{row['pair_id']}.png"
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(
        output_path.relative_to(ROOT)
    )


def generate_contact_sheets(data, cache):

    sheet_paths = []

    for start in range(
        0,
        len(data),
        PAIRS_PER_SHEET
    ):

        subset = data.iloc[
            start:start + PAIRS_PER_SHEET
        ]

        rows = len(subset)

        fig, axes = plt.subplots(
            rows,
            2,
            figsize=(10, rows * 3.1),
            squeeze=False
        )

        for index, (_, row) in enumerate(
            subset.iterrows()
        ):

            first = cache[
                row["first_sha256"]
            ]

            second = cache[
                row["second_sha256"]
            ]

            axes[index, 0].imshow(first)

            axes[index, 0].set_title(
                f"{row['pair_id']} | "
                f"Distance: {row['hamming_distance']}\n"
                + image_title(row, "first"),
                fontsize=9
            )

            axes[index, 1].imshow(second)

            axes[index, 1].set_title(
                f"Cross-Split: "
                f"{row['cross_split']} | "
                f"Different Labels: "
                f"{row['conflicting_labels']}\n"
                + image_title(row, "second"),
                fontsize=9
            )

            axes[index, 0].axis("off")

            axes[index, 1].axis("off")

        sheet_number = (
            start // PAIRS_PER_SHEET + 1
        )

        fig.suptitle(
            f"Perceptual Similarity Review "
            f"— Sheet {sheet_number:02d}",
            fontsize=16,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.97]
        )

        output_path = (
            CONTACT_DIR
            / f"sheet_{sheet_number:02d}.png"
        )

        fig.savefig(
            output_path,
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)

        sheet_paths.append(
            str(output_path.relative_to(ROOT))
        )

    return sheet_paths


def main():

    print("=" * 70)
    print("PERCEPTUAL SIMILARITY VISUAL REVIEW")
    print("=" * 70)

    data = load_candidates()

    print("Candidate Manifest: PASSED")

    print("Total Candidate Pairs:", len(data))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PRIORITY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CONTACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cache = {}

    records = []

    priority_figures = []

    for index, row in data.iterrows():

        for side in ["first", "second"]:

            file_hash = row[
                f"{side}_sha256"
            ]

            if file_hash not in cache:

                cache[file_hash] = load_image(
                    row[f"{side}_path"],
                    file_hash
                )

        first = cache[
            row["first_sha256"]
        ]

        second = cache[
            row["second_sha256"]
        ]

        metrics = calculate_difference(
            first,
            second
        )

        priority = (
            row["hamming_distance"]
            <= PRIORITY_THRESHOLD
        )

        record = row.to_dict()

        record["priority_review"] = bool(
            priority
        )

        record["mean_absolute_difference"] = (
            metrics["mean_absolute_difference"]
        )

        record["mean_squared_error"] = (
            metrics["mean_squared_error"]
        )

        record["root_mean_squared_error"] = (
            metrics["root_mean_squared_error"]
        )

        record["visual_relationship"] = "PENDING"

        record["label_consistency"] = "PENDING"

        record["leakage_assessment"] = "PENDING"

        record["review_status"] = "PENDING"

        record["review_notes"] = ""

        record["comparison_figure"] = ""

        if priority:

            figure_path = generate_priority_figure(
                row,
                first,
                second,
                metrics
            )

            record["comparison_figure"] = (
                figure_path
            )

            priority_figures.append(
                figure_path
            )

        records.append(record)

        if (
            (index + 1) % 10 == 0
            or index + 1 == len(data)
        ):

            print(
                f"Processed: "
                f"{index + 1}/{len(data)}"
            )

    review = pd.DataFrame(records)

    print("\nGenerating Contact Sheets...")

    contact_sheets = generate_contact_sheets(
        data,
        cache
    )

    review.to_csv(
        OUTPUT_DIR / "manual_review.csv",
        index=False
    )

    priority_review = review.loc[
        review["priority_review"]
    ].copy()

    priority_review.to_csv(
        OUTPUT_DIR / "priority_review.csv",
        index=False
    )

    summary = {
        "total_candidate_pairs": len(review),
        "unique_images_loaded": len(cache),
        "priority_threshold": PRIORITY_THRESHOLD,
        "priority_candidate_pairs": len(
            priority_review
        ),
        "priority_figures_generated": len(
            priority_figures
        ),
        "contact_sheets_generated": len(
            contact_sheets
        ),
        "comparison_image_size": COMPARISON_SIZE,
        "manual_review_completed": False,
        "confirmed_duplicate_pairs": None,
        "confirmed_leakage_pairs": None,
        "original_images_modified": False,
        "test_prediction_scores_read": False,
        "test_metrics_calculated": False,
        "priority_figures": priority_figures,
        "contact_sheets": contact_sheets
    }

    with open(
        OUTPUT_DIR / "visual_review_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("PRIORITY REVIEW SUMMARY")
    print("=" * 70)

    columns = [
        "pair_id",
        "first_filename",
        "second_filename",
        "hamming_distance",
        "cross_split",
        "conflicting_labels",
        "mean_absolute_difference"
    ]

    print(
        priority_review[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("VISUAL REVIEW SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nReports Saved:", OUTPUT_DIR)

    print(
        "\nVISUAL REVIEW REPORT GENERATION COMPLETED"
    )


if __name__ == "__main__":

    main()
    