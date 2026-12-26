import json
import numpy as np
import pandas as pd

from pathlib import Path
from itertools import combinations
from PIL import Image
from scipy.fft import dctn

from pixel_duplicate_audit import calculate_file_hash


ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_DIR = (
    ROOT / "outputs" / "reports" / "calibration"
)

SOURCE_PATH = (
    CALIBRATION_DIR
    / "pixel_audit"
    / "image_fingerprints.csv"
)

OUTPUT_DIR = (
    CALIBRATION_DIR / "perceptual_audit"
)

HASH_SIZE = 8

IMAGE_SIZE = 32

MAX_DISTANCE = 12

NEAR_DUPLICATE_THRESHOLD = 8


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def calculate_phash(image):

    grayscale = image.convert("L")

    resized = grayscale.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    pixels = np.asarray(
        resized,
        dtype=np.float64
    )

    coefficients = dctn(
        pixels,
        type=2,
        norm="ortho"
    )

    low_frequency = coefficients[
        :HASH_SIZE,
        :HASH_SIZE
    ]

    flattened = low_frequency.flatten()

    median = np.median(
        flattened[1:]
    )

    bits = flattened > median

    bits[0] = False

    hash_value = 0

    for bit in bits:

        hash_value = (
            hash_value << 1
        ) | int(bit)

    return hash_value


def hamming_distance(first, second):

    return (first ^ second).bit_count()


def classify_similarity(distance):

    if distance == 0:

        return "IDENTICAL_PHASH"

    if distance <= 4:

        return "STRONG_SIMILARITY"

    if distance <= 8:

        return "NEAR_DUPLICATE_CANDIDATE"

    if distance <= 12:

        return "WEAK_SIMILARITY"

    return "NOT_FLAGGED"


def load_fingerprints():

    require(
        SOURCE_PATH.is_file(),
        "Pixel fingerprint manifest missing"
    )

    data = pd.read_csv(SOURCE_PATH)

    required = {
        "dataset",
        "filename",
        "local_path",
        "actual",
        "sha256",
        "canonical_pixel_sha256",
        "split"
    }

    require(
        required.issubset(data.columns),
        "Missing fingerprint columns"
    )

    require(
        len(data) == 600,
        "Unexpected image count"
    )

    require(
        data["sha256"].notna().all(),
        "Missing file hashes"
    )

    require(
        data["sha256"].is_unique,
        "Duplicate file hashes"
    )

    require(
        data["canonical_pixel_sha256"].notna().all(),
        "Missing pixel hashes"
    )

    require(
        data["canonical_pixel_sha256"].is_unique,
        "Duplicate pixel hashes"
    )

    require(
        data["actual"].isin([0, 1]).all(),
        "Invalid labels"
    )

    require(
        data["split"].value_counts().to_dict()
        == {
            "calibration": 240,
            "validation": 180,
            "test": 180
        },
        "Unexpected split distribution"
    )

    return data


def generate_perceptual_hashes(data):

    records = []

    for index, row in data.iterrows():

        path = (
            ROOT / str(row["local_path"])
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
            == str(row["sha256"]).lower(),
            f"Image integrity mismatch: {path}"
        )

        with Image.open(path) as image:

            hash_value = calculate_phash(image)

        record = row.to_dict()

        record["phash"] = format(
            hash_value,
            "016x"
        )

        records.append(record)

        if (
            (index + 1) % 50 == 0
            or index + 1 == len(data)
        ):

            print(
                f"Generated hashes: "
                f"{index + 1}/{len(data)}"
            )

    return pd.DataFrame(records)


def compare_images(data):

    records = data.to_dict(
        orient="records"
    )

    hashes = [
        int(record["phash"], 16)
        for record in records
    ]

    histogram = {
        distance: 0
        for distance in range(65)
    }

    nearest_distances = [
        64
        for _ in records
    ]

    nearest_indices = [
        None
        for _ in records
    ]

    candidates = []

    comparisons = 0

    for first, second in combinations(
        range(len(records)),
        2
    ):

        distance = hamming_distance(
            hashes[first],
            hashes[second]
        )

        histogram[distance] += 1

        comparisons += 1

        if distance < nearest_distances[first]:

            nearest_distances[first] = distance

            nearest_indices[first] = second

        if distance < nearest_distances[second]:

            nearest_distances[second] = distance

            nearest_indices[second] = first

        if distance > MAX_DISTANCE:

            continue

        a = records[first]

        b = records[second]

        candidates.append({
            "first_filename": a["filename"],
            "second_filename": b["filename"],
            "first_path": a["local_path"],
            "second_path": b["local_path"],
            "first_sha256": a["sha256"],
            "second_sha256": b["sha256"],
            "first_dataset": a["dataset"],
            "second_dataset": b["dataset"],
            "first_split": a["split"],
            "second_split": b["split"],
            "first_label": a["actual"],
            "second_label": b["actual"],
            "first_phash": a["phash"],
            "second_phash": b["phash"],
            "hamming_distance": distance,
            "similarity_category": classify_similarity(
                distance
            ),
            "cross_dataset": (
                a["dataset"] != b["dataset"]
            ),
            "cross_split": (
                a["split"] != b["split"]
            ),
            "conflicting_labels": (
                a["actual"] != b["actual"]
            ),
            "near_duplicate_candidate": (
                distance <= NEAR_DUPLICATE_THRESHOLD
            )
        })

    candidate_columns = [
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
        "first_phash",
        "second_phash",
        "hamming_distance",
        "similarity_category",
        "cross_dataset",
        "cross_split",
        "conflicting_labels",
        "near_duplicate_candidate"
    ]

    candidates = pd.DataFrame(
        candidates,
        columns=candidate_columns
    )

    candidates = candidates.sort_values(
        [
            "hamming_distance",
            "first_sha256",
            "second_sha256"
        ]
    ).reset_index(drop=True)

    histogram_frame = pd.DataFrame([
        {
            "hamming_distance": distance,
            "pair_count": count
        }
        for distance, count in histogram.items()
    ])

    nearest_records = []

    for index, record in enumerate(records):

        nearest_index = nearest_indices[index]

        require(
            nearest_index is not None,
            "Missing nearest neighbor"
        )

        neighbor = records[nearest_index]

        nearest_records.append({
            "filename": record["filename"],
            "local_path": record["local_path"],
            "dataset": record["dataset"],
            "split": record["split"],
            "actual": record["actual"],
            "nearest_filename": neighbor["filename"],
            "nearest_path": neighbor["local_path"],
            "nearest_dataset": neighbor["dataset"],
            "nearest_split": neighbor["split"],
            "nearest_label": neighbor["actual"],
            "nearest_distance": nearest_distances[index],
            "cross_split": (
                record["split"] != neighbor["split"]
            )
        })

    nearest_frame = pd.DataFrame(
        nearest_records
    )

    expected_comparisons = (
        len(records)
        * (len(records) - 1)
        // 2
    )

    require(
        comparisons == expected_comparisons,
        "Incomplete pairwise comparison"
    )

    require(
        sum(histogram.values()) == comparisons,
        "Distance histogram mismatch"
    )

    return (
        candidates,
        histogram_frame,
        nearest_frame,
        comparisons
    )


def calculate_threshold_summary(candidates):

    rows = []

    for threshold in [0, 4, 8, 12]:

        subset = candidates.loc[
            candidates["hamming_distance"]
            <= threshold
        ]

        affected_hashes = set(
            subset["first_sha256"]
        ) | set(
            subset["second_sha256"]
        )

        rows.append({
            "distance_threshold": threshold,
            "candidate_pairs": len(subset),
            "affected_images": len(affected_hashes),
            "cross_split_pairs": int(
                subset["cross_split"].sum()
            ),
            "cross_dataset_pairs": int(
                subset["cross_dataset"].sum()
            ),
            "conflicting_label_pairs": int(
                subset["conflicting_labels"].sum()
            )
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 70)
    print("PERCEPTUAL DUPLICATE AUDIT")
    print("=" * 70)

    data = load_fingerprints()

    print("Fingerprint Manifest: PASSED")

    print("Total Images:", len(data))

    data = generate_perceptual_hashes(
        data
    )

    print("\nPerceptual Hash Generation: PASSED")

    print("\nComparing All Image Pairs...")

    (
        candidates,
        histogram,
        nearest,
        comparisons
    ) = compare_images(data)

    thresholds = calculate_threshold_summary(
        candidates
    )

    near_duplicates = candidates.loc[
        candidates["hamming_distance"]
        <= NEAR_DUPLICATE_THRESHOLD
    ].copy()

    cross_split = near_duplicates.loc[
        near_duplicates["cross_split"]
    ].copy()

    cross_dataset = near_duplicates.loc[
        near_duplicates["cross_dataset"]
    ].copy()

    conflicting = near_duplicates.loc[
        near_duplicates["conflicting_labels"]
    ].copy()

    summary = {
        "total_images": len(data),
        "hash_algorithm": "dct_phash_32x32_8x8_v1",
        "hash_bits": 64,
        "effective_comparison_bits": 63,
        "unique_perceptual_hashes": int(
            data["phash"].nunique()
        ),
        "total_pairwise_comparisons": comparisons,
        "maximum_screening_distance": MAX_DISTANCE,
        "near_duplicate_threshold": (
            NEAR_DUPLICATE_THRESHOLD
        ),
        "identical_phash_pairs": int(
            (
                candidates["hamming_distance"] == 0
            ).sum()
        ),
        "strong_similarity_pairs": int(
            (
                candidates["hamming_distance"] <= 4
            ).sum()
        ),
        "near_duplicate_candidate_pairs": len(
            near_duplicates
        ),
        "all_screening_candidate_pairs": len(
            candidates
        ),
        "cross_split_candidate_pairs": len(
            cross_split
        ),
        "cross_dataset_candidate_pairs": len(
            cross_dataset
        ),
        "conflicting_label_candidate_pairs": len(
            conflicting
        ),
        "minimum_pairwise_distance": int(
            nearest["nearest_distance"].min()
        ),
        "mean_nearest_neighbor_distance": float(
            nearest["nearest_distance"].mean()
        ),
        "median_nearest_neighbor_distance": float(
            nearest["nearest_distance"].median()
        ),
        "file_integrity_verified": True,
        "perceptual_screening_completed": True,
        "manual_review_required": (
            len(candidates) > 0
        ),
        "confirmed_near_duplicate_free": False,
        "test_prediction_scores_read": False,
        "test_metrics_calculated": False,
        "pretraining_overlap_verified": False
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = {
        "perceptual_fingerprints.csv": data,
        "similarity_candidates.csv": candidates,
        "near_duplicate_candidates.csv": near_duplicates,
        "cross_split_candidates.csv": cross_split,
        "cross_dataset_candidates.csv": cross_dataset,
        "conflicting_label_candidates.csv": conflicting,
        "distance_histogram.csv": histogram,
        "nearest_neighbors.csv": nearest,
        "threshold_summary.csv": thresholds
    }

    for filename, frame in reports.items():

        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

    with open(
        OUTPUT_DIR / "perceptual_audit_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("SIMILARITY THRESHOLD SUMMARY")
    print("=" * 70)

    print(
        thresholds.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("CLOSEST IMAGE PAIRS")
    print("=" * 70)

    columns = [
        "first_filename",
        "second_filename",
        "first_dataset",
        "second_dataset",
        "hamming_distance",
        "cross_split",
        "conflicting_labels"
    ]

    print(
        candidates[columns]
        .head(15)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("PERCEPTUAL AUDIT SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nReports Saved:", OUTPUT_DIR)

    if len(cross_split) > 0:

        print(
            "\nWARNING: Cross-split similarity "
            "candidates require manual review"
        )

    if len(conflicting) > 0:

        print(
            "WARNING: Similar images with "
            "different labels detected"
        )

    print(
        "\nPERCEPTUAL DUPLICATE SCREENING COMPLETED"
    )


if __name__ == "__main__":

    main()
    