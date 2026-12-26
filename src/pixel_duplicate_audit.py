import hashlib
import json
import struct

from pathlib import Path
from itertools import combinations

import pandas as pd

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "outputs" / "reports"

CALIBRATION_DIR = REPORT_DIR / "calibration"

OUTPUT_DIR = CALIBRATION_DIR / "pixel_audit"

MANIFESTS = {
    "deepguard": REPORT_DIR / "validated_dataset_manifest.csv",
    "stylegan": REPORT_DIR / "stylegan_validated_manifest.csv"
}

EXPECTED_COUNTS = {
    "deepguard": 200,
    "stylegan": 400
}

SPLIT_COUNTS = {
    "calibration": 240,
    "validation": 180,
    "test": 180
}


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def calculate_file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def calculate_pixel_hash(image):

    rgb = image.convert("RGB")

    digest = hashlib.sha256()

    digest.update(b"RGB")

    digest.update(
        struct.pack(
            ">II",
            rgb.width,
            rgb.height
        )
    )

    digest.update(
        rgb.tobytes()
    )

    return digest.hexdigest()


def load_split_manifest():

    path = CALIBRATION_DIR / "split_manifest.csv"

    manifest = pd.read_csv(path)

    required = {
        "sha256",
        "dataset",
        "actual",
        "split"
    }

    require(
        required.issubset(manifest.columns),
        "Missing split manifest columns"
    )

    require(
        len(manifest) == 600,
        "Unexpected split manifest size"
    )

    require(
        manifest["sha256"].notna().all(),
        "Missing split hashes"
    )

    manifest["sha256"] = (
        manifest["sha256"]
        .astype(str)
        .str.lower()
    )

    require(
        manifest["sha256"].is_unique,
        "Duplicate file hashes in split manifest"
    )

    require(
        manifest["actual"].isin([0, 1]).all(),
        "Invalid split labels"
    )

    require(
        manifest["split"].value_counts().to_dict()
        == SPLIT_COUNTS,
        "Unexpected split distribution"
    )

    return manifest


def process_dataset(dataset, manifest_path):

    manifest = pd.read_csv(manifest_path)

    required = {
        "filename",
        "local_path",
        "numeric_label",
        "sha256"
    }

    require(
        required.issubset(manifest.columns),
        f"Missing manifest columns: {dataset}"
    )

    require(
        len(manifest) == EXPECTED_COUNTS[dataset],
        f"Unexpected dataset size: {dataset}"
    )

    require(
        manifest["sha256"].notna().all(),
        f"Missing hashes: {dataset}"
    )

    require(
        manifest["sha256"].is_unique,
        f"Duplicate file hashes: {dataset}"
    )

    require(
        manifest["numeric_label"].isin([0, 1]).all(),
        f"Invalid labels: {dataset}"
    )

    records = []

    for index, row in manifest.iterrows():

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

        expected_hash = str(
            row["sha256"]
        ).lower()

        actual_hash = calculate_file_hash(
            path
        )

        require(
            expected_hash == actual_hash,
            f"File integrity mismatch: {path}"
        )

        with Image.open(path) as source:

            image = source.convert("RGB")

            width = image.width

            height = image.height

            pixel_hash = calculate_pixel_hash(
                image
            )

        records.append({
            "dataset": dataset,
            "filename": row["filename"],
            "local_path": str(
                path.relative_to(ROOT)
            ),
            "actual": int(row["numeric_label"]),
            "sha256": actual_hash,
            "canonical_pixel_sha256": pixel_hash,
            "width": width,
            "height": height,
            "file_integrity_verified": True
        })

        if (
            (index + 1) % 50 == 0
            or index + 1 == len(manifest)
        ):

            print(
                f"[{dataset}] "
                f"{index + 1}/{len(manifest)} verified"
            )

    return pd.DataFrame(records)


def attach_split_information(
    fingerprints,
    split_manifest
):

    require(
        fingerprints["sha256"].is_unique,
        "Duplicate file hashes across datasets"
    )

    require(
        set(fingerprints["sha256"])
        == set(split_manifest["sha256"]),
        "Dataset and split manifest hash mismatch"
    )

    merged = fingerprints.merge(
        split_manifest,
        on=[
            "sha256",
            "dataset",
            "actual"
        ],
        how="inner",
        validate="one_to_one"
    )

    require(
        len(merged) == 600,
        "Incomplete split metadata matching"
    )

    require(
        merged["split"].value_counts().to_dict()
        == SPLIT_COUNTS,
        "Merged split distribution mismatch"
    )

    return merged


def calculate_group_overlap(
    data,
    group_column
):

    rows = []

    groups = sorted(
        data[group_column].unique()
    )

    for first, second in combinations(
        groups,
        2
    ):

        first_data = data.loc[
            data[group_column] == first
        ]

        second_data = data.loc[
            data[group_column] == second
        ]

        first_hashes = set(
            first_data["canonical_pixel_sha256"]
        )

        second_hashes = set(
            second_data["canonical_pixel_sha256"]
        )

        overlap = (
            first_hashes & second_hashes
        )

        rows.append({
            "first_group": first,
            "second_group": second,
            "first_images": len(first_data),
            "second_images": len(second_data),
            "overlapping_pixel_hashes": len(overlap),
            "first_affected_images": int(
                first_data[
                    "canonical_pixel_sha256"
                ].isin(overlap).sum()
            ),
            "second_affected_images": int(
                second_data[
                    "canonical_pixel_sha256"
                ].isin(overlap).sum()
            ),
            "disjoint": len(overlap) == 0
        })

    return pd.DataFrame(rows)


def find_duplicate_groups(data):

    duplicate_rows = data.loc[
        data["canonical_pixel_sha256"].duplicated(
            keep=False
        )
    ].copy()

    duplicate_rows = duplicate_rows.sort_values(
        [
            "canonical_pixel_sha256",
            "dataset",
            "split",
            "filename"
        ]
    )

    columns = [
        "canonical_pixel_sha256",
        "images",
        "datasets",
        "splits",
        "labels",
        "cross_dataset",
        "cross_split",
        "conflicting_labels"
    ]

    records = []

    for pixel_hash, group in duplicate_rows.groupby(
        "canonical_pixel_sha256"
    ):

        records.append({
            "canonical_pixel_sha256": pixel_hash,
            "images": len(group),
            "datasets": ",".join(
                sorted(group["dataset"].unique())
            ),
            "splits": ",".join(
                sorted(group["split"].unique())
            ),
            "labels": ",".join(
                str(value)
                for value in sorted(
                    group["actual"].unique()
                )
            ),
            "cross_dataset": (
                group["dataset"].nunique() > 1
            ),
            "cross_split": (
                group["split"].nunique() > 1
            ),
            "conflicting_labels": (
                group["actual"].nunique() > 1
            )
        })

    return (
        duplicate_rows,
        pd.DataFrame(
            records,
            columns=columns
        )
    )


def calculate_dataset_summary(data):

    rows = []

    for dataset, group in data.groupby(
        "dataset"
    ):

        rows.append({
            "dataset": dataset,
            "total_images": len(group),
            "unique_file_hashes": int(
                group["sha256"].nunique()
            ),
            "unique_pixel_hashes": int(
                group[
                    "canonical_pixel_sha256"
                ].nunique()
            ),
            "duplicate_pixel_images": int(
                group[
                    "canonical_pixel_sha256"
                ].duplicated(
                    keep=False
                ).sum()
            ),
            "verified_files": int(
                group[
                    "file_integrity_verified"
                ].sum()
            )
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 70)
    print("PIXEL-LEVEL DUPLICATE AUDIT")
    print("=" * 70)

    split_manifest = load_split_manifest()

    print("Split Manifest: PASSED")

    frames = []

    for dataset, manifest_path in MANIFESTS.items():

        print("\n" + "=" * 70)

        print("Processing:", dataset)

        print("=" * 70)

        frames.append(
            process_dataset(
                dataset,
                manifest_path
            )
        )

    fingerprints = pd.concat(
        frames,
        ignore_index=True
    )

    data = attach_split_information(
        fingerprints,
        split_manifest
    )

    print("\nFile Integrity: PASSED")

    print("Split Metadata Matching: PASSED")

    dataset_summary = calculate_dataset_summary(
        data
    )

    dataset_overlap = calculate_group_overlap(
        data,
        "dataset"
    )

    split_overlap = calculate_group_overlap(
        data,
        "split"
    )

    duplicate_images, duplicate_groups = (
        find_duplicate_groups(data)
    )

    cross_split_groups = int(
        duplicate_groups["cross_split"].sum()
    )

    cross_dataset_groups = int(
        duplicate_groups["cross_dataset"].sum()
    )

    conflicting_label_groups = int(
        duplicate_groups["conflicting_labels"].sum()
    )

    summary = {
        "total_images": len(data),
        "verified_original_files": int(
            data["file_integrity_verified"].sum()
        ),
        "unique_file_hashes": int(
            data["sha256"].nunique()
        ),
        "unique_pixel_hashes": int(
            data[
                "canonical_pixel_sha256"
            ].nunique()
        ),
        "duplicate_pixel_groups": len(
            duplicate_groups
        ),
        "duplicate_pixel_images": len(
            duplicate_images
        ),
        "cross_dataset_duplicate_groups": (
            cross_dataset_groups
        ),
        "cross_split_duplicate_groups": (
            cross_split_groups
        ),
        "conflicting_label_groups": (
            conflicting_label_groups
        ),
        "pixel_hash_algorithm": (
            "sha256_rgb_dimensions_and_pixel_bytes_v1"
        ),
        "file_integrity_verified": True,
        "split_metadata_verified": True,
        "pixel_split_integrity": bool(
            split_overlap["disjoint"].all()
        ),
        "pixel_duplicate_free": (
            len(duplicate_groups) == 0
        ),
        "test_prediction_scores_read": False,
        "test_metrics_calculated": False,
        "perceptual_duplicate_audit_completed": False,
        "pretraining_overlap_verified": False
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        OUTPUT_DIR / "image_fingerprints.csv",
        index=False
    )

    dataset_summary.to_csv(
        OUTPUT_DIR / "dataset_pixel_summary.csv",
        index=False
    )

    dataset_overlap.to_csv(
        OUTPUT_DIR / "dataset_pixel_overlap.csv",
        index=False
    )

    split_overlap.to_csv(
        OUTPUT_DIR / "split_pixel_overlap.csv",
        index=False
    )

    duplicate_images.to_csv(
        OUTPUT_DIR / "duplicate_images.csv",
        index=False
    )

    duplicate_groups.to_csv(
        OUTPUT_DIR / "duplicate_groups.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "pixel_audit_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("DATASET PIXEL SUMMARY")
    print("=" * 70)

    print(
        dataset_summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("CROSS-DATASET PIXEL OVERLAP")
    print("=" * 70)

    print(
        dataset_overlap.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("CROSS-SPLIT PIXEL OVERLAP")
    print("=" * 70)

    print(
        split_overlap.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("PIXEL AUDIT SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nReports Saved:", OUTPUT_DIR)

    if len(duplicate_groups) > 0:

        print(
            "\nWARNING: Pixel duplicate groups detected"
        )

    if conflicting_label_groups > 0:

        print(
            "WARNING: Conflicting image labels detected"
        )

    if summary["pixel_split_integrity"]:

        print(
            "\nPIXEL SPLIT INTEGRITY PASSED"
        )

    else:

        print(
            "\nWARNING: Cross-split pixel overlap detected"
        )

    print(
        "\nPIXEL-LEVEL DUPLICATE AUDIT COMPLETED"
    )


if __name__ == "__main__":

    main()
    