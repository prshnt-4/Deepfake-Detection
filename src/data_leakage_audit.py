import json
import re
import pandas as pd

from pathlib import Path
from itertools import combinations


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "outputs" / "reports"

CALIBRATION_DIR = REPORT_DIR / "calibration"

OUTPUT_DIR = CALIBRATION_DIR / "leakage_audit"

MODEL = "community_forensics"

EXPECTED_COUNTS = {
    "calibration": 240,
    "validation": 180,
    "test": 180
}

EXPECTED_DATASET_COUNTS = {
    "calibration": {
        "deepguard": 80,
        "stylegan": 160
    },
    "validation": {
        "deepguard": 60,
        "stylegan": 120
    },
    "test": {
        "deepguard": 60,
        "stylegan": 120
    }
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_metadata(path, columns):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    available = pd.read_csv(
        path,
        nrows=0
    ).columns

    missing = set(columns) - set(available)

    require(
        not missing,
        f"Missing columns in {path.name}: {missing}"
    )

    return pd.read_csv(
        path,
        usecols=columns
    )


def validate_hashes(data, name):

    require(
        data["sha256"].notna().all(),
        f"Missing hashes in {name}"
    )

    valid = data["sha256"].astype(str).map(
        lambda value: bool(
            re.fullmatch(
                r"[a-fA-F0-9]{64}",
                value
            )
        )
    )

    require(
        valid.all(),
        f"Invalid SHA256 values in {name}"
    )

    data["sha256"] = (
        data["sha256"]
        .astype(str)
        .str.lower()
    )


def load_manifest():

    manifest = read_metadata(
        CALIBRATION_DIR / "split_manifest.csv",
        [
            "sha256",
            "dataset",
            "actual",
            "split"
        ]
    )

    validate_hashes(
        manifest,
        "split_manifest"
    )

    require(
        len(manifest) == 600,
        "Manifest sample count mismatch"
    )

    require(
        manifest["sha256"].is_unique,
        "Duplicate hashes in split manifest"
    )

    require(
        manifest["actual"].isin([0, 1]).all(),
        "Invalid manifest labels"
    )

    require(
        set(manifest["split"])
        == set(EXPECTED_COUNTS),
        "Unexpected split names"
    )

    return manifest


def validate_split(manifest, split):

    data = read_metadata(
        CALIBRATION_DIR / f"{split}_predictions.csv",
        [
            "sha256",
            "dataset",
            "actual",
            "split",
            "model"
        ]
    )

    validate_hashes(
        data,
        split
    )

    require(
        len(data) == EXPECTED_COUNTS[split],
        f"Unexpected sample count: {split}"
    )

    require(
        data["sha256"].is_unique,
        f"Duplicate hashes in {split}"
    )

    require(
        data["split"].eq(split).all(),
        f"Incorrect split labels: {split}"
    )

    require(
        data["model"].eq(MODEL).all(),
        f"Unexpected model: {split}"
    )

    require(
        data["actual"].isin([0, 1]).all(),
        f"Invalid ground truth: {split}"
    )

    require(
        set(data["dataset"])
        == set(EXPECTED_DATASET_COUNTS[split]),
        f"Unexpected datasets: {split}"
    )

    expected = manifest.loc[
        manifest["split"] == split,
        ["sha256", "dataset", "actual", "split"]
    ]

    actual = data[
        ["sha256", "dataset", "actual", "split"]
    ]

    pd.testing.assert_frame_equal(
        expected.sort_values("sha256")
        .reset_index(drop=True),
        actual.sort_values("sha256")
        .reset_index(drop=True),
        check_dtype=False
    )

    for dataset, count in (
        EXPECTED_DATASET_COUNTS[split].items()
    ):

        subset = data.loc[
            data["dataset"] == dataset
        ]

        require(
            len(subset) == count,
            f"Dataset count mismatch: {split}/{dataset}"
        )

        require(
            int((subset["actual"] == 0).sum())
            == count // 2,
            f"Real count mismatch: {split}/{dataset}"
        )

        require(
            int((subset["actual"] == 1).sum())
            == count // 2,
            f"Fake count mismatch: {split}/{dataset}"
        )

    return data


def calculate_split_overlap(splits):

    rows = []

    for first, second in combinations(
        splits.keys(),
        2
    ):

        first_hashes = set(
            splits[first]["sha256"]
        )

        second_hashes = set(
            splits[second]["sha256"]
        )

        overlap = first_hashes & second_hashes

        rows.append({
            "first_split": first,
            "second_split": second,
            "first_images": len(first_hashes),
            "second_images": len(second_hashes),
            "overlap_images": len(overlap),
            "disjoint": len(overlap) == 0
        })

    return pd.DataFrame(rows)


def audit_previous_reports(test_hashes):

    filenames = [
        "benchmark_predictions.csv",
        "community_forensics_predictions.csv",
        "four_model_benchmark_predictions.csv",
        "stylegan_benchmark_predictions.csv",
        "cross_dataset_predictions.csv"
    ]

    rows = []

    for filename in filenames:

        path = REPORT_DIR / filename

        if not path.is_file():

            rows.append({
                "report": filename,
                "status": "MISSING",
                "unique_images": None,
                "test_overlap": None,
                "test_overlap_percentage": None
            })

            continue

        columns = pd.read_csv(
            path,
            nrows=0
        ).columns

        if "sha256" not in columns:

            rows.append({
                "report": filename,
                "status": "NO_SHA256_COLUMN",
                "unique_images": None,
                "test_overlap": None,
                "test_overlap_percentage": None
            })

            continue

        data = read_metadata(
            path,
            ["sha256"]
        )

        validate_hashes(
            data,
            filename
        )

        hashes = set(data["sha256"])

        overlap = hashes & test_hashes

        rows.append({
            "report": filename,
            "status": "AUDITED",
            "unique_images": len(hashes),
            "test_overlap": len(overlap),
            "test_overlap_percentage": (
                len(overlap)
                / len(test_hashes)
                * 100
            )
        })

    return pd.DataFrame(rows)


def audit_cross_dataset_source(
    manifest,
    test_hashes
):

    data = read_metadata(
        REPORT_DIR / "cross_dataset_predictions.csv",
        [
            "sha256",
            "dataset",
            "actual",
            "model"
        ]
    )

    validate_hashes(
        data,
        "cross_dataset_predictions"
    )

    selected = data.loc[
        data["model"] == MODEL
    ].copy()

    require(
        selected["sha256"].is_unique,
        "Duplicate selected-model source hashes"
    )

    require(
        len(selected) == len(manifest),
        "Cross-dataset source count mismatch"
    )

    columns = [
        "sha256",
        "dataset",
        "actual"
    ]

    pd.testing.assert_frame_equal(
        selected[columns]
        .sort_values("sha256")
        .reset_index(drop=True),
        manifest[columns]
        .sort_values("sha256")
        .reset_index(drop=True),
        check_dtype=False
    )

    rows = []

    for model, group in data.groupby("model"):

        hashes = set(group["sha256"])

        overlap = hashes & test_hashes

        rows.append({
            "model": model,
            "unique_benchmark_images": len(hashes),
            "test_overlap_images": len(overlap),
            "test_overlap_percentage": (
                len(overlap)
                / len(test_hashes)
                * 100
            )
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 70)
    print("DATA LEAKAGE AND OVERLAP AUDIT")
    print("=" * 70)

    manifest = load_manifest()

    print("Manifest Integrity: PASSED")

    splits = {}

    for split in EXPECTED_COUNTS:

        splits[split] = validate_split(
            manifest,
            split
        )

        print(
            f"{split.title()} Integrity: PASSED"
        )

    overlap = calculate_split_overlap(
        splits
    )

    test_hashes = set(
        splits["test"]["sha256"]
    )

    previous_reports = audit_previous_reports(
        test_hashes
    )

    model_overlap = audit_cross_dataset_source(
        manifest,
        test_hashes
    )

    split_integrity = bool(
        overlap["disjoint"].all()
    )

    selected_model_overlap = int(
        model_overlap.loc[
            model_overlap["model"] == MODEL,
            "test_overlap_images"
        ].iloc[0]
    )

    benchmark_exposure = (
        selected_model_overlap > 0
    )

    summary = {
        "model": MODEL,
        "total_images": len(manifest),
        "calibration_images": len(
            splits["calibration"]
        ),
        "validation_images": len(
            splits["validation"]
        ),
        "test_images": len(test_hashes),
        "split_manifest_verified": True,
        "exact_hash_split_integrity": split_integrity,
        "calibration_test_overlap": int(
            len(
                set(splits["calibration"]["sha256"])
                & test_hashes
            )
        ),
        "validation_test_overlap": int(
            len(
                set(splits["validation"]["sha256"])
                & test_hashes
            )
        ),
        "cross_dataset_source_verified": True,
        "selected_model_benchmark_overlap": (
            selected_model_overlap
        ),
        "benchmark_exposure_detected": (
            benchmark_exposure
        ),
        "test_prediction_scores_read": False,
        "test_metrics_calculated": False,
        "near_duplicate_audit_completed": False,
        "pretraining_overlap_verified": False,
        "model_selection_independence_verified": False,
        "internal_test_eligible": split_integrity,
        "external_independent_test_verified": False,
        "recommended_evaluation": (
            "internal_test_and_new_external_test"
        )
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    overlap.to_csv(
        OUTPUT_DIR / "split_overlap.csv",
        index=False
    )

    previous_reports.to_csv(
        OUTPUT_DIR / "previous_report_overlap.csv",
        index=False
    )

    model_overlap.to_csv(
        OUTPUT_DIR / "model_benchmark_overlap.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "leakage_audit_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("INTERNAL SPLIT OVERLAP")
    print("=" * 70)

    print(
        overlap.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("PREVIOUS BENCHMARK EXPOSURE")
    print("=" * 70)

    print(
        previous_reports.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("MODEL-WISE BENCHMARK OVERLAP")
    print("=" * 70)

    print(
        model_overlap.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nReports Saved:", OUTPUT_DIR)

    require(
        split_integrity,
        "Internal split overlap detected"
    )

    print("\nINTERNAL SPLIT INTEGRITY PASSED")

    if benchmark_exposure:

        print(
            "WARNING: Previous benchmark exposure detected"
        )

        print(
            "Independent model-selection test status "
            "cannot be claimed"
        )

    print("\nDATA LEAKAGE AUDIT COMPLETED")


if __name__ == "__main__":

    main()
    