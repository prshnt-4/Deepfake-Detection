import json
import re
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "outputs" / "reports"

CALIBRATION_DIR = REPORT_DIR / "calibration"

MANIFEST_PATH = REPORT_DIR / "validated_dataset_manifest.csv"

SPLIT_PATH = CALIBRATION_DIR / "split_manifest.csv"

OUTPUT_DIR = CALIBRATION_DIR / "source_group_audit"


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def extract_source_id(source_path):

    filename = Path(str(source_path)).stem

    match = re.fullmatch(
        r"(real|fake)_(\d+)",
        filename
    )

    if match is None:

        raise ValueError(
            f"Invalid source filename: {filename}"
        )

    return match.group(2)


def main():

    print("=" * 70)
    print("SOURCE GROUP LEAKAGE AUDIT")
    print("=" * 70)

    manifest = pd.read_csv(MANIFEST_PATH)

    splits = pd.read_csv(SPLIT_PATH)

    required = {
        "filename",
        "dataset",
        "revision",
        "source_path",
        "sha256",
        "numeric_label"
    }

    require(
        required.issubset(manifest.columns),
        "Missing manifest columns"
    )

    require(
        len(manifest) == 200,
        "Unexpected DeepGuard dataset size"
    )

    require(
        manifest["sha256"].is_unique,
        "Duplicate manifest hashes"
    )

    require(
        splits["sha256"].is_unique,
        "Duplicate split hashes"
    )

    deepguard_splits = splits.loc[
        splits["dataset"] == "deepguard",
        ["sha256", "actual", "split"]
    ].copy()

    require(
        len(deepguard_splits) == 200,
        "Unexpected DeepGuard split size"
    )

    data = manifest.merge(
        deepguard_splits,
        on="sha256",
        how="inner",
        validate="one_to_one"
    )

    require(
        len(data) == 200,
        "Incomplete split matching"
    )

    require(
        data["numeric_label"].eq(
            data["actual"]
        ).all(),
        "Label mismatch"
    )

    data["source_id"] = data[
        "source_path"
    ].apply(extract_source_id)

    data["source_group"] = (
        data["dataset"].astype(str)
        + ":"
        + data["revision"].astype(str)
        + ":"
        + data["source_id"].astype(str)
    )

    print("Manifest Integrity: PASSED")
    print("Split Matching: PASSED")
    print("Source ID Extraction: PASSED")

    records = []

    for group_id, group in data.groupby(
        "source_group"
    ):

        split_names = sorted(
            group["split"].unique().tolist()
        )

        labels = sorted(
            group["actual"].unique().tolist()
        )

        records.append({
            "source_group": group_id,
            "source_id": group["source_id"].iloc[0],
            "total_images": len(group),
            "real_images": int(
                group["actual"].eq(0).sum()
            ),
            "fake_images": int(
                group["actual"].eq(1).sum()
            ),
            "split_count": len(split_names),
            "splits": "|".join(split_names),
            "contains_real_and_fake": labels == [0, 1],
            "cross_split": len(split_names) > 1,
            "contains_test": "test" in split_names,
            "contains_validation": "validation" in split_names,
            "contains_calibration": "calibration" in split_names,
            "filenames": "|".join(
                sorted(group["filename"].tolist())
            )
        })

    groups = pd.DataFrame(records)

    repeated_groups = groups.loc[
        groups["total_images"] > 1
    ].copy()

    paired_groups = groups.loc[
        groups["contains_real_and_fake"]
    ].copy()

    cross_split_groups = groups.loc[
        groups["cross_split"]
    ].copy()

    test_overlap_groups = cross_split_groups.loc[
        cross_split_groups["contains_test"]
    ].copy()

    within_test_groups = repeated_groups.loc[
        repeated_groups["splits"] == "test"
    ].copy()

    affected_test = data.loc[
        data["split"].eq("test")
        & data["source_group"].isin(
            test_overlap_groups["source_group"]
        )
    ].copy()

    sensitivity_exclusions = affected_test[
        [
            "filename",
            "sha256",
            "source_id",
            "source_group",
            "split"
        ]
    ].copy()

    sensitivity_exclusions["reason"] = (
        "SOURCE_GROUP_PRESENT_IN_DEVELOPMENT_SPLIT"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        OUTPUT_DIR / "source_image_manifest.csv",
        index=False
    )

    groups.to_csv(
        OUTPUT_DIR / "source_groups.csv",
        index=False
    )

    paired_groups.to_csv(
        OUTPUT_DIR / "real_fake_source_pairs.csv",
        index=False
    )

    cross_split_groups.to_csv(
        OUTPUT_DIR / "cross_split_source_groups.csv",
        index=False
    )

    within_test_groups.to_csv(
        OUTPUT_DIR / "within_test_source_groups.csv",
        index=False
    )

    sensitivity_exclusions.to_csv(
        OUTPUT_DIR / "test_sensitivity_exclusions.csv",
        index=False
    )

    summary = {
        "dataset": "deepguard",
        "total_images": len(data),
        "unique_source_groups": len(groups),
        "repeated_source_groups": len(repeated_groups),
        "real_fake_source_groups": len(paired_groups),
        "cross_split_source_groups": len(cross_split_groups),
        "test_overlap_source_groups": len(test_overlap_groups),
        "within_test_repeated_source_groups": len(within_test_groups),
        "affected_test_images": len(affected_test),
        "original_internal_test_images": 180,
        "sensitivity_test_images": 180 - len(affected_test),
        "source_id_extraction_completed": True,
        "source_group_split_integrity": cross_split_groups.empty,
        "test_prediction_scores_read": False,
        "test_metrics_calculated": False,
        "original_dataset_modified": False,
        "original_splits_modified": False,
        "stylegan_source_group_audited": False,
        "model_selection_independence_verified": False
    }

    with open(
        OUTPUT_DIR / "source_group_audit_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("REAL-FAKE SOURCE GROUPS")
    print("=" * 70)

    columns = [
        "source_id",
        "total_images",
        "real_images",
        "fake_images",
        "splits",
        "cross_split",
        "filenames"
    ]

    print(
        paired_groups[columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("CROSS-SPLIT SOURCE GROUPS")
    print("=" * 70)

    print(
        cross_split_groups[columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("TEST SENSITIVITY EXCLUSIONS")
    print("=" * 70)

    print(
        sensitivity_exclusions.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("SOURCE GROUP AUDIT SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nReports Saved:", OUTPUT_DIR)

    if not cross_split_groups.empty:

        print(
            "\nWARNING: Cross-split source overlap detected"
        )

    print("\nSOURCE GROUP AUDIT COMPLETED")


if __name__ == "__main__":

    main()
    