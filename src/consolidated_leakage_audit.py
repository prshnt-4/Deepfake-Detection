import json
import hashlib
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

CALIBRATION_DIR = (
    BASE_DIR / "outputs" / "reports" / "calibration"
)

OUTPUT_DIR = CALIBRATION_DIR / "consolidated_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATHS = {
    "leakage": (
        CALIBRATION_DIR
        / "leakage_audit"
        / "leakage_audit_summary.json"
    ),
    "pixel": (
        CALIBRATION_DIR
        / "pixel_audit"
        / "pixel_audit_summary.json"
    ),
    "perceptual": (
        CALIBRATION_DIR
        / "perceptual_audit"
        / "perceptual_audit_summary.json"
    ),
    "source_group": (
        CALIBRATION_DIR
        / "source_group_audit"
        / "source_group_audit_summary.json"
    )
}

MANIFEST_PATH = CALIBRATION_DIR / "split_manifest.csv"

EXCLUSION_PATH = (
    CALIBRATION_DIR
    / "source_group_audit"
    / "test_sensitivity_exclusions.csv"
)

CONFIG_PATH = BASE_DIR / "configs" / "inference_config.json"


def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_json(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def save_json(data, path):

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


print("=" * 70)
print("CONSOLIDATED DATA LEAKAGE AUDIT")
print("=" * 70)

reports = {
    name: load_json(path)
    for name, path in REPORT_PATHS.items()
}

leakage = reports["leakage"]

pixel = reports["pixel"]

perceptual = reports["perceptual"]

source = reports["source_group"]

config = load_json(CONFIG_PATH)

print("Audit Reports Loaded: PASSED")

require(
    leakage["total_images"] == pixel["total_images"],
    "Leakage and pixel audit count mismatch"
)

require(
    pixel["total_images"] == perceptual["total_images"],
    "Pixel and perceptual audit count mismatch"
)

require(
    leakage["model"] == config["model"]["name"],
    "Model configuration mismatch"
)

require(
    leakage["validation_images"]
    == config["validation"]["images"],
    "Validation count mismatch"
)

for name, report in reports.items():

    require(
        report["test_prediction_scores_read"] is False,
        f"Test scores accessed in {name} audit"
    )

    require(
        report["test_metrics_calculated"] is False,
        f"Test metrics calculated in {name} audit"
    )

require(
    config["evaluation"]["held_out_test_completed"] is False,
    "Test evaluation already marked complete"
)

print("Audit Report Compatibility: PASSED")

manifest = pd.read_csv(MANIFEST_PATH)

exclusions = pd.read_csv(EXCLUSION_PATH)

required_manifest_columns = {
    "sha256",
    "dataset",
    "actual",
    "split"
}

require(
    required_manifest_columns.issubset(manifest.columns),
    "Missing manifest columns"
)

require(
    manifest["sha256"].notna().all(),
    "Missing manifest hashes"
)

require(
    manifest["sha256"].is_unique,
    "Duplicate manifest hashes"
)

require(
    manifest["actual"].isin([0, 1]).all(),
    "Invalid manifest labels"
)

require(
    len(manifest) == leakage["total_images"],
    "Manifest count mismatch"
)

require(
    manifest["split"].value_counts().to_dict()
    == {
        "calibration": leakage["calibration_images"],
        "validation": leakage["validation_images"],
        "test": leakage["test_images"]
    },
    "Manifest split counts mismatch"
)

test_manifest = manifest.loc[
    manifest["split"] == "test"
].copy()

require(
    exclusions["sha256"].notna().all(),
    "Missing exclusion hashes"
)

require(
    exclusions["sha256"].is_unique,
    "Duplicate exclusion hashes"
)

require(
    exclusions["split"].eq("test").all(),
    "Invalid exclusion split"
)

require(
    exclusions["reason"].eq(
        "SOURCE_GROUP_PRESENT_IN_DEVELOPMENT_SPLIT"
    ).all(),
    "Invalid exclusion reason"
)

excluded_hashes = set(exclusions["sha256"])

test_hashes = set(test_manifest["sha256"])

require(
    excluded_hashes.issubset(test_hashes),
    "Exclusion contains non-test images"
)

require(
    len(excluded_hashes) == source["affected_test_images"],
    "Exclusion count mismatch"
)

sensitivity_manifest = test_manifest.loc[
    ~test_manifest["sha256"].isin(excluded_hashes)
].copy()

require(
    len(sensitivity_manifest)
    == source["sensitivity_test_images"],
    "Sensitivity count mismatch"
)

print("Sensitivity Exclusion Verification: PASSED")

visual_review = {
    "contact_sheets_reviewed": 11,
    "candidate_pairs_reviewed": 88,
    "metadata_supported_source_pairs": 3,
    "cross_split_source_pairs": 1,
    "within_test_source_pairs": 2,
    "review_method": (
        "visual_source_similarity_and_source_metadata"
    ),
    "review_complete": True,
    "source_independence_guaranteed": False
}

require(
    visual_review["candidate_pairs_reviewed"]
    == perceptual["all_screening_candidate_pairs"],
    "Visual review count mismatch"
)

require(
    visual_review["metadata_supported_source_pairs"]
    == source["real_fake_source_groups"],
    "Source pair review count mismatch"
)

require(
    visual_review["cross_split_source_pairs"]
    == source["cross_split_source_groups"],
    "Cross-split source review mismatch"
)

require(
    visual_review["within_test_source_pairs"]
    == source["within_test_repeated_source_groups"],
    "Within-test source review mismatch"
)

audit_rows = [
    {
        "audit": "manifest_integrity",
        "status": (
            "PASSED"
            if leakage["split_manifest_verified"]
            else "FAILED"
        ),
        "finding": "Split manifest verification"
    },
    {
        "audit": "file_hash_split_integrity",
        "status": (
            "PASSED"
            if leakage["exact_hash_split_integrity"]
            else "FAILED"
        ),
        "finding": "Exact file hash separation"
    },
    {
        "audit": "pixel_duplicate_integrity",
        "status": (
            "PASSED"
            if pixel["pixel_duplicate_free"]
            else "FAILED"
        ),
        "finding": (
            f"{pixel['duplicate_pixel_groups']} "
            "duplicate pixel groups"
        )
    },
    {
        "audit": "perceptual_screening",
        "status": (
            "COMPLETED"
            if perceptual["perceptual_screening_completed"]
            else "INCOMPLETE"
        ),
        "finding": (
            f"{perceptual['all_screening_candidate_pairs']} "
            "similarity candidates"
        )
    },
    {
        "audit": "visual_review",
        "status": "COMPLETED",
        "finding": (
            "88 candidate pairs reviewed; "
            "3 metadata-supported source pairs"
        )
    },
    {
        "audit": "source_group_integrity",
        "status": (
            "PASSED"
            if source["source_group_split_integrity"]
            else "OVERLAP_DETECTED"
        ),
        "finding": (
            f"{source['cross_split_source_groups']} "
            "cross-split source groups"
        )
    },
    {
        "audit": "model_selection_independence",
        "status": (
            "VERIFIED"
            if leakage["model_selection_independence_verified"]
            else "NOT_INDEPENDENT"
        ),
        "finding": (
            f"{leakage['selected_model_benchmark_overlap']} "
            "test images previously benchmarked"
        )
    },
    {
        "audit": "stylegan_source_group_integrity",
        "status": (
            "AUDITED"
            if source["stylegan_source_group_audited"]
            else "NOT_VERIFIED"
        ),
        "finding": "Source-level independence unknown"
    },
    {
        "audit": "pretraining_overlap",
        "status": "NOT_VERIFIED",
        "finding": "Pretrained model training overlap unknown"
    }
]

audit_frame = pd.DataFrame(audit_rows)


def dataset_distribution(frame):

    return {
        str(dataset): {
            "images": int(len(group)),
            "real_images": int(
                (group["actual"] == 0).sum()
            ),
            "fake_images": int(
                (group["actual"] == 1).sum()
            )
        }
        for dataset, group in frame.groupby("dataset")
    }


protocol = {
    "protocol_version": "1.0.0",
    "model": config["model"]["name"],
    "configuration_version": config["configuration_version"],
    "configuration_sha256": file_sha256(CONFIG_PATH),
    "calibration_method": config["calibration"]["method"],
    "calibration_artifact_sha256": (
        config["calibration"]["artifact_sha256"]
    ),
    "classification_strategy": (
        config["classification"]["strategy"]
    ),
    "decision_threshold": (
        config["classification"]["decision_threshold"]
    ),
    "entropy_threshold": config["uncertainty"]["threshold"],
    "model_revision_frozen": False,
    "threshold_changes_allowed_after_test": False,
    "calibration_refitting_allowed_after_test": False,
    "evaluations": {
        "internal_test": {
            "images": len(test_manifest),
            "distribution": dataset_distribution(
                test_manifest
            ),
            "independent_model_selection_test": False,
            "known_source_overlap": True,
            "evaluation_status": "PENDING"
        },
        "sensitivity_test": {
            "images": len(sensitivity_manifest),
            "distribution": dataset_distribution(
                sensitivity_manifest
            ),
            "excluded_images": len(excluded_hashes),
            "excluded_sha256": sorted(excluded_hashes),
            "independent_model_selection_test": False,
            "known_cross_split_source_overlap_removed": True,
            "evaluation_status": "PENDING"
        },
        "external_test": {
            "images": None,
            "dataset": None,
            "independence_verified": False,
            "evaluation_status": "DATASET_REQUIRED"
        }
    }
}

summary = {
    "audit_version": "1.0.0",
    "model": leakage["model"],
    "total_images": leakage["total_images"],
    "calibration_images": leakage["calibration_images"],
    "validation_images": leakage["validation_images"],
    "internal_test_images": len(test_manifest),
    "sensitivity_test_images": len(sensitivity_manifest),
    "exact_hash_split_integrity": (
        leakage["exact_hash_split_integrity"]
    ),
    "pixel_split_integrity": pixel["pixel_split_integrity"],
    "pixel_duplicate_free": pixel["pixel_duplicate_free"],
    "perceptual_screening_completed": (
        perceptual["perceptual_screening_completed"]
    ),
    "visual_review": visual_review,
    "source_group_split_integrity": (
        source["source_group_split_integrity"]
    ),
    "cross_split_source_groups": (
        source["cross_split_source_groups"]
    ),
    "affected_test_images": source["affected_test_images"],
    "within_test_repeated_source_groups": (
        source["within_test_repeated_source_groups"]
    ),
    "previous_benchmark_exposure_images": (
        leakage["selected_model_benchmark_overlap"]
    ),
    "previous_benchmark_exposure_percentage": (
        100
        * leakage["selected_model_benchmark_overlap"]
        / len(test_manifest)
    ),
    "model_selection_independence_verified": False,
    "stylegan_source_group_audited": (
        source["stylegan_source_group_audited"]
    ),
    "pretraining_overlap_verified": False,
    "test_prediction_scores_read_during_audit": False,
    "test_metrics_calculated_during_audit": False,
    "original_splits_modified": False,
    "internal_evaluation_eligible": True,
    "sensitivity_evaluation_eligible": True,
    "external_independent_evaluation_required": True,
    "production_validated": False,
    "audit_consolidation_completed": True,
    "provenance": {
        name: {
            "path": str(path.relative_to(BASE_DIR)),
            "sha256": file_sha256(path)
        }
        for name, path in {
            **REPORT_PATHS,
            "split_manifest": MANIFEST_PATH,
            "sensitivity_exclusions": EXCLUSION_PATH,
            "inference_config": CONFIG_PATH
        }.items()
    }
}

save_json(
    summary,
    OUTPUT_DIR / "consolidated_audit_summary.json"
)

save_json(
    protocol,
    OUTPUT_DIR / "evaluation_protocol.json"
)

audit_frame.to_csv(
    OUTPUT_DIR / "audit_status.csv",
    index=False
)

report_lines = [
    "# Consolidated Data Leakage Audit",
    "",
    f"Model: {summary['model']}",
    f"Total images: {summary['total_images']}",
    "",
    "## Audit Results",
    "",
    "| Audit | Status | Finding |",
    "|---|---|---|"
]

for row in audit_rows:

    report_lines.append(
        f"| {row['audit']} | "
        f"{row['status']} | "
        f"{row['finding']} |"
    )

report_lines.extend([
    "",
    "## Evaluation Protocol",
    "",
    f"- Internal test: {len(test_manifest)} images.",
    f"- Sensitivity test: {len(sensitivity_manifest)} images.",
    f"- Excluded test images: {len(excluded_hashes)}.",
    "- External independent evaluation: required.",
    "",
    "## Limitations",
    "",
    "- All internal test images were previously benchmarked.",
    "- One known source group crosses development and test splits.",
    "- Two repeated source groups remain within the test set.",
    "- Perceptual screening cannot guarantee source independence.",
    "- StyleGAN source grouping has not been verified.",
    "- Pretraining overlap has not been verified.",
    "- Sensitivity evaluation is not an independent test.",
    "",
    "## Conclusion",
    "",
    "Internal evaluation is permitted for descriptive analysis.",
    "Sensitivity evaluation measures the impact of the known exclusion.",
    "Neither internal evaluation establishes independent generalization.",
    "A new external evaluation dataset is required."
])

(
    OUTPUT_DIR / "audit_report.md"
).write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("CONSOLIDATED AUDIT STATUS")
print("=" * 70)

print(audit_frame.to_string(index=False))

print("\n" + "=" * 70)
print("EVALUATION PROTOCOL")
print("=" * 70)

print(json.dumps(protocol, indent=4))

print("\n" + "=" * 70)
print("FINAL AUDIT SUMMARY")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nReports Saved:", OUTPUT_DIR)

print("\nCONSOLIDATED LEAKAGE AUDIT COMPLETED")

print(
    "WARNING: Independent external evaluation "
    "is still required"
)