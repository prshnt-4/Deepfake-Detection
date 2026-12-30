import csv
import re
import json
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

from PIL import Image


BASE_DIR = Path(__file__).resolve().parents[1]

CALIBRATION_DIR = "outputs/reports/calibration"

SPLIT_MANIFEST = (
    f"{CALIBRATION_DIR}/split_manifest.csv"
)

SPLIT_REPORT = (
    f"{CALIBRATION_DIR}/split_report.json"
)

DEEPGUARD_MANIFEST = (
    "outputs/reports/validated_dataset_manifest.csv"
)

STYLEGAN_MANIFEST = (
    "outputs/reports/stylegan_validated_manifest.csv"
)

PIXEL_MANIFEST = (
    f"{CALIBRATION_DIR}/pixel_audit/image_fingerprints.csv"
)

AUDIT_SUMMARY = (
    f"{CALIBRATION_DIR}/consolidated_audit/"
    "consolidated_audit_summary.json"
)

EVALUATION_PROTOCOL = (
    f"{CALIBRATION_DIR}/consolidated_audit/"
    "evaluation_protocol.json"
)

SENSITIVITY_EXCLUSIONS = (
    f"{CALIBRATION_DIR}/source_group_audit/"
    "test_sensitivity_exclusions.csv"
)

REPORT_PATH = (
    BASE_DIR
    / "outputs/reports/reproducibility"
    / "dataset_split_verification.json"
)

EXPECTED_SPLIT_COUNTS = {
    "calibration": 240,
    "validation": 180,
    "test": 180
}

EXPECTED_DATASET_COUNTS = {
    "deepguard": 200,
    "stylegan": 400
}

EXPECTED_STRATUM_COUNTS = {
    ("calibration", "deepguard", 0): 40,
    ("calibration", "deepguard", 1): 40,
    ("calibration", "stylegan", 0): 80,
    ("calibration", "stylegan", 1): 80,
    ("validation", "deepguard", 0): 30,
    ("validation", "deepguard", 1): 30,
    ("validation", "stylegan", 0): 60,
    ("validation", "stylegan", 1): 60,
    ("test", "deepguard", 0): 30,
    ("test", "deepguard", 1): 30,
    ("test", "stylegan", 0): 60,
    ("test", "stylegan", 1): 60
}

EXPECTED_PROVENANCE = {
    "leakage": (
        f"{CALIBRATION_DIR}/leakage_audit/"
        "leakage_audit_summary.json"
    ),
    "pixel": (
        f"{CALIBRATION_DIR}/pixel_audit/"
        "pixel_audit_summary.json"
    ),
    "perceptual": (
        f"{CALIBRATION_DIR}/perceptual_audit/"
        "perceptual_audit_summary.json"
    ),
    "source_group": (
        f"{CALIBRATION_DIR}/source_group_audit/"
        "source_group_audit_summary.json"
    ),
    "split_manifest": SPLIT_MANIFEST,
    "sensitivity_exclusions": SENSITIVITY_EXCLUSIONS,
    "inference_config": "configs/inference_config.json"
}

EXPECTED_EXCLUDED_HASH = (
    "065199b4882f46c66586ab5965bdc3945"
    "fbc58aa6ac4a05e35ba19eec61ef133"
)


class DatasetSplitVerifier:

    def __init__(self, base_dir=None):

        self.base_dir = Path(
            base_dir or BASE_DIR
        ).resolve()

        self.samples = []

        self.excluded_hashes = set()

        self.verified = False

    @staticmethod
    def require(condition, message):

        if not condition:

            raise ValueError(message)

    def resolve_path(self, relative_path):

        relative_path = Path(relative_path)

        self.require(
            not relative_path.is_absolute(),
            f"Absolute path not allowed: {relative_path}"
        )

        path = (
            self.base_dir / relative_path
        ).resolve()

        self.require(
            path.is_relative_to(self.base_dir),
            f"Path outside project: {relative_path}"
        )

        return path

    @staticmethod
    def calculate_sha256(path):

        digest = hashlib.sha256()

        with path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                digest.update(chunk)

        return digest.hexdigest()

    def load_json(self, relative_path):

        path = self.resolve_path(relative_path)

        return json.loads(
            path.read_text(encoding="utf-8")
        )

    def load_csv(self, relative_path, required_columns):

        path = self.resolve_path(relative_path)

        with path.open(
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            columns = set(reader.fieldnames or [])

            missing = set(required_columns) - columns

            self.require(
                not missing,
                f"Missing columns in {relative_path}: {missing}"
            )

            rows = list(reader)

        self.require(
            bool(rows),
            f"Empty CSV: {relative_path}"
        )

        return rows

    def validate_hash(self, fingerprint):

        self.require(
            isinstance(fingerprint, str)
            and re.fullmatch(
                r"[a-f0-9]{64}",
                fingerprint
            ) is not None,
            f"Invalid SHA-256: {fingerprint}"
        )

    def index_by_hash(self, rows):

        indexed = {}

        for row in rows:

            fingerprint = row["sha256"]

            self.validate_hash(fingerprint)

            self.require(
                fingerprint not in indexed,
                f"Duplicate SHA-256: {fingerprint}"
            )

            indexed[fingerprint] = row

        return indexed

    def verify_manifest_integrity(self):

        audit = self.load_json(AUDIT_SUMMARY)

        provenance = audit["provenance"]

        self.require(
            set(provenance) == set(EXPECTED_PROVENANCE),
            "Unexpected audit provenance entries"
        )

        results = []

        for name, expected_path in (
            EXPECTED_PROVENANCE.items()
        ):

            artifact = provenance[name]

            self.require(
                artifact["path"] == expected_path,
                f"Unexpected provenance path: {name}"
            )

            self.validate_hash(artifact["sha256"])

            path = self.resolve_path(expected_path)

            actual_hash = self.calculate_sha256(path)

            self.require(
                actual_hash == artifact["sha256"],
                f"Audit provenance mismatch: {name}"
            )

            results.append({
                "artifact": name,
                "sha256": actual_hash,
                "passed": True
            })

        return {
            "total": len(results),
            "passed": len(results),
            "success": True,
            "details": results
        }

    def load_original_samples(self):

        required_columns = {
            "filename",
            "local_path",
            "label",
            "numeric_label",
            "sha256",
            "verified_width",
            "verified_height"
        }

        deepguard = self.load_csv(
            DEEPGUARD_MANIFEST,
            required_columns | {
                "validation",
                "dataset",
                "revision"
            }
        )

        stylegan = self.load_csv(
            STYLEGAN_MANIFEST,
            required_columns | {
                "validation_status",
                "verified_sha256",
                "dataset",
                "dataset_revision"
            }
        )

        self.require(
            len(deepguard) == 200,
            "Invalid DeepGuard manifest count"
        )

        self.require(
            len(stylegan) == 400,
            "Invalid StyleGAN manifest count"
        )

        samples = []

        for dataset, rows in [
            ("deepguard", deepguard),
            ("stylegan", stylegan)
        ]:

            for row in rows:

                label = int(row["numeric_label"])

                self.require(
                    label in {0, 1},
                    "Invalid numeric label"
                )

                expected_label = (
                    "real" if label == 0 else "fake"
                )

                self.require(
                    row["label"].lower() == expected_label,
                    f"Label mismatch: {row['filename']}"
                )

                if dataset == "deepguard":

                    self.require(
                        row["validation"] == "PASSED",
                        "Invalid DeepGuard validation status"
                    )

                    self.require(
                        row["dataset"] == "Sowaiba01/Deepfake",
                        "Unexpected DeepGuard dataset"
                    )

                    self.require(
                        row["revision"] ==
                        "d8b189507fc026b3e0c794a06c318cb13d0c8743",
                        "DeepGuard revision mismatch"
                    )

                else:

                    self.require(
                        row["validation_status"] == "VALID",
                        "Invalid StyleGAN validation status"
                    )

                    self.require(
                        row["sha256"] == row["verified_sha256"],
                        "StyleGAN verified hash mismatch"
                    )

                    self.require(
                        row["dataset"] ==
                        "RajuFace/140k-Real-and-Fake-Faces",
                        "Unexpected StyleGAN dataset"
                    )

                    self.require(
                        row["dataset_revision"] ==
                        "1f99c8e831601e3a300dd3de670df23384a9be6c",
                        "StyleGAN revision mismatch"
                    )

                directory = (
                    Path("data/evaluation")
                    if dataset == "deepguard"
                    else Path("data/evaluation/stylegan")
                )

                expected_path = (
                    directory
                    / expected_label
                    / row["filename"]
                )

                self.require(
                    Path(row["filename"]).name ==
                    row["filename"],
                    "Invalid image filename"
                )

                self.require(
                    Path(row["local_path"]) == expected_path,
                    f"Unexpected image path: {row['filename']}"
                )

                samples.append({
                    "dataset": dataset,
                    "filename": row["filename"],
                    "local_path": row["local_path"],
                    "actual": label,
                    "sha256": row["sha256"],
                    "width": int(row["verified_width"]),
                    "height": int(row["verified_height"])
                })

        return self.index_by_hash(samples)

    def verify_split_assignments(self, original_samples):

        rows = self.load_csv(
            SPLIT_MANIFEST,
            {
                "sha256",
                "dataset",
                "actual",
                "split"
            }
        )

        assignments = self.index_by_hash(rows)

        self.require(
            len(assignments) == 600,
            "Invalid split manifest count"
        )

        self.require(
            set(assignments) == set(original_samples),
            "Split and original manifest membership mismatch"
        )

        samples = []

        for fingerprint, assignment in assignments.items():

            sample = dict(
                original_samples[fingerprint]
            )

            self.require(
                assignment["dataset"] == sample["dataset"],
                "Split dataset mismatch"
            )

            self.require(
                int(assignment["actual"]) == sample["actual"],
                "Split label mismatch"
            )

            self.require(
                assignment["split"] in EXPECTED_SPLIT_COUNTS,
                "Unknown split assignment"
            )

            sample["split"] = assignment["split"]

            samples.append(sample)

        split_counts = Counter(
            sample["split"]
            for sample in samples
        )

        dataset_counts = Counter(
            sample["dataset"]
            for sample in samples
        )

        stratum_counts = Counter(
            (
                sample["split"],
                sample["dataset"],
                sample["actual"]
            )
            for sample in samples
        )

        self.require(
            dict(split_counts) == EXPECTED_SPLIT_COUNTS,
            "Split count mismatch"
        )

        self.require(
            dict(dataset_counts) == EXPECTED_DATASET_COUNTS,
            "Dataset count mismatch"
        )

        self.require(
            dict(stratum_counts) == EXPECTED_STRATUM_COUNTS,
            "Dataset or class balance mismatch"
        )

        split_report = self.load_json(SPLIT_REPORT)

        self.require(
            split_report["seed"] == 42,
            "Split seed mismatch"
        )

        self.require(
            split_report["total_images"] == 600
            and split_report["calibration_images"] == 240
            and split_report["validation_images"] == 180
            and split_report["test_images"] == 180,
            "Split report count mismatch"
        )

        return samples, {
            "total_images": len(samples),
            "split_counts": dict(split_counts),
            "dataset_counts": dict(dataset_counts),
            "class_balance_verified": True,
            "success": True
        }

    def verify_dataset_files(self, samples):

        verified = 0

        expected_paths = set()

        for sample in samples:

            path = self.resolve_path(
                sample["local_path"]
            )

            self.require(
                path.is_file(),
                f"Missing image: {sample['filename']}"
            )

            self.require(
                path not in expected_paths,
                f"Duplicate image path: {path.name}"
            )

            expected_paths.add(path)

            actual_hash = self.calculate_sha256(path)

            self.require(
                actual_hash == sample["sha256"],
                f"Image hash mismatch: {sample['filename']}"
            )

            with Image.open(path) as image:

                image.load()

                self.require(
                    image.size == (
                        sample["width"],
                        sample["height"]
                    ),
                    f"Image dimensions mismatch: {path.name}"
                )

                self.require(
                    image.mode == "RGB",
                    f"Invalid image mode: {path.name}"
                )

            verified += 1

        dataset_root = self.resolve_path(
            "data/evaluation"
        )

        extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
            ".bmp",
            ".tif",
            ".tiff"
        }

        physical_paths = {
            path.resolve()
            for path in dataset_root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in extensions
        }

        self.require(
            physical_paths == expected_paths,
            "Unexpected or missing physical dataset images"
        )

        return {
            "expected_images": len(samples),
            "verified_images": verified,
            "physical_images": len(physical_paths),
            "failed_images": 0,
            "success": True
        }

    def verify_split_disjointness(self, samples):

        split_hashes = {
            name: {
                sample["sha256"]
                for sample in samples
                if sample["split"] == name
            }
            for name in EXPECTED_SPLIT_COUNTS
        }

        overlaps = {
            "calibration_validation": len(
                split_hashes["calibration"]
                & split_hashes["validation"]
            ),
            "calibration_test": len(
                split_hashes["calibration"]
                & split_hashes["test"]
            ),
            "validation_test": len(
                split_hashes["validation"]
                & split_hashes["test"]
            )
        }

        self.require(
            not any(overlaps.values()),
            "Cross-split SHA-256 overlap detected"
        )

        return {
            "overlaps": overlaps,
            "unique_images": len({
                sample["sha256"]
                for sample in samples
            }),
            "success": True
        }

    def verify_pixel_manifest(self, samples):

        rows = self.load_csv(
            PIXEL_MANIFEST,
            {
                "dataset",
                "filename",
                "local_path",
                "actual",
                "sha256",
                "canonical_pixel_sha256",
                "width",
                "height",
                "file_integrity_verified",
                "split"
            }
        )

        indexed = self.index_by_hash(rows)

        self.require(
            set(indexed) == {
                sample["sha256"]
                for sample in samples
            },
            "Pixel manifest membership mismatch"
        )

        pixel_hashes = set()

        for sample in samples:

            row = indexed[sample["sha256"]]

            for field in [
                "dataset",
                "filename",
                "local_path",
                "split"
            ]:

                self.require(
                    row[field] == sample[field],
                    f"Pixel manifest {field} mismatch"
                )

            for field in [
                "actual",
                "width",
                "height"
            ]:

                self.require(
                    int(row[field]) == sample[field],
                    f"Pixel manifest {field} mismatch"
                )

            self.require(
                row["file_integrity_verified"] == "True",
                "Pixel audit integrity flag is false"
            )

            pixel_hash = row["canonical_pixel_sha256"]

            self.validate_hash(pixel_hash)

            self.require(
                pixel_hash not in pixel_hashes,
                "Duplicate recorded pixel fingerprint"
            )

            pixel_hashes.add(pixel_hash)

        return {
            "manifest_entries": len(indexed),
            "unique_recorded_pixel_hashes": len(pixel_hashes),
            "pixel_hashes_recomputed": False,
            "success": True
        }

    def verify_sensitivity_exclusions(self, samples):

        rows = self.load_csv(
            SENSITIVITY_EXCLUSIONS,
            {
                "filename",
                "sha256",
                "split",
                "reason"
            }
        )

        exclusions = self.index_by_hash(rows)

        self.require(
            set(exclusions) == {EXPECTED_EXCLUDED_HASH},
            "Unexpected sensitivity exclusion set"
        )

        test_samples = {
            sample["sha256"]: sample
            for sample in samples
            if sample["split"] == "test"
        }

        for fingerprint, row in exclusions.items():

            self.require(
                fingerprint in test_samples,
                "Excluded image is not in test split"
            )

            sample = test_samples[fingerprint]

            self.require(
                row["filename"] == sample["filename"],
                "Exclusion filename mismatch"
            )

            self.require(
                sample["filename"] == "deepguard_real_0007.jpg"
                and sample["dataset"] == "deepguard"
                and sample["actual"] == 0,
                "Unexpected excluded sample"
            )

            self.require(
                row["split"] == "test",
                "Invalid exclusion split"
            )

            self.require(
                row["reason"] ==
                "SOURCE_GROUP_PRESENT_IN_DEVELOPMENT_SPLIT",
                "Invalid exclusion reason"
            )

        protocol = self.load_json(
            EVALUATION_PROTOCOL
        )

        sensitivity_protocol = protocol[
            "evaluations"
        ]["sensitivity_test"]

        self.require(
            set(sensitivity_protocol["excluded_sha256"])
            == set(exclusions),
            "Protocol exclusion mismatch"
        )

        sensitivity_samples = [
            sample
            for fingerprint, sample in test_samples.items()
            if fingerprint not in exclusions
        ]

        self.require(
            len(test_samples) == 180,
            "Invalid internal test count"
        )

        self.require(
            len(sensitivity_samples) == 179,
            "Invalid sensitivity test count"
        )

        distribution = Counter(
            (sample["dataset"], sample["actual"])
            for sample in sensitivity_samples
        )

        self.require(
            dict(distribution) == {
                ("deepguard", 0): 29,
                ("deepguard", 1): 30,
                ("stylegan", 0): 60,
                ("stylegan", 1): 60
            },
            "Sensitivity distribution mismatch"
        )

        return set(exclusions), {
            "internal_test_images": len(test_samples),
            "excluded_images": len(exclusions),
            "sensitivity_test_images": len(
                sensitivity_samples
            ),
            "excluded_sha256": sorted(exclusions),
            "success": True
        }

    def verify_all(self):

        self.verified = False
        self.samples = []
        self.excluded_hashes = set()

        checks = {}

        try:

            checks["manifest_integrity"] = (
                self.verify_manifest_integrity()
            )

            original_samples = (
                self.load_original_samples()
            )

            checks["original_manifests"] = {
                "total_images": len(original_samples),
                "success": True
            }

            samples, checks["split_assignments"] = (
                self.verify_split_assignments(
                    original_samples
                )
            )

            checks["dataset_files"] = (
                self.verify_dataset_files(samples)
            )

            checks["split_disjointness"] = (
                self.verify_split_disjointness(samples)
            )

            checks["pixel_manifest"] = (
                self.verify_pixel_manifest(samples)
            )

            exclusions, checks["sensitivity_exclusions"] = (
                self.verify_sensitivity_exclusions(samples)
            )

        except Exception as error:

            return {
                "schema_version": "1.0.0",
                "verified_at_utc": (
                    datetime.now(timezone.utc).isoformat()
                ),
                "dataset_verified": False,
                "passed_checks": len(checks),
                "total_checks": 7,
                "checks": checks,
                "error_type": type(error).__name__,
                "error": str(error)
            }

        self.samples = sorted(
            samples,
            key=lambda sample: sample["sha256"]
        )

        self.excluded_hashes = exclusions

        self.verified = True

        return {
            "schema_version": "1.0.0",
            "verified_at_utc": (
                datetime.now(timezone.utc).isoformat()
            ),
            "dataset_verified": True,
            "passed_checks": len(checks),
            "total_checks": 7,
            "total_images": len(self.samples),
            "checks": checks,
            "historical_prediction_scores_read": False,
            "independent_model_selection_test": False,
            "source_independence_guaranteed": False
        }

    def require_integrity(self):

        report = self.verify_all()

        if not report["dataset_verified"]:

            raise RuntimeError(
                f"Dataset integrity failed: {report['error']}"
            )

        return report

    def get_internal_test_samples(self):

        if not self.verified:

            raise RuntimeError(
                "Dataset integrity verification required"
            )

        return [
            dict(sample)
            for sample in self.samples
            if sample["split"] == "test"
        ]

    def get_sensitivity_test_samples(self):

        return [
            sample
            for sample in self.get_internal_test_samples()
            if sample["sha256"] not in self.excluded_hashes
        ]


def save_report(report):

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )


if __name__ == "__main__":

    print("=" * 70)
    print("DATASET SPLIT INTEGRITY VERIFICATION")
    print("=" * 70)

    verifier = DatasetSplitVerifier()

    report = verifier.verify_all()

    save_report(report)

    for name, result in report["checks"].items():

        status = (
            "PASS"
            if result["success"]
            else "FAIL"
        )

        print(f"{name:<35} {status}")

    print("\nTotal checks:", report["total_checks"])
    print("Passed checks:", report["passed_checks"])

    if not report["dataset_verified"]:

        print("Error:", report["error"])

        raise SystemExit(1)

    internal = verifier.get_internal_test_samples()

    sensitivity = (
        verifier.get_sensitivity_test_samples()
    )

    print("Total verified images:", report["total_images"])
    print("Internal test images:", len(internal))
    print("Sensitivity test images:", len(sensitivity))
    print("Dataset verified:", report["dataset_verified"])
    print("Report Saved:", REPORT_PATH)

    print("\nDATASET SPLIT INTEGRITY VERIFICATION PASSED")