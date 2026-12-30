import copy
import json
import hashlib
import tempfile
import unittest

from pathlib import Path
from collections import Counter
from unittest.mock import patch

from PIL import Image

from dataset_split_verifier import (
    DatasetSplitVerifier,
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_DATASET_COUNTS,
    EXPECTED_EXCLUDED_HASH,
    EXPECTED_PROVENANCE,
    SPLIT_MANIFEST,
    PIXEL_MANIFEST,
    SENSITIVITY_EXCLUSIONS,
    AUDIT_SUMMARY
)


class DatasetSplitVerifierTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.verifier = DatasetSplitVerifier()

        cls.report = cls.verifier.require_integrity()

        cls.samples = copy.deepcopy(
            cls.verifier.samples
        )

        cls.original_samples = (
            cls.verifier.load_original_samples()
        )

    def setUp(self):

        self.temp_directory = (
            tempfile.TemporaryDirectory()
        )

        self.addCleanup(
            self.temp_directory.cleanup
        )

        self.temp_path = Path(
            self.temp_directory.name
        )

        self.local_verifier = DatasetSplitVerifier(
            self.temp_path
        )

    def get_split_rows(self):

        return self.verifier.load_csv(
            SPLIT_MANIFEST,
            {
                "sha256",
                "dataset",
                "actual",
                "split"
            }
        )

    def get_pixel_rows(self):

        return self.verifier.load_csv(
            PIXEL_MANIFEST,
            {
                "sha256",
                "canonical_pixel_sha256"
            }
        )

    def get_exclusion_rows(self):

        return self.verifier.load_csv(
            SENSITIVITY_EXCLUSIONS,
            {
                "filename",
                "sha256",
                "split",
                "reason"
            }
        )

    def create_sample_image(self):

        relative_path = (
            "data/evaluation/real/sample.png"
        )

        path = (
            self.temp_path / relative_path
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        Image.new(
            "RGB",
            (32, 32),
            (100, 150, 200)
        ).save(path)

        sample = {
            "dataset": "deepguard",
            "filename": "sample.png",
            "local_path": relative_path,
            "actual": 0,
            "sha256": (
                hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            ),
            "width": 32,
            "height": 32,
            "split": "test"
        }

        return sample, path

    def test_01_initial_state(self):

        verifier = DatasetSplitVerifier()

        self.assertFalse(verifier.verified)
        self.assertEqual(verifier.samples, [])
        self.assertEqual(verifier.excluded_hashes, set())

    def test_02_valid_relative_path(self):

        path = self.local_verifier.resolve_path(
            "data/sample.jpg"
        )

        self.assertEqual(
            path,
            self.temp_path.resolve() / "data/sample.jpg"
        )

    def test_03_absolute_path_rejected(self):

        with self.assertRaises(ValueError):

            self.local_verifier.resolve_path(
                self.temp_path / "sample.jpg"
            )

    def test_04_path_traversal_rejected(self):

        with self.assertRaises(ValueError):

            self.local_verifier.resolve_path(
                "../outside.jpg"
            )

    def test_05_known_sha256(self):

        path = self.temp_path / "sample.txt"

        path.write_bytes(b"abc")

        self.assertEqual(
            self.local_verifier.calculate_sha256(path),
            hashlib.sha256(b"abc").hexdigest()
        )

    def test_06_invalid_hash_length(self):

        with self.assertRaises(ValueError):

            self.local_verifier.validate_hash("abc")

    def test_07_invalid_hash_characters(self):

        with self.assertRaises(ValueError):

            self.local_verifier.validate_hash(
                "z" * 64
            )

    def test_08_duplicate_hash_rejected(self):

        rows = [
            {"sha256": "a" * 64},
            {"sha256": "a" * 64}
        ]

        with self.assertRaises(ValueError):

            self.local_verifier.index_by_hash(rows)

    def test_09_missing_csv(self):

        with self.assertRaises(FileNotFoundError):

            self.local_verifier.load_csv(
                "missing.csv",
                {"sha256"}
            )

    def test_10_missing_csv_columns(self):

        path = self.temp_path / "sample.csv"

        path.write_text(
            "filename\nsample.jpg\n"
        )

        with self.assertRaises(ValueError):

            self.local_verifier.load_csv(
                "sample.csv",
                {"sha256"}
            )

    def test_11_empty_csv_rejected(self):

        path = self.temp_path / "sample.csv"

        path.write_text("sha256\n")

        with self.assertRaises(ValueError):

            self.local_verifier.load_csv(
                "sample.csv",
                {"sha256"}
            )

    def test_12_real_manifest_integrity(self):

        report = (
            self.verifier.verify_manifest_integrity()
        )

        self.assertTrue(report["success"])

        self.assertEqual(
            report["passed"],
            len(EXPECTED_PROVENANCE)
        )

    def test_13_modified_provenance_hash(self):

        audit = self.verifier.load_json(
            AUDIT_SUMMARY
        )

        audit["provenance"][
            "split_manifest"
        ]["sha256"] = "0" * 64

        with patch.object(
            self.verifier,
            "load_json",
            return_value=audit
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_manifest_integrity()

    def test_14_invalid_provenance_path(self):

        audit = self.verifier.load_json(
            AUDIT_SUMMARY
        )

        audit["provenance"][
            "split_manifest"
        ]["path"] = "../outside.csv"

        with patch.object(
            self.verifier,
            "load_json",
            return_value=audit
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_manifest_integrity()

    def test_15_original_manifest_count(self):

        self.assertEqual(
            len(self.original_samples),
            600
        )

    def test_16_original_dataset_distribution(self):

        counts = Counter(
            sample["dataset"]
            for sample in self.original_samples.values()
        )

        self.assertEqual(
            dict(counts),
            EXPECTED_DATASET_COUNTS
        )

    def test_17_original_class_balance(self):

        counts = Counter(
            sample["actual"]
            for sample in self.original_samples.values()
        )

        self.assertEqual(
            dict(counts),
            {0: 300, 1: 300}
        )

    def test_18_real_split_assignments(self):

        samples, report = (
            self.verifier.verify_split_assignments(
                self.original_samples
            )
        )

        self.assertTrue(report["success"])

        self.assertEqual(len(samples), 600)

        self.assertEqual(
            report["split_counts"],
            EXPECTED_SPLIT_COUNTS
        )

    def test_19_missing_split_sample(self):

        rows = self.get_split_rows()

        rows.pop()

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_split_assignments(
                    self.original_samples
                )

    def test_20_duplicate_split_sample(self):

        rows = self.get_split_rows()

        rows[-1] = copy.deepcopy(rows[0])

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_split_assignments(
                    self.original_samples
                )

    def test_21_invalid_split_label(self):

        rows = self.get_split_rows()

        rows[0]["actual"] = str(
            1 - int(rows[0]["actual"])
        )

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_split_assignments(
                    self.original_samples
                )

    def test_22_invalid_split_dataset(self):

        rows = self.get_split_rows()

        rows[0]["dataset"] = "unknown"

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_split_assignments(
                    self.original_samples
                )

    def test_23_invalid_split_assignment(self):

        rows = self.get_split_rows()

        rows[0]["split"] = "unknown"

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_split_assignments(
                    self.original_samples
                )

    def test_24_split_distribution_mismatch(self):

        rows = self.get_split_rows()

        rows[0]["split"] = (
            "test"
            if rows[0]["split"] != "test"
            else "validation"
        )

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_split_assignments(
                    self.original_samples
                )

    def test_25_real_dataset_file_integrity(self):

        report = self.verifier.verify_dataset_files(
            self.samples
        )

        self.assertTrue(report["success"])

        self.assertEqual(
            report["verified_images"],
            600
        )

    def test_26_valid_temporary_image(self):

        sample, path = self.create_sample_image()

        report = (
            self.local_verifier.verify_dataset_files(
                [sample]
            )
        )

        self.assertTrue(report["success"])

        self.assertEqual(
            report["verified_images"],
            1
        )

    def test_27_missing_image(self):

        sample, path = self.create_sample_image()

        path.unlink()

        with self.assertRaises(ValueError):

            self.local_verifier.verify_dataset_files(
                [sample]
            )

    def test_28_corrupted_image(self):

        sample, path = self.create_sample_image()

        path.write_bytes(b"corrupted image")

        with self.assertRaises(ValueError):

            self.local_verifier.verify_dataset_files(
                [sample]
            )

    def test_29_image_dimension_mismatch(self):

        sample, path = self.create_sample_image()

        sample["width"] = 100

        with self.assertRaises(ValueError):

            self.local_verifier.verify_dataset_files(
                [sample]
            )

    def test_30_unexpected_physical_image(self):

        sample, path = self.create_sample_image()

        extra_path = path.parent / "extra.png"

        Image.new(
            "RGB",
            (32, 32)
        ).save(extra_path)

        with self.assertRaises(ValueError):

            self.local_verifier.verify_dataset_files(
                [sample]
            )

    def test_31_duplicate_image_path(self):

        sample, path = self.create_sample_image()

        with self.assertRaises(ValueError):

            self.local_verifier.verify_dataset_files(
                [sample, copy.deepcopy(sample)]
            )

    def test_32_real_split_disjointness(self):

        report = (
            self.verifier.verify_split_disjointness(
                self.samples
            )
        )

        self.assertTrue(report["success"])

        self.assertFalse(
            any(report["overlaps"].values())
        )

    def test_33_cross_split_overlap(self):

        samples = copy.deepcopy(self.samples)

        duplicate = copy.deepcopy(samples[0])

        duplicate["split"] = (
            "test"
            if duplicate["split"] != "test"
            else "calibration"
        )

        samples.append(duplicate)

        with self.assertRaises(ValueError):

            self.verifier.verify_split_disjointness(
                samples
            )

    def test_34_real_pixel_manifest(self):

        report = self.verifier.verify_pixel_manifest(
            self.samples
        )

        self.assertTrue(report["success"])

        self.assertEqual(
            report["unique_recorded_pixel_hashes"],
            600
        )

    def test_35_duplicate_pixel_fingerprint(self):

        rows = self.get_pixel_rows()

        rows[1]["canonical_pixel_sha256"] = (
            rows[0]["canonical_pixel_sha256"]
        )

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_pixel_manifest(
                    self.samples
                )

    def test_36_pixel_manifest_label_mismatch(self):

        rows = self.get_pixel_rows()

        rows[0]["actual"] = str(
            1 - int(rows[0]["actual"])
        )

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_pixel_manifest(
                    self.samples
                )

    def test_37_real_sensitivity_exclusion(self):

        exclusions, report = (
            self.verifier.verify_sensitivity_exclusions(
                self.samples
            )
        )

        self.assertTrue(report["success"])

        self.assertEqual(
            exclusions,
            {EXPECTED_EXCLUDED_HASH}
        )

        self.assertEqual(
            report["sensitivity_test_images"],
            179
        )

    def test_38_invalid_exclusion_hash(self):

        rows = self.get_exclusion_rows()

        rows[0]["sha256"] = "0" * 64

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_sensitivity_exclusions(
                    self.samples
                )

    def test_39_invalid_exclusion_reason(self):

        rows = self.get_exclusion_rows()

        rows[0]["reason"] = "UNKNOWN"

        with patch.object(
            self.verifier,
            "load_csv",
            return_value=rows
        ):

            with self.assertRaises(ValueError):

                self.verifier.verify_sensitivity_exclusions(
                    self.samples
                )

    def test_40_unverified_internal_access(self):

        verifier = DatasetSplitVerifier()

        with self.assertRaises(RuntimeError):

            verifier.get_internal_test_samples()

    def test_41_unverified_sensitivity_access(self):

        verifier = DatasetSplitVerifier()

        with self.assertRaises(RuntimeError):

            verifier.get_sensitivity_test_samples()

    def test_42_verified_internal_access(self):

        samples = (
            self.verifier.get_internal_test_samples()
        )

        self.assertEqual(len(samples), 180)

        self.assertTrue(
            all(
                sample["split"] == "test"
                for sample in samples
            )
        )

    def test_43_verified_sensitivity_access(self):

        samples = (
            self.verifier.get_sensitivity_test_samples()
        )

        self.assertEqual(len(samples), 179)

        self.assertNotIn(
            EXPECTED_EXCLUDED_HASH,
            {
                sample["sha256"]
                for sample in samples
            }
        )

    def test_44_sensitivity_subset_integrity(self):

        internal = {
            sample["sha256"]
            for sample in
            self.verifier.get_internal_test_samples()
        }

        sensitivity = {
            sample["sha256"]
            for sample in
            self.verifier.get_sensitivity_test_samples()
        }

        self.assertTrue(sensitivity < internal)

        self.assertEqual(
            internal - sensitivity,
            {EXPECTED_EXCLUDED_HASH}
        )

    def test_45_returned_samples_are_independent(self):

        samples = (
            self.verifier.get_internal_test_samples()
        )

        original_label = samples[0]["actual"]

        samples[0]["actual"] = 99

        restored = (
            self.verifier.get_internal_test_samples()
        )

        self.assertEqual(
            restored[0]["actual"],
            original_label
        )

    def test_46_complete_verification(self):

        self.assertTrue(
            self.report["dataset_verified"]
        )

        self.assertEqual(
            self.report["passed_checks"],
            7
        )

        self.assertEqual(
            self.report["total_images"],
            600
        )

    def test_47_failure_clears_verified_state(self):

        verifier = DatasetSplitVerifier()

        verifier.require_integrity()

        self.assertTrue(verifier.verified)

        with patch.object(
            verifier,
            "verify_manifest_integrity",
            side_effect=ValueError(
                "Simulated manifest corruption"
            )
        ):

            report = verifier.verify_all()

        self.assertFalse(
            report["dataset_verified"]
        )

        self.assertFalse(verifier.verified)

        self.assertEqual(verifier.samples, [])

        self.assertEqual(
            verifier.excluded_hashes,
            set()
        )

        with self.assertRaises(RuntimeError):

            verifier.get_internal_test_samples()

    def test_48_require_integrity_failure(self):

        verifier = DatasetSplitVerifier()

        with patch.object(
            verifier,
            "verify_manifest_integrity",
            side_effect=ValueError(
                "Simulated verification failure"
            )
        ):

            with self.assertRaises(RuntimeError):

                verifier.require_integrity()

    def test_49_report_json_serialization(self):

        serialized = json.dumps(
            self.report,
            allow_nan=False
        )

        restored = json.loads(serialized)

        self.assertEqual(
            restored,
            self.report
        )

    def test_50_historical_prediction_access(self):

        verifier = DatasetSplitVerifier()

        with patch.object(
            verifier,
            "resolve_path",
            wraps=verifier.resolve_path
        ) as resolver:

            report = verifier.require_integrity()

        accessed_paths = [
            str(call.args[0])
            for call in resolver.call_args_list
        ]

        self.assertFalse(
            any(
                "predictions.csv" in path
                for path in accessed_paths
            )
        )

        self.assertFalse(
            report["historical_prediction_scores_read"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)