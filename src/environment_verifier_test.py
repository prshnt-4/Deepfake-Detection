import copy
import json
import hashlib
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from environment_verifier import (
    EnvironmentVerifier,
    MANIFEST_PATH,
    EXPECTED_ARTIFACTS
)


class EnvironmentVerifierTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.original_manifest = json.loads(
            MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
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

        self.manifest = copy.deepcopy(
            self.original_manifest
        )

    def create_verifier(self, manifest=None):

        path = (
            self.temp_path / "manifest.json"
        )

        data = (
            self.manifest
            if manifest is None
            else manifest
        )

        path.write_text(
            json.dumps(data),
            encoding="utf-8"
        )

        return EnvironmentVerifier(path)

    def test_01_valid_manifest(self):

        verifier = self.create_verifier()

        self.assertEqual(
            verifier.manifest["schema_version"],
            "1.0.0"
        )

    def test_02_missing_manifest(self):

        with self.assertRaises(FileNotFoundError):

            EnvironmentVerifier(
                self.temp_path / "missing.json"
            )

    def test_03_invalid_json(self):

        path = self.temp_path / "invalid.json"

        path.write_text("{invalid")

        with self.assertRaises(
            json.JSONDecodeError
        ):

            EnvironmentVerifier(path)

    def test_04_missing_required_section(self):

        del self.manifest["environment"]

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_05_invalid_schema_version(self):

        self.manifest["schema_version"] = "2.0.0"

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_06_invalid_manifest_version(self):

        self.manifest["manifest_version"] = "2.0.0"

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_07_invalid_hash_algorithm(self):

        self.manifest["hash_algorithm"] = "md5"

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_08_invalid_artifact_count(self):

        self.manifest["artifact_count"] = 100

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_09_missing_artifact_entry(self):

        del self.manifest["artifacts"][
            "system_metadata"
        ]

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_10_unexpected_artifact_entry(self):

        self.manifest["artifacts"]["unexpected"] = {
            "path": "unexpected.txt",
            "size_bytes": 1,
            "sha256": "a" * 64
        }

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_11_invalid_artifact_path(self):

        self.manifest["artifacts"][
            "system_metadata"
        ]["path"] = "../outside.json"

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_12_invalid_fingerprint_length(self):

        self.manifest["artifacts"][
            "system_metadata"
        ]["sha256"] = "abc"

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_13_invalid_fingerprint_characters(self):

        self.manifest["artifacts"][
            "system_metadata"
        ]["sha256"] = "z" * 64

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_14_invalid_fingerprint_type(self):

        self.manifest["artifacts"][
            "system_metadata"
        ]["sha256"] = 123

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_15_invalid_artifact_size(self):

        self.manifest["artifacts"][
            "system_metadata"
        ]["size_bytes"] = -1

        with self.assertRaises(ValueError):

            self.create_verifier()

    def test_16_known_sha256(self):

        path = self.temp_path / "sample.txt"

        path.write_bytes(b"abc")

        expected = hashlib.sha256(
            b"abc"
        ).hexdigest()

        actual = (
            EnvironmentVerifier.calculate_sha256(
                path
            )
        )

        self.assertEqual(actual, expected)

    def test_17_real_artifact_integrity(self):

        verifier = self.create_verifier()

        report = verifier.verify_artifacts()

        self.assertTrue(report["success"])

        self.assertEqual(
            report["passed"],
            len(EXPECTED_ARTIFACTS)
        )

    def test_18_artifact_hash_mismatch(self):

        self.manifest["artifacts"][
            "system_metadata"
        ]["sha256"] = "0" * 64

        verifier = self.create_verifier()

        report = verifier.verify_artifacts()

        self.assertFalse(report["success"])

        self.assertEqual(report["passed"], 6)

    def test_19_artifact_size_mismatch(self):

        self.manifest["artifacts"][
            "system_metadata"
        ]["size_bytes"] += 1

        verifier = self.create_verifier()

        report = verifier.verify_artifacts()

        self.assertFalse(report["success"])

    def test_20_missing_artifact_files(self):

        verifier = self.create_verifier()

        with patch(
            "environment_verifier.BASE_DIR",
            self.temp_path
        ):

            report = verifier.verify_artifacts()

        self.assertFalse(report["success"])

        self.assertEqual(report["passed"], 0)

    def test_21_real_dependency_snapshot(self):

        verifier = self.create_verifier()

        report = verifier.verify_dependencies()

        self.assertTrue(report["success"])

        self.assertEqual(
            report["matching_packages"],
            89
        )

    def test_22_missing_dependency(self):

        verifier = self.create_verifier()

        with patch.object(
            verifier,
            "read_dependency_snapshot",
            return_value={
                "missing-test-package": "1.0.0"
            }
        ), patch(
            "environment_verifier.distributions",
            return_value=[]
        ):

            report = verifier.verify_dependencies()

        self.assertFalse(report["success"])

        self.assertIn(
            "missing-test-package",
            report["missing_packages"]
        )

    def test_23_unexpected_dependency(self):

        verifier = self.create_verifier()

        installed = [
            SimpleNamespace(
                metadata={"Name": "numpy"},
                version="2.4.6"
            ),
            SimpleNamespace(
                metadata={"Name": "extra-package"},
                version="1.0.0"
            )
        ]

        verifier.manifest["environment"][
            "python_dependency_count"
        ] = 1

        with patch.object(
            verifier,
            "read_dependency_snapshot",
            return_value={"numpy": "2.4.6"}
        ), patch(
            "environment_verifier.distributions",
            return_value=installed
        ):

            report = verifier.verify_dependencies()

        self.assertFalse(report["success"])

        self.assertIn(
            "extra-package",
            report["unexpected_packages"]
        )

    def test_24_dependency_version_mismatch(self):

        verifier = self.create_verifier()

        installed = [
            SimpleNamespace(
                metadata={"Name": "numpy"},
                version="1.0.0"
            )
        ]

        verifier.manifest["environment"][
            "python_dependency_count"
        ] = 1

        with patch.object(
            verifier,
            "read_dependency_snapshot",
            return_value={"numpy": "2.4.6"}
        ), patch(
            "environment_verifier.distributions",
            return_value=installed
        ):

            report = verifier.verify_dependencies()

        self.assertFalse(report["success"])

        self.assertEqual(
            len(report["version_mismatches"]),
            1
        )

    def test_25_dependency_count_mismatch(self):

        self.manifest["environment"][
            "python_dependency_count"
        ] = 100

        verifier = self.create_verifier()

        report = verifier.verify_dependencies()

        self.assertFalse(report["success"])

        self.assertFalse(
            report["snapshot_count_matches"]
        )

    def test_26_real_runtime_environment(self):

        verifier = self.create_verifier()

        report = verifier.verify_runtime()

        self.assertTrue(report["success"])

        self.assertEqual(
            report["passed"],
            report["total"]
        )

    def test_27_python_version_mismatch(self):

        self.manifest["environment"][
            "python_version"
        ] = "0.0.0"

        verifier = self.create_verifier()

        report = verifier.verify_runtime()

        self.assertFalse(report["success"])

    def test_28_architecture_mismatch(self):

        self.manifest["environment"][
            "architecture"
        ] = "invalid-architecture"

        verifier = self.create_verifier()

        report = verifier.verify_runtime()

        self.assertFalse(report["success"])

    def test_29_device_mismatch(self):

        self.manifest["environment"][
            "device"
        ] = "invalid-device"

        verifier = self.create_verifier()

        report = verifier.verify_runtime()

        self.assertFalse(report["success"])

    def test_30_real_configuration_consistency(self):

        verifier = self.create_verifier()

        report = verifier.verify_configurations()

        self.assertTrue(report["success"])

        self.assertEqual(
            report["passed"],
            report["total"]
        )

    def test_31_model_revision_mismatch(self):

        self.manifest["model"][
            "model_revision"
        ] = "0" * 40

        verifier = self.create_verifier()

        report = verifier.verify_configurations()

        self.assertFalse(report["success"])

    def test_32_decision_threshold_mismatch(self):

        self.manifest["inference"][
            "decision_threshold"
        ] = 0.99

        verifier = self.create_verifier()

        report = verifier.verify_configurations()

        self.assertFalse(report["success"])

    def test_33_entropy_threshold_mismatch(self):

        self.manifest["inference"][
            "entropy_threshold"
        ] = 0.01

        verifier = self.create_verifier()

        report = verifier.verify_configurations()

        self.assertFalse(report["success"])

    def test_34_real_model_artifact_integrity(self):

        verifier = self.create_verifier()

        report = verifier.verify_model_artifacts()

        self.assertTrue(report["success"])

        self.assertEqual(report["passed"], 3)

    def test_35_artifact_failure_skips_checks(self):

        verifier = self.create_verifier()

        with patch.object(
            verifier,
            "verify_artifacts",
            return_value={"success": False}
        ), patch.object(
            verifier,
            "verify_dependencies"
        ) as dependencies:

            report = verifier.verify_all()

        dependencies.assert_not_called()

        self.assertFalse(
            report["environment_verified"]
        )

        self.assertTrue(
            report["checks"][
                "python_dependencies"
            ]["skipped"]
        )

        self.assertEqual(
            report["passed_checks"],
            0
        )

    def test_36_verification_exception(self):

        verifier = self.create_verifier()

        with patch.object(
            verifier,
            "verify_dependencies",
            side_effect=RuntimeError(
                "Simulated failure"
            )
        ):

            report = verifier.verify_all()

        self.assertFalse(
            report["environment_verified"]
        )

        self.assertEqual(
            report["checks"][
                "python_dependencies"
            ]["error_type"],
            "RuntimeError"
        )

    def test_37_require_environment_success(self):

        verifier = self.create_verifier()

        report = verifier.require_environment()

        self.assertTrue(
            report["environment_verified"]
        )

        self.assertEqual(
            report["passed_checks"],
            5
        )

    def test_38_require_environment_failure(self):

        verifier = self.create_verifier()

        with patch.object(
            verifier,
            "verify_all",
            return_value={
                "environment_verified": False,
                "checks": {
                    "artifact_integrity": {
                        "success": False
                    }
                }
            }
        ):

            with self.assertRaises(RuntimeError):

                verifier.require_environment()

    def test_39_complete_environment_verification(self):

        verifier = self.create_verifier()

        report = verifier.verify_all()

        self.assertTrue(
            report["environment_verified"]
        )

        self.assertEqual(
            report["total_checks"],
            5
        )

        self.assertEqual(
            report["passed_checks"],
            5
        )

    def test_40_report_json_serialization(self):

        verifier = self.create_verifier()

        report = verifier.verify_all()

        serialized = json.dumps(
            report,
            allow_nan=False
        )

        restored = json.loads(serialized)

        self.assertEqual(
            report,
            restored
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)