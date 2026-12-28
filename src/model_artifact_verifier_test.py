import copy
import json
import hashlib
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from model_artifact_verifier import (
    ModelArtifactVerifier,
    CONFIG_PATH,
    EXPECTED_ARTIFACTS
)


class ModelArtifactVerifierTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        with open(CONFIG_PATH) as file:
            cls.original_config = json.load(file)

        cls.verifier = ModelArtifactVerifier()

    def create_config(self, config):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        path = Path(directory.name) / "model_artifacts.json"

        with open(path, "w") as file:
            json.dump(config, file)

        return path

    def create_artifact(self, content):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        path = Path(directory.name) / "artifact.bin"

        path.write_bytes(content)

        return path

    def test_valid_configuration(self):

        verifier = ModelArtifactVerifier()

        self.assertEqual(
            verifier.config["schema_version"],
            "1.0.0"
        )

    def test_missing_configuration(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        path = Path(directory.name) / "missing.json"

        with self.assertRaises(FileNotFoundError):
            ModelArtifactVerifier(path)

    def test_missing_configuration_field(self):

        config = copy.deepcopy(self.original_config)

        del config["model_revision"]

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_schema_version(self):

        config = copy.deepcopy(self.original_config)

        config["schema_version"] = "99.0.0"

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_model_key(self):

        config = copy.deepcopy(self.original_config)

        config["model_key"] = "unknown_model"

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_model_repository(self):

        config = copy.deepcopy(self.original_config)

        config["model_id"] = "unknown/model"

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_model_revision(self):

        config = copy.deepcopy(self.original_config)

        config["model_revision"] = "main"

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_revision_length(self):

        config = copy.deepcopy(self.original_config)

        config["model_revision"] = "a" * 39

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_weight_format(self):

        config = copy.deepcopy(self.original_config)

        config["weight_format"] = "pickle"

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_hash_algorithm(self):

        config = copy.deepcopy(self.original_config)

        config["hash_algorithm"] = "md5"

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_missing_artifact_definition(self):

        config = copy.deepcopy(self.original_config)

        del config["artifacts"]["config.json"]

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_unexpected_artifact_definition(self):

        config = copy.deepcopy(self.original_config)

        config["artifacts"]["unknown.bin"] = "a" * 64

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_sha256_length(self):

        config = copy.deepcopy(self.original_config)

        config["artifacts"]["config.json"] = "a" * 63

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_sha256_characters(self):

        config = copy.deepcopy(self.original_config)

        config["artifacts"]["config.json"] = "z" * 64

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_invalid_sha256_type(self):

        config = copy.deepcopy(self.original_config)

        config["artifacts"]["config.json"] = 12345

        path = self.create_config(config)

        with self.assertRaises(ValueError):
            ModelArtifactVerifier(path)

    def test_known_sha256(self):

        path = self.create_artifact(b"abc")

        expected = (
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad"
        )

        actual = self.verifier.calculate_sha256(path)

        self.assertEqual(actual, expected)

    def test_empty_file_sha256(self):

        path = self.create_artifact(b"")

        expected = hashlib.sha256(b"").hexdigest()

        actual = self.verifier.calculate_sha256(path)

        self.assertEqual(actual, expected)

    def test_multichunk_sha256(self):

        content = b"deepfake" * 300000

        path = self.create_artifact(content)

        expected = hashlib.sha256(content).hexdigest()

        actual = self.verifier.calculate_sha256(path)

        self.assertEqual(actual, expected)

    def test_unsupported_artifact_resolution(self):

        with self.assertRaises(ValueError):

            self.verifier.resolve_artifact(
                "unknown.bin"
            )

    def test_missing_artifact_file(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        missing_path = Path(directory.name) / "missing.json"

        with patch(
            "model_artifact_verifier.hf_hub_download",
            return_value=str(missing_path)
        ):

            with self.assertRaises(FileNotFoundError):

                self.verifier.resolve_artifact(
                    "config.json"
                )

    def test_valid_artifact_fingerprint(self):

        content = b"valid artifact"

        path = self.create_artifact(content)

        config = copy.deepcopy(self.original_config)

        config["artifacts"]["config.json"] = (
            hashlib.sha256(content).hexdigest()
        )

        verifier = ModelArtifactVerifier(
            self.create_config(config)
        )

        with patch.object(
            verifier,
            "resolve_artifact",
            return_value=path
        ):

            result = verifier.verify_artifact(
                "config.json"
            )

        self.assertTrue(result["verified"])

        self.assertEqual(
            result["expected_sha256"],
            result["actual_sha256"]
        )

    def test_corrupted_artifact_detection(self):

        path = self.create_artifact(
            b"corrupted artifact"
        )

        with patch.object(
            self.verifier,
            "resolve_artifact",
            return_value=path
        ):

            result = self.verifier.verify_artifact(
                "model.safetensors"
            )

        self.assertFalse(result["verified"])

        self.assertNotEqual(
            result["expected_sha256"],
            result["actual_sha256"]
        )

    def test_modified_artifact_detection(self):

        original = b"original artifact"

        path = self.create_artifact(original)

        config = copy.deepcopy(self.original_config)

        config["artifacts"]["config.json"] = (
            hashlib.sha256(original).hexdigest()
        )

        verifier = ModelArtifactVerifier(
            self.create_config(config)
        )

        path.write_bytes(b"modified artifact")

        with patch.object(
            verifier,
            "resolve_artifact",
            return_value=path
        ):

            result = verifier.verify_artifact(
                "config.json"
            )

        self.assertFalse(result["verified"])

    def test_integrity_failure_enforcement(self):

        report = {
            "integrity_verified": False,
            "artifacts": [
                {
                    "filename": "model.safetensors",
                    "verified": False
                }
            ]
        }

        with patch.object(
            self.verifier,
            "verify_all",
            return_value=report
        ):

            with self.assertRaises(RuntimeError):

                self.verifier.require_integrity()

    def test_integrity_success_enforcement(self):

        report = {
            "integrity_verified": True,
            "artifacts": []
        }

        with patch.object(
            self.verifier,
            "verify_all",
            return_value=report
        ):

            result = self.verifier.require_integrity()

        self.assertTrue(
            result["integrity_verified"]
        )

    def test_pinned_revision_resolution(self):

        path = self.create_artifact(b"artifact")

        with patch(
            "model_artifact_verifier.hf_hub_download",
            return_value=str(path)
        ) as download:

            result = self.verifier.resolve_artifact(
                "config.json",
                local_files_only=True
            )

        download.assert_called_once_with(
            repo_id=self.verifier.model_id,
            filename="config.json",
            revision=self.verifier.model_revision,
            local_files_only=True
        )

        self.assertEqual(result, path)

    def test_real_cached_artifact_integrity(self):

        report = self.verifier.verify_all(
            local_files_only=True
        )

        self.assertTrue(
            report["integrity_verified"]
        )

        self.assertEqual(
            report["total_artifacts"],
            3
        )

        self.assertEqual(
            report["verified_artifacts"],
            3
        )

        self.assertEqual(
            report["failed_artifacts"],
            0
        )

    def test_expected_artifact_set(self):

        self.assertEqual(
            set(self.verifier.config["artifacts"]),
            EXPECTED_ARTIFACTS
        )

    def test_report_json_serialization(self):

        report = self.verifier.verify_all(
            local_files_only=True
        )

        serialized = json.dumps(
            report,
            allow_nan=False
        )

        reconstructed = json.loads(serialized)

        self.assertEqual(
            report,
            reconstructed
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
    