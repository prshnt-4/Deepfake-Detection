import unittest

from unittest.mock import patch

from community_forensics import CommunityForensicsDetector


class RuntimeIntegrityTests(unittest.TestCase):

    def setUp(self):

        self.detector = CommunityForensicsDetector()

        self.addCleanup(self.detector.unload)

    def test_initial_integrity_state(self):

        identity = self.detector.model_identity()

        self.assertFalse(identity["loaded"])
        self.assertFalse(identity["artifact_integrity_verified"])

    def test_repository_mismatch(self):

        self.detector.model_id = "invalid/model"

        with patch(
            "community_forensics.AutoImageProcessor.from_pretrained"
        ) as processor_loader, patch(
            "community_forensics.AutoModelForImageClassification.from_pretrained"
        ) as model_loader:

            with self.assertRaisesRegex(
                RuntimeError,
                "Model repository mismatch"
            ):

                self.detector.load()

            processor_loader.assert_not_called()
            model_loader.assert_not_called()

        self.assertFalse(
            self.detector.model_identity()["loaded"]
        )

    def test_revision_mismatch(self):

        self.detector.model_revision = "a" * 40

        with patch(
            "community_forensics.AutoImageProcessor.from_pretrained"
        ) as processor_loader, patch(
            "community_forensics.AutoModelForImageClassification.from_pretrained"
        ) as model_loader:

            with self.assertRaisesRegex(
                RuntimeError,
                "Model revision mismatch"
            ):

                self.detector.load()

            processor_loader.assert_not_called()
            model_loader.assert_not_called()

        self.assertFalse(
            self.detector.model_identity()["loaded"]
        )

    def test_corrupted_artifact_blocks_loading(self):

        with patch.object(
            self.detector.artifact_verifier,
            "require_integrity",
            side_effect=RuntimeError(
                "Model artifact integrity failed"
            )
        ), patch(
            "community_forensics.AutoImageProcessor.from_pretrained"
        ) as processor_loader, patch(
            "community_forensics.AutoModelForImageClassification.from_pretrained"
        ) as model_loader:

            with self.assertRaisesRegex(
                RuntimeError,
                "Model artifact integrity failed"
            ):

                self.detector.load()

            processor_loader.assert_not_called()
            model_loader.assert_not_called()

        identity = self.detector.model_identity()

        self.assertFalse(identity["loaded"])
        self.assertFalse(identity["artifact_integrity_verified"])

    def test_missing_artifact_blocks_loading(self):

        with patch.object(
            self.detector.artifact_verifier,
            "require_integrity",
            side_effect=FileNotFoundError(
                "Model artifact missing"
            )
        ), patch(
            "community_forensics.AutoImageProcessor.from_pretrained"
        ) as processor_loader, patch(
            "community_forensics.AutoModelForImageClassification.from_pretrained"
        ) as model_loader:

            with self.assertRaises(FileNotFoundError):

                self.detector.load()

            processor_loader.assert_not_called()
            model_loader.assert_not_called()

        self.assertFalse(
            self.detector.model_identity()["loaded"]
        )

    def test_prediction_blocked_after_integrity_failure(self):

        with patch.object(
            self.detector.artifact_verifier,
            "require_integrity",
            side_effect=RuntimeError(
                "Model artifact integrity failed"
            )
        ):

            with self.assertRaises(RuntimeError):

                self.detector.load()

        with self.assertRaisesRegex(
            RuntimeError,
            "Model not loaded"
        ):

            self.detector.predict(None)

    def test_successful_runtime_integrity(self):

        self.detector.load()

        identity = self.detector.model_identity()

        self.assertTrue(identity["loaded"])
        self.assertTrue(identity["artifact_integrity_verified"])

        self.assertEqual(
            self.detector.integrity_report["verified_artifacts"],
            3
        )

    def test_unload_clears_integrity_state(self):

        self.detector.load()

        self.detector.unload()

        identity = self.detector.model_identity()

        self.assertFalse(identity["loaded"])
        self.assertFalse(identity["artifact_integrity_verified"])
        self.assertIsNone(self.detector.integrity_report)

    def test_repeated_load_skips_reverification(self):

        with patch.object(
            self.detector.artifact_verifier,
            "require_integrity",
            wraps=self.detector.artifact_verifier.require_integrity
        ) as verifier:

            self.detector.load()
            self.detector.load()

            self.assertEqual(verifier.call_count, 1)

    def test_reload_requires_reverification(self):

        with patch.object(
            self.detector.artifact_verifier,
            "require_integrity",
            wraps=self.detector.artifact_verifier.require_integrity
        ) as verifier:

            self.detector.load()

            self.detector.unload()

            self.detector.load()

            self.assertEqual(verifier.call_count, 2)

    def test_runtime_verification_uses_offline_mode(self):

        with patch.object(
            self.detector.artifact_verifier,
            "require_integrity",
            wraps=self.detector.artifact_verifier.require_integrity
        ) as verifier:

            self.detector.load()

            verifier.assert_called_once_with(
                local_files_only=True
            )

    def test_processor_failure_does_not_mark_model_loaded(self):

        with patch(
            "community_forensics.AutoImageProcessor.from_pretrained",
            side_effect=RuntimeError(
                "Processor loading failed"
            )
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "Processor loading failed"
            ):

                self.detector.load()

        identity = self.detector.model_identity()

        self.assertFalse(identity["loaded"])
        self.assertFalse(identity["artifact_integrity_verified"])

    def test_model_failure_does_not_mark_model_loaded(self):

        with patch(
            "community_forensics.AutoModelForImageClassification.from_pretrained",
            side_effect=RuntimeError(
                "Model loading failed"
            )
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "Model loading failed"
            ):

                self.detector.load()

        identity = self.detector.model_identity()

        self.assertFalse(identity["loaded"])
        self.assertFalse(identity["artifact_integrity_verified"])


if __name__ == "__main__":

    unittest.main(verbosity=2)