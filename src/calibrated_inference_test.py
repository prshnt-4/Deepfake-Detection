import json
import unittest
import cv2
import numpy as np

from pathlib import Path
from PIL import Image
from unittest.mock import patch

from calibrated_inference_engine import CalibratedInferenceEngine


ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "assets" / "images"


class CalibratedInferenceTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.image_paths = sorted([
            path
            for path in IMAGE_DIR.iterdir()
            if path.suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
                ".webp"
            }
        ])

        if not cls.image_paths:

            raise RuntimeError(
                "No demonstration images available"
            )

        cls.engine = CalibratedInferenceEngine()

        cls.addClassCleanup(
            cls.engine.unload
        )

        cls.engine.load()

        cls.image_path = cls.image_paths[0]

        with Image.open(cls.image_path) as image:

            cls.image = image.convert("RGB")

        cls.rgb = np.array(cls.image)

        cls.bgr = cv2.cvtColor(
            cls.rgb,
            cv2.COLOR_RGB2BGR
        )

        cls.result = cls.engine.predict(
            cls.image
        )

    def test_model_loaded(self):

        self.assertTrue(
            self.engine.loaded
        )

    def test_model_identity(self):

        self.assertEqual(
            self.result["model"],
            self.engine.config.model_name
        )

    def test_prediction_labels(self):

        self.assertIn(
            self.result["prediction"],
            ["REAL", "FAKE", "INCONCLUSIVE"]
        )

    def test_prediction_id(self):

        labels = {
            -1: "INCONCLUSIVE",
            0: "REAL",
            1: "FAKE"
        }

        self.assertEqual(
            labels[self.result["prediction_id"]],
            self.result["prediction"]
        )

    def test_raw_probability_range(self):

        probability = self.result[
            "raw_fake_probability"
        ]

        self.assertGreaterEqual(
            probability,
            0.0
        )

        self.assertLessEqual(
            probability,
            1.0
        )

    def test_calibrated_probability_range(self):

        probability = self.result[
            "calibrated_fake_probability"
        ]

        self.assertGreaterEqual(
            probability,
            0.0
        )

        self.assertLessEqual(
            probability,
            1.0
        )

    def test_raw_probability_complement(self):

        total = (
            self.result["raw_fake_probability"]
            + self.result["raw_real_probability"]
        )

        self.assertAlmostEqual(
            total,
            1.0,
            places=12
        )

    def test_calibrated_probability_complement(self):

        total = (
            self.result["calibrated_fake_probability"]
            + self.result["calibrated_real_probability"]
        )

        self.assertAlmostEqual(
            total,
            1.0,
            places=12
        )

    def test_calibration_consistency(self):

        expected = self.engine.calibrator.calibrate(
            self.result["raw_fake_probability"]
        )

        self.assertAlmostEqual(
            expected,
            self.result["calibrated_fake_probability"],
            places=12
        )

    def test_entropy_consistency(self):

        expected = (
            self.engine.decision_engine.calculate_entropy(
                self.result["calibrated_fake_probability"]
            )
        )

        self.assertAlmostEqual(
            expected,
            self.result["predictive_entropy"],
            places=12
        )

    def test_decision_consistency(self):

        expected = self.engine.decision_engine.predict(
            self.result["calibrated_fake_probability"]
        )

        self.assertEqual(
            expected["prediction"],
            self.result["prediction"]
        )

    def test_inconclusive_flag(self):

        self.assertEqual(
            self.result["is_inconclusive"],
            self.result["prediction"] == "INCONCLUSIVE"
        )

    def test_image_dimensions(self):

        self.assertEqual(
            self.result["input_width"],
            self.image.width
        )

        self.assertEqual(
            self.result["input_height"],
            self.image.height
        )

    def test_model_input_shape(self):

        self.assertEqual(
            list(self.result["model_input_shape"]),
            [1, 3, 384, 384]
        )

    def test_timing_values(self):

        for value in self.result["timing"].values():

            self.assertTrue(
                np.isfinite(value)
            )

            self.assertGreaterEqual(
                value,
                0.0
            )

    def test_json_serialization(self):

        encoded = json.dumps(
            self.result,
            allow_nan=False
        )

        decoded = json.loads(
            encoded
        )

        self.assertEqual(
            decoded["prediction"],
            self.result["prediction"]
        )

    def test_rgb_numpy_consistency(self):

        result = self.engine.predict(
            self.rgb
        )

        self.assertEqual(
            result["prediction"],
            self.result["prediction"]
        )

        self.assertAlmostEqual(
            result["raw_fake_probability"],
            self.result["raw_fake_probability"],
            delta=1e-6
        )

    def test_bgr_frame_consistency(self):

        result = self.engine.predict_frame(
            self.bgr
        )

        self.assertEqual(
            result["prediction"],
            self.result["prediction"]
        )

        self.assertAlmostEqual(
            result["raw_fake_probability"],
            self.result["raw_fake_probability"],
            delta=1e-6
        )

    def test_image_path_consistency(self):

        result = self.engine.predict_image(
            self.image_path
        )

        self.assertEqual(
            result["prediction"],
            self.result["prediction"]
        )

        self.assertAlmostEqual(
            result["raw_fake_probability"],
            self.result["raw_fake_probability"],
            delta=1e-6
        )

    def test_repeatability(self):

        for _ in range(3):

            result = self.engine.predict(
                self.image
            )

            self.assertEqual(
                result["prediction"],
                self.result["prediction"]
            )

            self.assertAlmostEqual(
                result["raw_fake_probability"],
                self.result["raw_fake_probability"],
                delta=1e-6
            )

    def test_batch_consistency(self):

        images = [
            self.image,
            self.rgb,
            self.image.copy()
        ]

        results = self.engine.predict_batch(
            images
        )

        self.assertEqual(
            len(results),
            len(images)
        )

        for result in results:

            self.assertEqual(
                result["prediction"],
                self.result["prediction"]
            )

            self.assertAlmostEqual(
                result["raw_fake_probability"],
                self.result["raw_fake_probability"],
                delta=1e-6
            )

    def test_invalid_input_type(self):

        with self.assertRaises(TypeError):

            self.engine.predict(
                "invalid"
            )

    def test_invalid_image_dimensions(self):

        invalid = np.zeros(
            (100, 100),
            dtype=np.uint8
        )

        with self.assertRaises(ValueError):

            self.engine.predict(
                invalid
            )

    def test_invalid_image_channels(self):

        invalid = np.zeros(
            (100, 100, 4),
            dtype=np.uint8
        )

        with self.assertRaises(ValueError):

            self.engine.predict(
                invalid
            )

    def test_invalid_image_dtype(self):

        invalid = np.zeros(
            (100, 100, 3),
            dtype=np.float32
        )

        with self.assertRaises(ValueError):

            self.engine.predict(
                invalid
            )

    def test_empty_image(self):

        invalid = np.zeros(
            (0, 0, 3),
            dtype=np.uint8
        )

        with self.assertRaises(ValueError):

            self.engine.predict(
                invalid
            )

    def test_missing_image_path(self):

        with self.assertRaises(FileNotFoundError):

            self.engine.predict_image(
                IMAGE_DIR / "__missing_test_image__.jpg"
            )

    def test_invalid_video_frame(self):

        with self.assertRaises(TypeError):

            self.engine.predict_frame(
                None
            )

    def test_empty_video_frame(self):

        with self.assertRaises(ValueError):

            self.engine.predict_frame(
                np.empty(
                    (0, 0, 3),
                    dtype=np.uint8
                )
            )

    def test_inconclusive_integration(self):

        mocked_result = {
            "model_key": self.engine.config.model_name,
            "model_id": self.result["model_id"],
            "prediction": "MANIPULATED",
            "logit": float(np.log(3)),
            "manipulated_score": 0.75,
            "real_score": 0.25,
            "confidence": 0.75,
            "input_shape": [1, 3, 384, 384],
            "inference_time_ms": 0.0,
            "status": "SUCCESS"
        }

        with patch.object(
            self.engine.detector,
            "predict",
            return_value=mocked_result
        ):

            result = self.engine.predict(
                self.image
            )

        self.assertEqual(
            result["prediction"],
            "INCONCLUSIVE"
        )

        self.assertEqual(
            result["prediction_id"],
            -1
        )

        self.assertTrue(
            result["is_inconclusive"]
        )

    def test_configuration_status(self):

        self.assertFalse(
            self.result["production_validated"]
        )

    def test_unloaded_engine_rejection(self):

        engine = CalibratedInferenceEngine()

        self.assertFalse(
            engine.loaded
        )

        with self.assertRaises(RuntimeError):

            engine.predict(
                self.image
            )

    def test_context_manager_cleanup(self):

        engine = CalibratedInferenceEngine()

        with patch.object(
            engine.detector,
            "load"
        ) as mocked_load:

            with patch.object(
                engine.detector,
                "unload"
            ) as mocked_unload:

                with engine as active_engine:

                    self.assertTrue(
                        active_engine.loaded
                    )

                self.assertFalse(
                    engine.loaded
                )

                mocked_load.assert_called_once()

                mocked_unload.assert_called_once()

    def test_all_demonstration_images(self):

        for path in self.image_paths:

            with self.subTest(image=path.name):

                result = self.engine.predict_image(
                    path
                )

                self.assertEqual(
                    result["status"],
                    "SUCCESS"
                )

                self.assertIn(
                    result["prediction"],
                    [
                        "REAL",
                        "FAKE",
                        "INCONCLUSIVE"
                    ]
                )

                json.dumps(
                    result,
                    allow_nan=False
                )


if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )
    