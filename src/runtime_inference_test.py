import unittest
import numpy as np

from scipy.optimize import brentq
from scipy.special import expit

from inference_config import InferenceConfig
from probability_calibrator import ProbabilityCalibrator
from uncertainty_decision import UncertaintyDecisionEngine


class RuntimeInferenceTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.config = InferenceConfig()

        cls.calibrator = ProbabilityCalibrator(
            cls.config
        )

        cls.engine = UncertaintyDecisionEngine(
            cls.config
        )

    def test_entropy_zero(self):

        self.assertEqual(
            self.engine.calculate_entropy(0.0),
            0.0
        )

    def test_entropy_one(self):

        self.assertEqual(
            self.engine.calculate_entropy(1.0),
            0.0
        )

    def test_entropy_maximum(self):

        self.assertEqual(
            self.engine.calculate_entropy(0.5),
            1.0
        )

    def test_entropy_known_value(self):

        self.assertAlmostEqual(
            self.engine.calculate_entropy(0.25),
            0.8112781244591328,
            places=12
        )

    def test_entropy_symmetry(self):

        probabilities = np.linspace(
            0,
            1,
            1001
        )

        first = self.engine.calculate_entropy_batch(
            probabilities
        )

        second = self.engine.calculate_entropy_batch(
            1 - probabilities
        )

        np.testing.assert_allclose(
            first,
            second,
            atol=1e-12,
            rtol=0
        )

    def test_entropy_range(self):

        probabilities = np.linspace(
            0,
            1,
            10001
        )

        entropy = self.engine.calculate_entropy_batch(
            probabilities
        )

        self.assertTrue(
            np.all(entropy >= 0)
        )

        self.assertTrue(
            np.all(entropy <= 1)
        )

    def test_real_prediction(self):

        result = self.engine.predict(0.1)

        self.assertEqual(
            result["prediction"],
            "REAL"
        )

    def test_fake_prediction(self):

        result = self.engine.predict(0.9)

        self.assertEqual(
            result["prediction"],
            "FAKE"
        )

    def test_inconclusive_prediction(self):

        result = self.engine.predict(0.5)

        self.assertEqual(
            result["prediction"],
            "INCONCLUSIVE"
        )

        self.assertTrue(
            result["is_inconclusive"]
        )

    def test_decision_threshold_below(self):

        threshold = self.config.decision_threshold

        probability = np.nextafter(
            threshold,
            0.0
        )

        result = self.engine.predict(
            probability
        )

        self.assertEqual(
            result["prediction"],
            "REAL"
        )

    def test_decision_threshold_equal(self):

        result = self.engine.predict(
            self.config.decision_threshold
        )

        self.assertEqual(
            result["prediction"],
            "FAKE"
        )

    def test_decision_threshold_above(self):

        probability = np.nextafter(
            self.config.decision_threshold,
            1.0
        )

        result = self.engine.predict(
            probability
        )

        self.assertEqual(
            result["prediction"],
            "FAKE"
        )

    def test_entropy_threshold_equal(self):

        probability = 0.35

        entropy = self.engine.calculate_entropy(
            probability
        )

        engine = UncertaintyDecisionEngine(
            self.config
        )

        engine.entropy_threshold = entropy

        self.assertEqual(
            engine.predict(probability)["prediction"],
            "FAKE"
        )

    def test_entropy_threshold_exceeded(self):

        probability = 0.35

        entropy = self.engine.calculate_entropy(
            probability
        )

        engine = UncertaintyDecisionEngine(
            self.config
        )

        engine.entropy_threshold = np.nextafter(
            entropy,
            0.0
        )

        self.assertEqual(
            engine.predict(probability)["prediction"],
            "INCONCLUSIVE"
        )

    def test_entropy_threshold_not_exceeded(self):

        probability = 0.35

        entropy = self.engine.calculate_entropy(
            probability
        )

        engine = UncertaintyDecisionEngine(
            self.config
        )

        engine.entropy_threshold = np.nextafter(
            entropy,
            1.0
        )

        self.assertEqual(
            engine.predict(probability)["prediction"],
            "FAKE"
        )

    def test_lower_entropy_boundary(self):

        boundary = brentq(
            lambda p: (
                self.engine.calculate_entropy(p)
                - self.config.entropy_threshold
            ),
            0.0,
            0.5
        )

        self.assertNotEqual(
            self.engine.predict(
                boundary - 1e-8
            )["prediction"],
            "INCONCLUSIVE"
        )

        self.assertEqual(
            self.engine.predict(
                boundary + 1e-8
            )["prediction"],
            "INCONCLUSIVE"
        )

    def test_upper_entropy_boundary(self):

        boundary = brentq(
            lambda p: (
                self.engine.calculate_entropy(p)
                - self.config.entropy_threshold
            ),
            0.5,
            1.0
        )

        self.assertEqual(
            self.engine.predict(
                boundary - 1e-8
            )["prediction"],
            "INCONCLUSIVE"
        )

        self.assertNotEqual(
            self.engine.predict(
                boundary + 1e-8
            )["prediction"],
            "INCONCLUSIVE"
        )

    def test_invalid_probabilities(self):

        invalid_values = [
            -0.1,
            1.1,
            np.nan,
            np.inf,
            -np.inf
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.engine.predict(value)

                with self.assertRaises(ValueError):

                    self.calibrator.calibrate(value)

    def test_empty_batch(self):

        with self.assertRaises(ValueError):

            self.engine.predict_batch([])

        with self.assertRaises(ValueError):

            self.calibrator.calibrate_batch([])

    def test_invalid_batch_dimensions(self):

        values = np.array([
            [0.1, 0.2],
            [0.3, 0.4]
        ])

        with self.assertRaises(ValueError):

            self.engine.predict_batch(values)

        with self.assertRaises(ValueError):

            self.calibrator.calibrate_batch(values)

    def test_invalid_single_input(self):

        with self.assertRaises(ValueError):

            self.engine.predict([0.5])

        with self.assertRaises(ValueError):

            self.calibrator.calibrate([0.5])

    def test_calibration_endpoints(self):

        calibrated = self.calibrator.calibrate_batch(
            [0.0, 1.0]
        )

        self.assertTrue(
            np.isfinite(calibrated).all()
        )

        self.assertTrue(
            np.all(calibrated > 0)
        )

        self.assertTrue(
            np.all(calibrated < 1)
        )

    def test_calibration_formula(self):

        probabilities = np.linspace(
            0,
            1,
            1001
        )

        clipped = np.clip(
            probabilities,
            1e-7,
            1 - 1e-7
        )

        logits = np.log(
            clipped / (1 - clipped)
        )

        coefficient = (
            self.calibrator.model.coef_[0][0]
        )

        intercept = (
            self.calibrator.model.intercept_[0]
        )

        expected = expit(
            coefficient * logits + intercept
        )

        actual = self.calibrator.calibrate_batch(
            probabilities
        )

        np.testing.assert_allclose(
            actual,
            expected,
            atol=1e-12,
            rtol=0
        )

    def test_calibration_monotonicity(self):

        probabilities = np.linspace(
            0,
            1,
            10001
        )

        calibrated = self.calibrator.calibrate_batch(
            probabilities
        )

        self.assertTrue(
            np.all(np.diff(calibrated) >= 0)
        )

    def test_calibration_single_batch_consistency(self):

        probabilities = np.linspace(
            0,
            1,
            1001
        )

        batch = self.calibrator.calibrate_batch(
            probabilities
        )

        single = np.array([
            self.calibrator.calibrate(p)
            for p in probabilities
        ])

        np.testing.assert_allclose(
            batch,
            single,
            atol=1e-12,
            rtol=0
        )

    def test_decision_single_batch_consistency(self):

        probabilities = np.linspace(
            0,
            1,
            1001
        )

        batch = self.engine.predict_batch(
            probabilities
        )

        single = np.array([
            self.engine.predict(p)["prediction_id"]
            for p in probabilities
        ])

        np.testing.assert_array_equal(
            batch,
            single
        )

    def test_accepted_predictions_preserve_binary(self):

        probabilities = np.linspace(
            0,
            1,
            10001
        )

        final_predictions = self.engine.predict_batch(
            probabilities
        )

        binary_predictions = (
            self.engine.binary_prediction_batch(
                probabilities
            )
        )

        accepted = final_predictions != -1

        np.testing.assert_array_equal(
            final_predictions[accepted],
            binary_predictions[accepted]
        )

    def test_combined_real_prediction(self):

        probability = self.calibrator.calibrate(
            0.01
        )

        result = self.engine.predict(
            probability
        )

        self.assertEqual(
            result["prediction"],
            "REAL"
        )

    def test_combined_fake_prediction(self):

        probability = self.calibrator.calibrate(
            0.99
        )

        result = self.engine.predict(
            probability
        )

        self.assertEqual(
            result["prediction"],
            "FAKE"
        )

    def test_combined_inconclusive_prediction(self):

        probability = self.calibrator.calibrate(
            0.75
        )

        result = self.engine.predict(
            probability
        )

        self.assertEqual(
            result["prediction"],
            "INCONCLUSIVE"
        )

    def test_probability_complement(self):

        result = self.calibrator.calibrate_scores(
            0.95
        )

        total = (
            result["calibrated_fake_probability"]
            + result["calibrated_real_probability"]
        )

        self.assertAlmostEqual(
            total,
            1.0,
            places=12
        )

    def test_structured_decision_consistency(self):

        for probability in np.linspace(
            0,
            1,
            101
        ):

            result = self.engine.predict(
                probability
            )

            self.assertEqual(
                result["is_inconclusive"],
                result["prediction_id"] == -1
            )

            self.assertEqual(
                result["prediction"],
                self.engine.labels[
                    result["prediction_id"]
                ]
            )


if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )