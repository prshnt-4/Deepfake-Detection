import json
import numpy as np

from inference_config import InferenceConfig


class UncertaintyDecisionEngine:

    def __init__(self, config=None):

        self.config = (
            config
            if config is not None
            else InferenceConfig()
        )

        self.decision_threshold = (
            self.config.decision_threshold
        )

        self.entropy_threshold = (
            self.config.entropy_threshold
        )

        self.labels = {
            -1: "INCONCLUSIVE",
            0: "REAL",
            1: "FAKE"
        }

    @staticmethod
    def validate_probabilities(probabilities):

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        if probabilities.ndim > 1:

            raise ValueError(
                "Expected scalar or one-dimensional probabilities"
            )

        if probabilities.size == 0:

            raise ValueError(
                "Empty probability input"
            )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Non-finite probability detected"
            )

        if np.any(
            (probabilities < 0)
            | (probabilities > 1)
        ):

            raise ValueError(
                "Probabilities must be between 0 and 1"
            )

        return np.atleast_1d(probabilities)

    @classmethod
    def calculate_entropy_batch(cls, probabilities):

        probabilities = cls.validate_probabilities(
            probabilities
        )

        entropy = np.zeros_like(
            probabilities,
            dtype=np.float64
        )

        mask = (
            (probabilities > 0)
            & (probabilities < 1)
        )

        p = probabilities[mask]

        entropy[mask] = (
            -p * np.log2(p)
            - (1 - p) * np.log2(1 - p)
        )

        return np.clip(
            entropy,
            0.0,
            1.0
        )

    @classmethod
    def calculate_entropy(cls, probability):

        if np.ndim(probability) != 0:

            raise ValueError(
                "Expected a single probability"
            )

        return float(
            cls.calculate_entropy_batch(
                probability
            )[0]
        )

    def binary_prediction_batch(self, probabilities):

        probabilities = self.validate_probabilities(
            probabilities
        )

        return (
            probabilities >= self.decision_threshold
        ).astype(int)

    def predict_batch(self, probabilities):

        probabilities = self.validate_probabilities(
            probabilities
        )

        entropy = self.calculate_entropy_batch(
            probabilities
        )

        binary_predictions = (
            self.binary_prediction_batch(
                probabilities
            )
        )

        predictions = binary_predictions.copy()

        predictions[
            entropy > self.entropy_threshold
        ] = -1

        return predictions

    def predict(self, probability):

        if np.ndim(probability) != 0:

            raise ValueError(
                "Expected a single probability"
            )

        probability = float(
            self.validate_probabilities(
                probability
            )[0]
        )

        entropy = self.calculate_entropy(
            probability
        )

        binary_prediction = int(
            probability >= self.decision_threshold
        )

        is_inconclusive = (
            entropy > self.entropy_threshold
        )

        prediction = (
            -1
            if is_inconclusive
            else binary_prediction
        )

        binary_class_probability = (
            probability
            if binary_prediction == 1
            else 1 - probability
        )

        return {
            "prediction": self.labels[prediction],
            "prediction_id": prediction,
            "binary_prediction": self.labels[
                binary_prediction
            ],
            "binary_prediction_id": binary_prediction,
            "calibrated_fake_probability": probability,
            "calibrated_real_probability": 1 - probability,
            "predictive_entropy": entropy,
            "decision_margin": abs(
                probability - self.decision_threshold
            ),
            "binary_class_probability": binary_class_probability,
            "is_inconclusive": is_inconclusive,
            "decision_reason": (
                "ENTROPY_THRESHOLD_EXCEEDED"
                if is_inconclusive
                else "ENTROPY_THRESHOLD_SATISFIED"
            ),
            "decision_threshold": self.decision_threshold,
            "entropy_threshold": self.entropy_threshold,
            "uncertainty_method": (
                self.config.uncertainty_method
            ),
            "strategy": self.config.strategy,
            "configuration_version": (
                self.config.configuration_version
            )
        }

    def summary(self):

        return {
            "strategy": self.config.strategy,
            "uncertainty_method": (
                self.config.uncertainty_method
            ),
            "decision_threshold": self.decision_threshold,
            "entropy_threshold": self.entropy_threshold,
            "entropy_range": [0.0, 1.0],
            "labels": self.labels,
            "configuration_version": (
                self.config.configuration_version
            ),
            "production_validated": (
                self.config.production_validated
            )
        }


if __name__ == "__main__":

    print("=" * 70)
    print("PREDICTIVE ENTROPY DECISION ENGINE")
    print("=" * 70)

    engine = UncertaintyDecisionEngine()

    print("Configuration Loading: PASSED")
    print("Decision Engine Initialization: PASSED")

    print("\n" + "=" * 70)
    print("DECISION ENGINE SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            engine.summary(),
            indent=4
        )
    )

    probabilities = np.array([
        0.0,
        0.01,
        0.10,
        0.20,
        0.25,
        0.272,
        0.30,
        0.35,
        0.40,
        0.50,
        0.60,
        0.65,
        0.70,
        0.75,
        0.90,
        0.99,
        1.0
    ])

    print("\n" + "=" * 70)
    print("DECISION ENGINE RESULTS")
    print("=" * 70)

    print(
        f"{'Probability':>14}"
        f"{'Entropy':>14}"
        f"{'Binary':>14}"
        f"{'Final Decision':>18}"
    )

    for probability in probabilities:

        result = engine.predict(
            probability
        )

        print(
            f"{probability:>14.6f}"
            f"{result['predictive_entropy']:>14.6f}"
            f"{result['binary_prediction']:>14}"
            f"{result['prediction']:>18}"
        )

    batch_predictions = engine.predict_batch(
        probabilities
    )

    single_predictions = np.array([
        engine.predict(probability)["prediction_id"]
        for probability in probabilities
    ])

    if not np.array_equal(
        batch_predictions,
        single_predictions
    ):

        raise RuntimeError(
            "Single-batch decision mismatch"
        )

    print("\nSingle-Batch Consistency: PASSED")

    print("\n" + "=" * 70)
    print("STRUCTURED DECISION RESULT")
    print("=" * 70)

    print(
        json.dumps(
            engine.predict(0.50),
            indent=4
        )
    )

    print("\nPREDICTIVE ENTROPY DECISION ENGINE PASSED")