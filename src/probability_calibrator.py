import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from inference_config import InferenceConfig


class ProbabilityCalibrator:

    EPSILON = 1e-7

    def __init__(self, config=None):

        self.config = (
            config
            if config is not None
            else InferenceConfig()
        )

        self.config.verify_artifact_integrity()

        self.model = joblib.load(
            self.config.calibration_artifact
        )

        self.validate_model()

        self.fake_class_index = int(
            np.where(self.model.classes_ == 1)[0][0]
        )

    def validate_model(self):

        if not isinstance(
            self.model,
            LogisticRegression
        ):

            raise TypeError(
                "Expected LogisticRegression calibration model"
            )

        check_is_fitted(self.model)

        if self.model.n_features_in_ != 1:

            raise ValueError(
                "Calibration model must accept one feature"
            )

        if not np.array_equal(
            self.model.classes_,
            np.array([0, 1])
        ):

            raise ValueError(
                "Unexpected calibration classes"
            )

        if not np.isfinite(
            self.model.coef_
        ).all():

            raise ValueError(
                "Invalid calibration coefficients"
            )

        if not np.isfinite(
            self.model.intercept_
        ).all():

            raise ValueError(
                "Invalid calibration intercept"
            )

    @classmethod
    def probability_to_logit(cls, probabilities):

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

        clipped = np.clip(
            probabilities,
            cls.EPSILON,
            1 - cls.EPSILON
        )

        return np.log(
            clipped / (1 - clipped)
        ).reshape(-1, 1)

    def calibrate_batch(self, probabilities):

        logits = self.probability_to_logit(
            probabilities
        )

        calibrated = self.model.predict_proba(
            logits
        )[:, self.fake_class_index]

        if not np.isfinite(calibrated).all():

            raise ValueError(
                "Non-finite calibrated probability"
            )

        if np.any(
            (calibrated < 0)
            | (calibrated > 1)
        ):

            raise ValueError(
                "Invalid calibrated probability"
            )

        return calibrated

    def calibrate(self, probability):

        if np.ndim(probability) != 0:

            raise ValueError(
                "Expected a single probability"
            )

        return float(
            self.calibrate_batch(probability)[0]
        )

    def calibrate_scores(self, probability):

        calibrated_fake = self.calibrate(
            probability
        )

        return {
            "raw_fake_probability": float(
                probability
            ),
            "raw_real_probability": float(
                1 - probability
            ),
            "calibrated_fake_probability": calibrated_fake,
            "calibrated_real_probability": 1 - calibrated_fake,
            "calibration_method": self.config.calibration_method
        }

    def summary(self):

        return {
            "method": self.config.calibration_method,
            "artifact": str(
                self.config.calibration_artifact
            ),
            "epsilon": self.EPSILON,
            "input_features": int(
                self.model.n_features_in_
            ),
            "classes": self.model.classes_.tolist(),
            "coefficient": float(
                self.model.coef_[0][0]
            ),
            "intercept": float(
                self.model.intercept_[0]
            ),
            "artifact_integrity_verified": True
        }


if __name__ == "__main__":

    import json

    print("=" * 70)
    print("RUNTIME PROBABILITY CALIBRATION")
    print("=" * 70)

    calibrator = ProbabilityCalibrator()

    print("Calibration Artifact Loading: PASSED")
    print("Artifact Integrity Verification: PASSED")
    print("Calibration Model Validation: PASSED")

    print("\n" + "=" * 70)
    print("CALIBRATOR SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            calibrator.summary(),
            indent=4
        )
    )

    probabilities = np.array([
        0.0,
        0.001,
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
        0.999,
        1.0
    ])

    calibrated = calibrator.calibrate_batch(
        probabilities
    )

    print("\n" + "=" * 70)
    print("PROBABILITY CALIBRATION RESULTS")
    print("=" * 70)

    print(
        f"{'Raw Probability':>20}"
        f"{'Calibrated Probability':>26}"
    )

    for raw, adjusted in zip(
        probabilities,
        calibrated
    ):

        print(
            f"{raw:>20.6f}"
            f"{adjusted:>26.6f}"
        )

    if not np.all(
        np.diff(calibrated) >= 0
    ):

        raise RuntimeError(
            "Monotonicity check failed"
        )

    print("\nMonotonicity Check: PASSED")

    single_results = np.array([
        calibrator.calibrate(probability)
        for probability in probabilities
    ])

    if not np.allclose(
        single_results,
        calibrated,
        atol=1e-12,
        rtol=0
    ):

        raise RuntimeError(
            "Single and batch calibration mismatch"
        )

    print("Single-Batch Consistency: PASSED")

    print("\n" + "=" * 70)
    print("STRUCTURED CALIBRATION RESULT")
    print("=" * 70)

    print(
        json.dumps(
            calibrator.calibrate_scores(0.95),
            indent=4
        )
    )

    print("\nRUNTIME PROBABILITY CALIBRATION PASSED")