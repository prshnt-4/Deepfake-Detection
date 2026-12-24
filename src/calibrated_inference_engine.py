import json
import time
import cv2
import numpy as np

from pathlib import Path
from PIL import Image

from community_forensics import CommunityForensicsDetector
from inference_config import InferenceConfig
from probability_calibrator import ProbabilityCalibrator
from uncertainty_decision import UncertaintyDecisionEngine


ROOT = Path(__file__).resolve().parents[1]


class CalibratedInferenceEngine:

    def __init__(self, config_path=None):

        self.config = InferenceConfig(
            config_path
        )

        self.calibrator = ProbabilityCalibrator(
            self.config
        )

        self.decision_engine = UncertaintyDecisionEngine(
            self.config
        )

        self.detector = CommunityForensicsDetector()

        self.loaded = False

    def load(self):

        if self.loaded:
            return

        start = time.perf_counter()

        self.detector.load()

        self.loaded = True

        print(
            f"Calibrated Inference Engine Ready: "
            f"{time.perf_counter() - start:.2f}s"
        )

    @staticmethod
    def prepare_image(image):

        if isinstance(image, np.ndarray):

            if image.ndim != 3 or image.shape[2] != 3:

                raise ValueError(
                    "Expected an RGB image with three channels"
                )

            if image.dtype != np.uint8:

                raise ValueError(
                    "Expected uint8 image data"
                )

            if image.size == 0:

                raise ValueError(
                    "Empty image received"
                )

            image = Image.fromarray(
                np.ascontiguousarray(image)
            )

        if not isinstance(image, Image.Image):

            raise TypeError(
                "Expected PIL image or RGB NumPy array"
            )

        if image.width <= 0 or image.height <= 0:

            raise ValueError(
                "Invalid image dimensions"
            )

        return image.convert("RGB")

    def predict(self, image):

        if not self.loaded:

            raise RuntimeError(
                "Inference engine not loaded"
            )

        total_start = time.perf_counter()

        image = self.prepare_image(
            image
        )

        raw_result = self.detector.predict(
            image
        )

        if raw_result["model_key"] != self.config.model_name:

            raise RuntimeError(
                "Inference model configuration mismatch"
            )

        raw_probability = float(
            raw_result["manipulated_score"]
        )

        calibration_start = time.perf_counter()

        calibration = self.calibrator.calibrate_scores(
            raw_probability
        )

        calibration_ms = (
            time.perf_counter()
            - calibration_start
        ) * 1000

        decision_start = time.perf_counter()

        decision = self.decision_engine.predict(
            calibration["calibrated_fake_probability"]
        )

        decision_ms = (
            time.perf_counter()
            - decision_start
        ) * 1000

        total_ms = (
            time.perf_counter()
            - total_start
        ) * 1000

        return {
            "model": self.config.model_name,
            "model_id": raw_result["model_id"],
            "prediction": decision["prediction"],
            "prediction_id": decision["prediction_id"],
            "is_inconclusive": decision["is_inconclusive"],
            "raw_prediction": raw_result["prediction"],
            "raw_logit": raw_result["logit"],
            "raw_fake_probability": calibration[
                "raw_fake_probability"
            ],
            "raw_real_probability": calibration[
                "raw_real_probability"
            ],
            "calibrated_fake_probability": calibration[
                "calibrated_fake_probability"
            ],
            "calibrated_real_probability": calibration[
                "calibrated_real_probability"
            ],
            "binary_prediction": decision[
                "binary_prediction"
            ],
            "binary_prediction_id": decision[
                "binary_prediction_id"
            ],
            "binary_class_probability": decision[
                "binary_class_probability"
            ],
            "predictive_entropy": decision[
                "predictive_entropy"
            ],
            "decision_margin": decision[
                "decision_margin"
            ],
            "decision_reason": decision[
                "decision_reason"
            ],
            "decision_threshold": decision[
                "decision_threshold"
            ],
            "entropy_threshold": decision[
                "entropy_threshold"
            ],
            "calibration_method": self.config.calibration_method,
            "uncertainty_method": self.config.uncertainty_method,
            "strategy": self.config.strategy,
            "configuration_version": (
                self.config.configuration_version
            ),
            "production_validated": (
                self.config.production_validated
            ),
            "input_width": image.width,
            "input_height": image.height,
            "model_input_shape": raw_result["input_shape"],
            "device": str(self.detector.device),
            "timing": {
                "model_inference_ms": raw_result[
                    "inference_time_ms"
                ],
                "calibration_ms": calibration_ms,
                "decision_ms": decision_ms,
                "total_processing_ms": total_ms
            },
            "status": "SUCCESS"
        }

    def predict_image(self, image_path):

        path = Path(image_path)

        if not path.is_file():

            raise FileNotFoundError(
                f"Image not found: {path}"
            )

        with Image.open(path) as image:

            return self.predict(image)

    def predict_frame(self, frame):

        if not isinstance(frame, np.ndarray):

            raise TypeError(
                "Expected OpenCV NumPy frame"
            )

        if frame.size == 0:

            raise ValueError(
                "Empty video frame"
            )

        if frame.ndim != 3 or frame.shape[2] != 3:

            raise ValueError(
                "Expected a three-channel BGR frame"
            )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        return self.predict(rgb)

    def predict_batch(self, images):

        return [
            self.predict(image)
            for image in images
        ]

    def summary(self):

        return {
            "model": self.config.model_name,
            "device": str(self.detector.device),
            "loaded": self.loaded,
            "calibration": self.calibrator.summary(),
            "decision_engine": self.decision_engine.summary(),
            "configuration_version": (
                self.config.configuration_version
            ),
            "production_validated": (
                self.config.production_validated
            )
        }

    def unload(self):

        self.detector.unload()

        self.loaded = False

    def __enter__(self):

        self.load()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.unload()


if __name__ == "__main__":

    print("=" * 70)
    print("CALIBRATED COMMUNITYFORENSICS INFERENCE")
    print("=" * 70)

    image_dir = ROOT / "assets" / "images"

    image_paths = sorted([
        path
        for path in image_dir.iterdir()
        if path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp"
        }
    ])

    if not image_paths:

        raise RuntimeError(
            "No demonstration images found"
        )

    results = []

    with CalibratedInferenceEngine() as engine:

        print("\n" + "=" * 70)
        print("ENGINE SUMMARY")
        print("=" * 70)

        print(
            json.dumps(
                engine.summary(),
                indent=4
            )
        )

        print("\nWarming Up Model...")

        for _ in range(3):

            engine.predict_image(
                image_paths[0]
            )

        for path in image_paths:

            result = engine.predict_image(
                path
            )

            result["filename"] = path.name

            results.append(result)

            print("\n" + "=" * 70)
            print("Image:", path.name)
            print("=" * 70)

            print(
                "Raw Prediction:",
                result["raw_prediction"]
            )

            print(
                "Raw Fake Probability:",
                f"{result['raw_fake_probability']:.6f}"
            )

            print(
                "Calibrated Fake Probability:",
                f"{result['calibrated_fake_probability']:.6f}"
            )

            print(
                "Predictive Entropy:",
                f"{result['predictive_entropy']:.6f}"
            )

            print(
                "Binary Prediction:",
                result["binary_prediction"]
            )

            print(
                "Final Prediction:",
                result["prediction"]
            )

            print(
                "Decision Reason:",
                result["decision_reason"]
            )

            print(
                "Model Inference:",
                f"{result['timing']['model_inference_ms']:.3f} ms"
            )

            print(
                "Total Processing:",
                f"{result['timing']['total_processing_ms']:.3f} ms"
            )

    output_dir = (
        ROOT
        / "outputs"
        / "reports"
        / "calibrated_inference"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / "demonstration_predictions.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    counts = {
        label: sum(
            result["prediction"] == label
            for result in results
        )
        for label in [
            "REAL",
            "FAKE",
            "INCONCLUSIVE"
        ]
    }

    print("\n" + "=" * 70)
    print("INFERENCE SUMMARY")
    print("=" * 70)

    print("Images Processed:", len(results))
    print("Real Predictions:", counts["REAL"])
    print("Fake Predictions:", counts["FAKE"])
    print("Inconclusive Predictions:", counts["INCONCLUSIVE"])
    print("Report Saved:", output_path)

    print(
        "\nCALIBRATED INFERENCE DEMONSTRATION COMPLETED"
    )