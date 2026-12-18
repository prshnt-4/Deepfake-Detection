import time
import torch
import cv2
import numpy as np

from PIL import Image
from transformers import AutoImageProcessor
from transformers import AutoModelForImageClassification


class DeepfakeDetector:

    def __init__(
        self,
        model_id="dima806/deepfake_vs_real_image_detection"
    ):

        self.model_id = model_id

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.processor = AutoImageProcessor.from_pretrained(
            model_id
        )

        self.model = AutoModelForImageClassification.from_pretrained(
            model_id
        ).to(self.device)

        self.model.eval()

        self.labels = {
            int(index): str(label).lower()
            for index, label in self.model.config.id2label.items()
        }

        if set(self.labels.values()) != {"real", "fake"}:
            raise ValueError(
                f"Unexpected model labels: {self.labels}"
            )

    def synchronize(self):

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        elif self.device.type == "mps":
            torch.mps.synchronize()

    def predict(self, image):

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        image = image.convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        self.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

        self.synchronize()

        inference_time = (
            time.perf_counter() - start
        ) * 1000

        probabilities = probabilities.cpu()[0]

        scores = {
            self.labels[index]: probability.item()
            for index, probability in enumerate(probabilities)
        }

        prediction = max(scores, key=scores.get)

        return {
            "prediction": prediction.upper(),
            "confidence": scores[prediction],
            "real_probability": scores["real"],
            "fake_probability": scores["fake"],
            "inference_ms": inference_time,
            "model": self.model_id,
            "device": str(self.device)
        }

    def predict_image(self, image_path):

        with Image.open(image_path) as image:
            return self.predict(image)

    def predict_frame(self, frame):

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

    def compare_predictions(self, full_image, face_image):

        full_result = self.predict(full_image)

        if face_image is None:

            return {
                "full_image": full_result,
                "cropped_face": None,
                "agreement": None,
                "assessment": "FACE_UNAVAILABLE"
            }

        face_result = self.predict(face_image)

        agreement = (
            full_result["prediction"] ==
            face_result["prediction"]
        )

        assessment = (
            "CONSISTENT"
            if agreement
            else "INCONCLUSIVE"
        )

        return {
            "full_image": full_result,
            "cropped_face": face_result,
            "agreement": agreement,
            "assessment": assessment
        }