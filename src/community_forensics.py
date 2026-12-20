import time
import math
from pathlib import Path

import torch
import pandas as pd

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_ID = "buildborderless/CommunityForensics-DeepfakeDet-ViT"


class CommunityForensicsDetector:

    def __init__(self):

        if torch.cuda.is_available():
            self.device = torch.device("cuda")

        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")

        else:
            self.device = torch.device("cpu")

        self.model = None
        self.processor = None

    def synchronize(self):

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        elif self.device.type == "mps":
            torch.mps.synchronize()

    def load(self):

        start = time.perf_counter()

        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_ID
        )

        self.model = (
            AutoModelForImageClassification
            .from_pretrained(MODEL_ID)
            .to(self.device)
        )

        self.model.eval()

        if self.model.config.num_labels != 1:
            raise ValueError("Expected single-logit model")

        self.synchronize()

        print("Model Loaded:", MODEL_ID)
        print("Device:", self.device)

        print(
            "Parameters:",
            sum(
                p.numel()
                for p in self.model.parameters()
            )
        )

        print(
            f"Loading Time: "
            f"{time.perf_counter() - start:.2f}s"
        )

    def predict(self, image):

        if self.model is None:
            raise RuntimeError("Model not loaded")

        image = image.convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        if tuple(inputs["pixel_values"].shape) != (1, 3, 384, 384):
            raise ValueError("Unexpected input dimensions")

        self.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():

            outputs = self.model(**inputs)

        self.synchronize()

        inference_ms = (
            time.perf_counter() - start
        ) * 1000

        if outputs.logits.numel() != 1:
            raise ValueError("Expected exactly one logit")

        logit = float(
            outputs.logits.item()
        )

        fake_score = float(
            torch.sigmoid(outputs.logits).item()
        )

        real_score = 1.0 - fake_score

        if not math.isfinite(logit):
            raise ValueError("Non-finite logit")

        if not 0 <= fake_score <= 1:
            raise ValueError("Invalid fake score")

        prediction = (
            "MANIPULATED"
            if fake_score >= 0.5
            else "REAL"
        )

        return {
            "model_key": "community_forensics",
            "model_id": MODEL_ID,
            "logit": logit,
            "prediction": prediction,
            "real_score": real_score,
            "manipulated_score": fake_score,
            "confidence": max(
                real_score,
                fake_score
            ),
            "inference_time_ms": inference_ms,
            "input_shape": list(
                inputs["pixel_values"].shape
            ),
            "status": "SUCCESS"
        }

    def unload(self):

        self.model = None
        self.processor = None

        if self.device.type == "mps":
            torch.mps.empty_cache()

        elif self.device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":

    print("=" * 70)
    print("COMMUNITYFORENSICS MODEL VERIFICATION")
    print("=" * 70)

    detector = CommunityForensicsDetector()

    detector.load()

    image_dir = BASE_DIR / "assets" / "images"

    image_paths = sorted([
        path for path in image_dir.iterdir()
        if path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp"
        }
    ])

    if not image_paths:
        raise RuntimeError("No test images found")

    records = []

    try:

        with Image.open(image_paths[0]) as source:
            warmup_image = source.convert("RGB")

        for _ in range(3):
            detector.predict(warmup_image)

        for image_path in image_paths:

            with Image.open(image_path) as source:

                result = detector.predict(
                    source.convert("RGB")
                )

            result["filename"] = image_path.name

            records.append(result)

            print("\n" + "=" * 60)

            print("Image:", image_path.name)
            print("Logit:", result["logit"])
            print("Prediction:", result["prediction"])

            print(
                f"Real Score: "
                f"{result['real_score']:.2%}"
            )

            print(
                f"Fake Score: "
                f"{result['manipulated_score']:.2%}"
            )

            print(
                f"Inference: "
                f"{result['inference_time_ms']:.2f} ms"
            )

            print(
                "Input Shape:",
                result["input_shape"]
            )

        report_dir = (
            BASE_DIR / "outputs" / "reports"
        )

        report_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        report_path = (
            report_dir
            / "community_forensics_verification.csv"
        )

        pd.DataFrame(records).to_csv(
            report_path,
            index=False
        )

        assert len(records) == len(image_paths)

        print("\n" + "=" * 70)
        print("VERIFICATION SUMMARY")
        print("=" * 70)

        print("Images Tested:", len(records))
        print("Report Saved:", report_path)

        print(
            "\nCOMMUNITYFORENSICS "
            "VERIFICATION TEST PASSED"
        )

    finally:

        detector.unload()