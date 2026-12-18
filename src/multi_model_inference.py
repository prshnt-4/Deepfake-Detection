import json
import time
from pathlib import Path

import torch
from PIL import Image

from model_loader import (
    ModelLoader,
    MODEL_IDS,
    select_device,
    synchronize,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT_DIR / "assets" / "images"
REPORT_DIR = ROOT_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAPPING = {
    "real": "real",
    "realism": "real",
    "fake": "manipulated",
    "deepfake": "deepfake",
    "ai": "ai_generated",
}


class MultiModelInferenceEngine:
    def __init__(self, model_key):
        if model_key not in MODEL_IDS:
            raise ValueError(f"Unknown model: {model_key}")

        self.model_key = model_key
        self.model_id = MODEL_IDS[model_key]
        self.device = select_device()

        self.loader = ModelLoader(
            self.model_id,
            self.device
        )

    def load(self):
        self.loader.load()
        return self

    def predict(self, image):
        if self.loader.model is None:
            raise RuntimeError("Model is not loaded")

        image = image.convert("RGB")

        inputs = self.loader.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        synchronize(self.device)

        start_time = time.perf_counter()

        with torch.inference_mode():
            outputs = self.loader.model(**inputs)

        synchronize(self.device)

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        logits = outputs.logits[0].float().cpu()

        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite logits detected")

        result = {
            "model_key": self.model_key,
            "model_id": self.model_id,
            "device": str(self.device),
            "inference_time_ms": inference_time,
            "raw_logits": logits.tolist(),
        }

        if logits.numel() == 1:
            sigmoid_score = torch.sigmoid(logits[0]).item()

            result.update({
                "output_type": "single_logit",
                "sigmoid_score": sigmoid_score,
                "prediction": "UNVERIFIED",
                "confidence": None,
                "real_score": None,
                "manipulated_score": None,
                "status": "LABEL_SEMANTICS_UNVERIFIED",
            })

            return result

        probabilities = torch.softmax(
            logits,
            dim=0
        ).tolist()

        original_scores = {}

        standardized_scores = {
            "real": None,
            "manipulated": None,
            "deepfake": None,
            "ai_generated": None,
        }

        labels = self.loader.model.config.id2label

        for index, probability in enumerate(probabilities):
            original_label = labels[index]

            original_scores[original_label] = probability

            normalized_label = original_label.lower().strip()

            mapped_label = LABEL_MAPPING.get(normalized_label)

            if mapped_label is None:
                raise ValueError(
                    f"Unsupported label: {original_label}"
                )

            standardized_scores[mapped_label] = probability

        real_score = standardized_scores["real"]

        if real_score is None:
            raise ValueError("Real class is missing")

        manipulated_score = sum(
            score
            for label, score in standardized_scores.items()
            if label != "real" and score is not None
        )

        assert abs(
            real_score + manipulated_score - 1.0
        ) < 1e-5

        prediction = (
            "REAL"
            if real_score >= manipulated_score
            else "MANIPULATED"
        )

        confidence = max(
            real_score,
            manipulated_score
        )

        predicted_index = int(
            torch.argmax(logits).item()
        )

        result.update({
            "output_type": "multiclass",
            "original_scores": original_scores,
            "standardized_scores": standardized_scores,
            "original_prediction": labels[predicted_index],
            "prediction": prediction,
            "confidence": confidence,
            "real_score": real_score,
            "manipulated_score": manipulated_score,
            "deepfake_score": standardized_scores["deepfake"],
            "ai_generated_score": standardized_scores["ai_generated"],
            "status": "SUCCESS",
        })

        return result

    def unload(self):
        self.loader.unload()


def print_result(result):
    print("\nModel:", result["model_key"])
    print("Prediction:", result["prediction"])

    if result["status"] == "LABEL_SEMANTICS_UNVERIFIED":
        print("Raw Logit:", result["raw_logits"][0])
        print(
            f"Sigmoid Score: "
            f"{result['sigmoid_score']:.6f}"
        )
        print("Status:", result["status"])

    else:
        print(
            f"Confidence: "
            f"{result['confidence']:.2%}"
        )

        print(
            f"Real Score: "
            f"{result['real_score']:.2%}"
        )

        print(
            f"Manipulated Score: "
            f"{result['manipulated_score']:.2%}"
        )

        if result["deepfake_score"] is not None:
            print(
                f"Deepfake Score: "
                f"{result['deepfake_score']:.2%}"
            )

        if result["ai_generated_score"] is not None:
            print(
                f"AI Generated Score: "
                f"{result['ai_generated_score']:.2%}"
            )

    print(
        f"Inference Time: "
        f"{result['inference_time_ms']:.2f} ms"
    )


if __name__ == "__main__":
    image_paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".webp"
        }
    )

    if not image_paths:
        raise RuntimeError("No images found")

    results = {
        path.name: []
        for path in image_paths
    }

    failures = []

    print("=" * 70)
    print("MULTI-MODEL INFERENCE ENGINE")
    print("=" * 70)

    print("Device:", select_device())
    print("Total Models:", len(MODEL_IDS))
    print("Total Images:", len(image_paths))

    for model_key in MODEL_IDS:
        print("\n" + "=" * 70)
        print("Loading Model:", model_key)
        print("=" * 70)

        engine = MultiModelInferenceEngine(model_key)

        try:
            engine.load()

            for image_path in image_paths:
                print("\n" + "-" * 60)
                print("Image:", image_path.name)

                try:
                    with Image.open(image_path) as source:
                        image = source.convert("RGB")

                    result = engine.predict(image)

                    results[image_path.name].append(result)

                    print_result(result)

                except Exception as error:
                    failures.append({
                        "model": model_key,
                        "image": image_path.name,
                        "error": str(error),
                    })

                    print("Error:", error)

        except Exception as error:
            failures.append({
                "model": model_key,
                "error": str(error),
            })

            print("Model Loading Error:", error)

        finally:
            engine.unload()

    report_path = (
        REPORT_DIR / "multi_model_inference_results.json"
    )

    with open(report_path, "w") as file:
        json.dump({
            "results": results,
            "failures": failures,
        }, file, indent=4)

    completed = sum(
        len(value)
        for value in results.values()
    )

    verified = sum(
        result["status"] == "SUCCESS"
        for value in results.values()
        for result in value
    )

    print("\n" + "=" * 70)
    print("MULTI-MODEL INFERENCE SUMMARY")
    print("=" * 70)

    print("Models:", len(MODEL_IDS))
    print("Images:", len(image_paths))
    print("Expected Predictions:", len(MODEL_IDS) * len(image_paths))
    print("Completed Predictions:", completed)
    print("Standardized Predictions:", verified)
    print("Failures:", len(failures))
    print("Report Saved:", report_path)

    if not failures and completed == len(MODEL_IDS) * len(image_paths):
        print("\nMULTI-MODEL INFERENCE TEST PASSED")
    else:
        print("\nMULTI-MODEL INFERENCE TEST INCOMPLETE")
        