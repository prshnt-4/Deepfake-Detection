import gc
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_IDS = {
    "vit_baseline": "dima806/deepfake_vs_real_image_detection",
    "vit_v2": "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "siglip": "prithivMLmods/AI-vs-Deepfake-vs-Real-Siglip2",
    "community_forensics": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
}


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()

    elif device.type == "mps":
        torch.mps.synchronize()


class ModelLoader:
    def __init__(self, model_id, device=None):
        self.model_id = model_id
        self.device = (
            torch.device(device)
            if device is not None
            else select_device()
        )

        self.model = None
        self.processor = None
        self.loading_time = None

    def load(self):
        start_time = time.perf_counter()

        self.processor = AutoImageProcessor.from_pretrained(
            self.model_id
        )

        self.model = AutoModelForImageClassification.from_pretrained(
            self.model_id
        )

        self.model = self.model.to(self.device)

        self.model.eval()

        synchronize(self.device)

        self.loading_time = time.perf_counter() - start_time

        return self

    def get_information(self):
        if self.model is None:
            raise RuntimeError("Model is not loaded")

        total_parameters = sum(
            p.numel()
            for p in self.model.parameters()
        )

        trainable_parameters = sum(
            p.numel()
            for p in self.model.parameters()
            if p.requires_grad
        )

        parameter_bytes = sum(
            p.numel() * p.element_size()
            for p in self.model.parameters()
        )

        return {
            "model_id": self.model_id,
            "architecture": self.model.__class__.__name__,
            "processor": self.processor.__class__.__name__,
            "device": str(self.device),
            "num_labels": self.model.config.num_labels,
            "labels": self.model.config.id2label,
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "parameter_memory_mb": parameter_bytes / (1024 ** 2),
            "loading_time_seconds": self.loading_time,
        }

    def verify(self, image):
        if self.model is None:
            raise RuntimeError("Model is not loaded")

        image = image.convert("RGB")

        inputs = self.processor(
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
            outputs = self.model(**inputs)

        synchronize(self.device)

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        logits = outputs.logits

        expected_shape = (
            1,
            self.model.config.num_labels
        )

        assert tuple(logits.shape) == expected_shape
        assert torch.isfinite(logits).all().item()

        return {
            "input_shape": list(inputs["pixel_values"].shape),
            "output_shape": list(logits.shape),
            "logits": logits.cpu().tolist(),
            "inference_time_ms": inference_time,
            "verification": "PASSED",
        }

    def unload(self):
        self.model = None
        self.processor = None

        gc.collect()

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        elif self.device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    image_path = ROOT_DIR / "assets" / "images" / "sample.jpg"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    results = []

    print("=" * 70)
    print("DYNAMIC MODEL LOADING")
    print("=" * 70)

    print("Selected Device:", select_device())

    for model_key, model_id in MODEL_IDS.items():
        print("\n" + "=" * 70)
        print("Model Key:", model_key)
        print("Model ID:", model_id)
        print("=" * 70)

        loader = ModelLoader(model_id)

        try:
            loader.load()

            information = loader.get_information()
            verification = loader.verify(image)

            result = {
                "model_key": model_key,
                **information,
                **verification,
                "status": "SUCCESS",
            }

            results.append(result)

            for key, value in result.items():
                print(f"{key}: {value}")

        except Exception as error:
            results.append({
                "model_key": model_key,
                "model_id": model_id,
                "status": "FAILED",
                "error": str(error),
            })

            print("Error:", error)

        finally:
            loader.unload()

    report_path = REPORT_DIR / "model_loading_results.json"

    with open(report_path, "w") as file:
        json.dump(results, file, indent=4)

    successful = sum(
        result["status"] == "SUCCESS"
        for result in results
    )

    failed = len(results) - successful

    print("\n" + "=" * 70)
    print("MODEL LOADING SUMMARY")
    print("=" * 70)

    print("Total Models:", len(results))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Report Saved:", report_path)

    if failed == 0:
        print("\nMODEL LOADING TEST PASSED")
    else:
        print("\nMODEL LOADING TEST INCOMPLETE")