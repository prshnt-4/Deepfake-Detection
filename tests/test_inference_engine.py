import sys

from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(BASE_DIR / "src")
)

from inference_engine import DeepfakeDetector

IMAGE_DIR = BASE_DIR / "assets" / "images"

detector = DeepfakeDetector()

print("=" * 60)
print("DEEPFAKE INFERENCE ENGINE")
print("=" * 60)

print("Model:", detector.model_id)
print("Device:", detector.device)

image_paths = sorted(
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    ]
)

assert image_paths, "No test images found"

for path in image_paths:

    result = detector.predict_image(path)

    print("\n" + "=" * 60)
    print("Image:", path.name)
    print("Prediction:", result["prediction"])
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Real: {result['real_probability']:.2%}")
    print(f"Fake: {result['fake_probability']:.2%}")
    print(f"Inference: {result['inference_ms']:.2f} ms")

    assert result["prediction"] in ["REAL", "FAKE"]

    assert abs(
        result["real_probability"] +
        result["fake_probability"] - 1
    ) < 1e-5

with Image.open(image_paths[0]) as image:

    comparison = detector.compare_predictions(
        image,
        None
    )

    assert comparison["assessment"] == "FACE_UNAVAILABLE"

print("\nINFERENCE ENGINE TEST PASSED")