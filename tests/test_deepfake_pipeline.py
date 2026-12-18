import sys
import json

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(BASE_DIR / "src")
)

from deepfake_pipeline import DeepfakePipeline


IMAGE_DIR = BASE_DIR / "assets" / "images"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FACE_MODEL_PATH = MODEL_DIR / "blaze_face_short_range.tflite"

if not FACE_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Face detection model not found: {FACE_MODEL_PATH}"
    )

pipeline = DeepfakePipeline(FACE_MODEL_PATH)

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

reports = []

try:

    for path in image_paths:

        result = pipeline.analyze_image(path)

        result["filename"] = path.name

        reports.append(result)

        print("\n" + "=" * 60)
        print("Image:", path.name)
        print("=" * 60)

        full = result["full_image"]

        print("Full Image:", full["prediction"])
        print(f"Confidence: {full['confidence']:.2%}")
        print("Faces Detected:", result["faces_detected"])

        for face in result["faces"]:

            prediction = face["classification"]

            print(f"\nFace {face['face_id']}")
            print("Prediction:", prediction["prediction"])
            print(f"Confidence: {prediction['confidence']:.2%}")

            print(
                f"Detection Confidence: "
                f"{face['detection_confidence']:.2%}"
            )

            print("Agreement:", face["agreement"])

        print("\nAssessment:", result["assessment"])

        print(
            f"Processing Time: "
            f"{result['processing_ms']:.2f} ms"
        )

        assert result["faces_detected"] == len(result["faces"])

        assert result["assessment"] in [
            "CONSISTENT",
            "INCONCLUSIVE",
            "FACE_UNAVAILABLE"
        ]

    report_path = REPORT_DIR / "deepfake_pipeline_results.json"

    with open(report_path, "w") as file:
        json.dump(reports, file, indent=4)

    print("\nReport Saved:", report_path)
    print("\nDEEPFAKE PIPELINE TEST PASSED")

finally:

    pipeline.close()