import cv2
import torch
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor
from transformers import AutoModelForImageClassification

BASE_DIR = Path(__file__).resolve().parents[1]

IMAGE_DIR = BASE_DIR / "assets" / "images"
REPORT_DIR = BASE_DIR / "outputs" / "reports"
FACE_DIR = BASE_DIR / "outputs" / "faces" / "comparison"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FACE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "dima806/deepfake_vs_real_image_detection"

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Selected Device:", device)

processor = AutoImageProcessor.from_pretrained(MODEL_ID)

model = AutoModelForImageClassification.from_pretrained(
    MODEL_ID
).to(device)

model.eval()

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if detector.empty():
    raise RuntimeError("Unable to load face detector")


def predict(image):

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    start = time.perf_counter()

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(
            logits,
            dim=1
        ).cpu()[0]

    elapsed = (time.perf_counter() - start) * 1000

    scores = {
        model.config.id2label[i].lower(): value.item()
        for i, value in enumerate(probabilities)
    }

    prediction = max(scores, key=scores.get)

    return {
        "prediction": prediction,
        "confidence": scores[prediction],
        "real": scores["real"],
        "fake": scores["fake"],
        "inference_ms": elapsed
    }


def extract_face(image):

    rgb = np.array(image)

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(
        faces,
        key=lambda box: box[2] * box[3]
    )

    padding = int(max(w, h) * 0.20)

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)

    x2 = min(rgb.shape[1], x + w + padding)
    y2 = min(rgb.shape[0], y + h + padding)

    face = rgb[y1:y2, x1:x2]

    return Image.fromarray(face)


image_paths = sorted(
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in [
        ".jpg", ".jpeg", ".png", ".webp"
    ]
)

if not image_paths:
    raise FileNotFoundError("No images found")

results = []

fig, axes = plt.subplots(
    len(image_paths),
    2,
    figsize=(10, len(image_paths) * 3.5),
    squeeze=False
)

for index, path in enumerate(image_paths):

    image = Image.open(path).convert("RGB")

    filename = path.name.lower()

    if filename.startswith("real_"):
        actual = "real"
    elif filename.startswith("fake_"):
        actual = "fake"
    else:
        actual = "unknown"

    full_result = predict(image)

    face = extract_face(image)

    face_result = None

    if face is not None:

        face_result = predict(face)

        face.save(
            FACE_DIR / f"{path.stem}_face.jpg"
        )

    results.append({
        "image": path.name,
        "actual": actual,
        "face_detected": face is not None,
        "full_prediction": full_result["prediction"],
        "full_confidence": full_result["confidence"],
        "full_fake_probability": full_result["fake"],
        "full_inference_ms": full_result["inference_ms"],
        "face_prediction": (
            face_result["prediction"]
            if face_result else None
        ),
        "face_confidence": (
            face_result["confidence"]
            if face_result else None
        ),
        "face_fake_probability": (
            face_result["fake"]
            if face_result else None
        ),
        "face_inference_ms": (
            face_result["inference_ms"]
            if face_result else None
        )
    })

    print("=" * 60)
    print("Image:", path.name)
    print("Actual:", actual)

    print(
        f"Full Image: {full_result['prediction'].upper()} "
        f"({full_result['confidence']:.2%})"
    )

    if face_result:
        print(
            f"Cropped Face: {face_result['prediction'].upper()} "
            f"({face_result['confidence']:.2%})"
        )
    else:
        print("Cropped Face: No face detected")

    axes[index, 0].imshow(image)

    axes[index, 0].set_title(
        f"{path.name} | Actual: {actual.upper()}\n"
        f"Full: {full_result['prediction'].upper()} "
        f"{full_result['confidence']:.2%}"
    )

    axes[index, 0].axis("off")

    if face_result:

        axes[index, 1].imshow(face)

        axes[index, 1].set_title(
            f"Face: {face_result['prediction'].upper()} "
            f"{face_result['confidence']:.2%}"
        )

    else:

        axes[index, 1].text(
            0.5,
            0.5,
            "No Face Detected",
            ha="center",
            va="center"
        )

    axes[index, 1].axis("off")

df = pd.DataFrame(results)

df.to_csv(
    REPORT_DIR / "face_classification_comparison.csv",
    index=False
)

labeled = df[df["actual"] != "unknown"]

paired = labeled[
    labeled["face_detected"]
]

print("\n" + "=" * 60)
print("COMPARISON SUMMARY")
print("=" * 60)

print("Total Images:", len(df))
print("Labeled Images:", len(labeled))
print("Faces Detected:", df["face_detected"].sum())
print("Comparable Labeled Images:", len(paired))

if not labeled.empty:

    full_accuracy = (
        labeled["full_prediction"] ==
        labeled["actual"]
    ).mean()

    print(f"Overall Full Image Accuracy: {full_accuracy:.2%}")

if not paired.empty:

    paired_full_accuracy = (
        paired["full_prediction"] ==
        paired["actual"]
    ).mean()

    face_accuracy = (
        paired["face_prediction"] ==
        paired["actual"]
    ).mean()

    improvement = (
        face_accuracy - paired_full_accuracy
    ) * 100

    print(f"Paired Full Image Accuracy: {paired_full_accuracy:.2%}")
    print(f"Paired Face Accuracy: {face_accuracy:.2%}")
    print(f"Accuracy Change: {improvement:+.2f} percentage points")

fig.suptitle(
    "Full Image vs Cropped Face Classification",
    fontsize=18
)

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "face_classification_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

positions = np.arange(len(df))
width = 0.35

plt.figure(figsize=(13, 6))

plt.bar(
    positions - width / 2,
    df["full_fake_probability"] * 100,
    width,
    label="Full Image"
)

plt.bar(
    positions + width / 2,
    df["face_fake_probability"] * 100,
    width,
    label="Cropped Face"
)

plt.axhline(
    50,
    linestyle="--",
    label="Decision Threshold"
)

plt.xticks(
    positions,
    df["image"],
    rotation=45
)

plt.ylabel("Fake Probability (%)")
plt.title("Full Image vs Cropped Face Fake Probability")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "face_probability_comparison.png",
    dpi=150
)

print("\nFACE CLASSIFICATION COMPARISON COMPLETED")

plt.show()