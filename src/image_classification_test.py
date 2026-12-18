import torch
import time
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor
from transformers import AutoModelForImageClassification

BASE_DIR = Path(__file__).resolve().parents[1]

IMAGE_DIR = BASE_DIR / "assets" / "images"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "dima806/deepfake_vs_real_image_detection"

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

processor = AutoImageProcessor.from_pretrained(MODEL_ID)

model = AutoModelForImageClassification.from_pretrained(
    MODEL_ID
).to(device)

model.eval()

image_paths = sorted(
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
)

if not image_paths:
    raise FileNotFoundError("No testing images found")

results = []

for image_path in image_paths:

    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        ).cpu()[0]

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    scores = {
        model.config.id2label[index].lower(): probability.item()
        for index, probability in enumerate(probabilities)
    }

    prediction = max(scores, key=scores.get)

    confidence = scores[prediction]

    filename = image_path.name.lower()

    if filename.startswith("real_"):
        actual = "real"
    elif filename.startswith("fake_"):
        actual = "fake"
    else:
        actual = "unknown"

    correct = (
        prediction == actual
        if actual != "unknown"
        else None
    )

    results.append({
        "image": image_path.name,
        "actual": actual,
        "prediction": prediction,
        "real_probability": scores["real"],
        "fake_probability": scores["fake"],
        "confidence": confidence,
        "inference_ms": inference_time,
        "correct": correct
    })

    print("=" * 50)
    print("Image:", image_path.name)
    print("Actual:", actual)
    print("Prediction:", prediction)
    print(f"Real: {scores['real']:.2%}")
    print(f"Fake: {scores['fake']:.2%}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Inference: {inference_time:.2f} ms")
    print("Correct:", correct)

df = pd.DataFrame(results)

df.to_csv(
    REPORT_DIR / "image_classification_results.csv",
    index=False
)

labeled = df[df["actual"] != "unknown"]

print("\n" + "=" * 50)
print("CLASSIFICATION SUMMARY")
print("=" * 50)

print("Total Images:", len(df))
print("Labeled Images:", len(labeled))

if not labeled.empty:
    accuracy = labeled["correct"].mean()

    print("Correct Predictions:", labeled["correct"].sum())
    print(f"Sample Accuracy: {accuracy:.2%}")

print(f"Average Inference: {df['inference_ms'].mean():.2f} ms")

columns = 3
rows = (len(image_paths) + columns - 1) // columns

fig, axes = plt.subplots(
    rows,
    columns,
    figsize=(15, rows * 5),
    squeeze=False
)

axes = axes.flatten()

for index, result in enumerate(results):

    image = Image.open(
        IMAGE_DIR / result["image"]
    ).convert("RGB")

    color = (
        "green" if result["prediction"] == "real"
        else "red"
    )

    axes[index].imshow(image)

    axes[index].set_title(
        f"{result['image']}\n"
        f"Actual: {result['actual'].upper()}\n"
        f"Prediction: {result['prediction'].upper()}\n"
        f"Confidence: {result['confidence']:.2%}",
        color=color,
        fontsize=12
    )

    axes[index].axis("off")

for index in range(len(results), len(axes)):
    axes[index].axis("off")

plt.suptitle(
    "Deepfake Detection - Image Classification",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "image_classification_preview.png",
    dpi=150
)

plt.show()

plt.figure(figsize=(12, 6))

plt.bar(
    df["image"],
    df["real_probability"] * 100,
    label="Real",
    color="green"
)

plt.bar(
    df["image"],
    df["fake_probability"] * 100,
    bottom=df["real_probability"] * 100,
    label="Fake",
    color="red"
)

plt.ylabel("Model Probability (%)")
plt.title("Real vs Fake Probability Distribution")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "classification_probabilities.png",
    dpi=150
)

print("\nIMAGE CLASSIFICATION TEST COMPLETED")

plt.show()
