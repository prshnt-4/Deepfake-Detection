import torch
import time
from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor
from transformers import AutoModelForImageClassification

BASE_DIR = Path(__file__).resolve().parents[1]

IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"

MODEL_ID = "dima806/deepfake_vs_real_image_detection"

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("=" * 60)
print("DEEPFAKE IMAGE CLASSIFIER")
print("=" * 60)

print("Selected Device:", device)
print("Model:", MODEL_ID)

start_time = time.perf_counter()

processor = AutoImageProcessor.from_pretrained(MODEL_ID)

model = AutoModelForImageClassification.from_pretrained(
    MODEL_ID
).to(device)

model.eval()

loading_time = time.perf_counter() - start_time

print("Model Loading Time:", round(loading_time, 3), "seconds")
print("Model Architecture:", model.config.model_type)
print("Model Labels:", model.config.id2label)

image = Image.open(IMAGE_PATH).convert("RGB")

inputs = processor(
    images=image,
    return_tensors="pt"
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}

print("Input Tensor Shape:", inputs["pixel_values"].shape)

start_time = time.perf_counter()

with torch.inference_mode():
    outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=1)

probabilities = probabilities.cpu()

inference_time = time.perf_counter() - start_time

predicted_index = probabilities.argmax(dim=1).item()

prediction = model.config.id2label[predicted_index]

confidence = probabilities[0, predicted_index].item()

print("\n" + "=" * 60)
print("CLASSIFICATION RESULTS")
print("=" * 60)

for index, probability in enumerate(probabilities[0]):
    label = model.config.id2label[index]
    print(f"{label}: {probability.item():.2%}")

print("\nPrediction:", prediction)
print(f"Confidence: {confidence:.2%}")
print(f"Inference Time: {inference_time * 1000:.2f} ms")

assert torch.isfinite(probabilities).all().item()

assert abs(probabilities.sum().item() - 1.0) < 1e-5

print("\nDEEPFAKE CLASSIFICATION TEST PASSED")