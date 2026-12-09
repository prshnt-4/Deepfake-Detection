import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Image not found")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

image_rgb = cv2.resize(
    image_rgb,
    (224, 224),
    interpolation=cv2.INTER_AREA
)

normalized_01 = image_rgb.astype(np.float32) / 255.0

normalized_11 = image_rgb.astype(np.float32) / 127.5 - 1.0

mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

normalized_imagenet = (normalized_01 - mean) / std

def print_statistics(name, img):
    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Shape:", img.shape)
    print("Data Type:", img.dtype)
    print("Minimum:", img.min())
    print("Maximum:", img.max())
    print("Mean:", img.mean())
    print("Standard Deviation:", img.std())
    print("First Pixel:", img[0, 0])


print_statistics("ORIGINAL IMAGE", image_rgb)

print_statistics("NORMALIZATION [0, 1]", normalized_01)

print_statistics("NORMALIZATION [-1, 1]", normalized_11)

print_statistics(
    "IMAGENET NORMALIZATION",
    normalized_imagenet
)

assert normalized_01.min() >= 0
assert normalized_01.max() <= 1

assert normalized_11.min() >= -1
assert normalized_11.max() <= 1

print("\nNORMALIZATION TEST PASSED")
recovered_11 = (normalized_11 + 1) / 2

recovered_imagenet = (
    normalized_imagenet * std + mean
)

recovered_imagenet = np.clip(
    recovered_imagenet,
    0,
    1
)

images = [
    image_rgb,
    normalized_01,
    recovered_11,
    recovered_imagenet
]

titles = [
    "Original Image",
    "Normalized [0, 1]",
    "Recovered [-1, 1]",
    "Recovered ImageNet"
]

plt.figure(figsize=(14, 8))

for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(2, 2, i + 1)
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()
