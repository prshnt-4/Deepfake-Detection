import cv2
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Image not found")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


height, width = image.shape[:2]
resized_224 = cv2.resize(
    image,
    (224, 224),
    interpolation=cv2.INTER_AREA
)
resized_64 = cv2.resize(
    image,
    (64, 64),
    interpolation=cv2.INTER_AREA
)
enlarged = cv2.resize(
    image,
    None,
    fx=2,
    fy=2,
    interpolation=cv2.INTER_CUBIC
)

new_width = 224
new_height = round(height * new_width / width)

aspect_preserved = cv2.resize(
    image,
    (new_width, new_height),
    interpolation=cv2.INTER_AREA
)

print("Original Shape:", image.shape)
print("224x224 Shape:", resized_224.shape)
print("64x64 Shape:", resized_64.shape)

print("Enlarged Shape:", enlarged.shape)
print("Aspect Preserved Shape:", aspect_preserved.shape)

images = [
    image,
    resized_224,
    resized_64,
    enlarged,
    aspect_preserved
]

titles = [
    "Original Image",
    "224 x 224",
    "64 x 64",
    "2x Enlarged",
    "Aspect Ratio Preserved"
]

plt.figure(figsize=(16, 8))

for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(2, 3, i + 1)
    plt.imshow(img, interpolation="nearest")
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()