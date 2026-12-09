import cv2
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"


image_bgr = cv2.imread(str(IMAGE_PATH))

if image_bgr is None:
    raise FileNotFoundError("Image not found")

image_rgb = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2RGB
)

image_gray = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2GRAY
)
image_hsv = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2HSV
)


print("BGR Shape:", image_bgr.shape)

print("RGB Shape:", image_rgb.shape)
print("Grayscale Shape:", image_gray.shape)


print("HSV Shape:", image_hsv.shape)


print("\nFirst BGR Pixel:", image_bgr[0, 0])
print("First RGB Pixel:", image_rgb[0, 0])
print("First Grayscale Pixel:", image_gray[0, 0])

print("First HSV Pixel:", image_hsv[0, 0])


plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_bgr)
plt.title("BGR interpreted as RGB")


plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(image_rgb)

plt.title("Correct RGB Image")

plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(image_gray, cmap="gray", vmin=0, vmax=255)
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.show()