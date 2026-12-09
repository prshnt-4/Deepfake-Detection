import cv2
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"
OUTPUT_DIR = BASE_DIR / "outputs" / "faces"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Image not found")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

x1 = 200
y1 = 20
x2 = 350
y2 = 190


face_roi = image_rgb[y1:y2, x1:x2].copy()
annotated_image = image_rgb.copy()

cv2.rectangle(
    annotated_image,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    2
)

resized_face = cv2.resize(
    face_roi,
    (224, 224),
    interpolation=cv2.INTER_CUBIC
)

output_path = OUTPUT_DIR / "manual_face_crop.jpg"

saved = cv2.imwrite(
    str(output_path),
    cv2.cvtColor(face_roi, cv2.COLOR_RGB2BGR)
)

if not saved:
    raise IOError("Unable to save cropped face")

print("Original Shape:", image_rgb.shape)
print("Face ROI Shape:", face_roi.shape)
print("Resized Face Shape:", resized_face.shape)

print("\nBounding Box:")
print("X1:", x1)
print("Y1:", y1)
print("X2:", x2)
print("Y2:", y2)

print("\nFace Width:", x2 - x1)
print("Face Height:", y2 - y1)

print("\nSaved Face:", output_path)

images = [
    image_rgb,
    annotated_image,
    face_roi,
    resized_face
]

titles = [
    "Original Image",
    "Face Bounding Box",
    "Extracted Face ROI",
    "224 x 224 Face"
]

plt.figure(figsize=(15, 8))

for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(2, 2, i + 1)
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()