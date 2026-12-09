import cv2
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"

OUTPUT_DIR = BASE_DIR / "outputs" / "faces"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Unable to load image: {IMAGE_PATH}"
    )
gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)
cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    raise RuntimeError("Unable to load Haar Cascade")
faces = face_detector.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print("=" * 50)
print("AUTOMATIC FACE DETECTION")
print("=" * 50)

print("Image Shape:", image.shape)
print("Faces Detected:", len(faces))

# Handle no-face case
if len(faces) == 0:
    print("No faces detected.")
    raise SystemExit(0)
annotated_image = image.copy()

extracted_faces = []
for i, (x, y, w, h) in enumerate(faces):

    print(f"\nFace {i + 1}")
    print("X:", x)
    print("Y:", y)
    print("Width:", w)
    print("Height:", h)
    cv2.rectangle(
        annotated_image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )
    cv2.putText(
        annotated_image,
        f"Face {i + 1}",
        (x, max(y - 10, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )


    face_roi = image[y:y+h, x:x+w]
    resized_face = cv2.resize(
        face_roi,
        (224, 224)
    )

    extracted_faces.append(resized_face)
    output_path = OUTPUT_DIR / f"face_{i + 1}.jpg"

    if not cv2.imwrite(str(output_path), resized_face):
        raise IOError(f"Unable to save: {output_path}")

    print("Extracted Shape:", face_roi.shape)
    print("Resized Shape:", resized_face.shape)
    print("Saved To:", output_path)


annotated_path = OUTPUT_DIR / "detected_faces.jpg"

if not cv2.imwrite(str(annotated_path), annotated_image):
    raise IOError("Unable to save annotated image")
original_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

annotated_rgb = cv2.cvtColor(
    annotated_image,
    cv2.COLOR_BGR2RGB
)

first_face_rgb = cv2.cvtColor(
    extracted_faces[0],
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(annotated_rgb)
plt.title(f"Detected Faces: {len(faces)}")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(first_face_rgb)
plt.title("Extracted Face 224 x 224")
plt.axis("off")

plt.tight_layout()

print("\nFACE DETECTION TEST PASSED")

plt.show()