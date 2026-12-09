import cv2
import mediapipe as mp
import matplotlib.pyplot as plt
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"

MODEL_PATH = (
    BASE_DIR / "models" / "blaze_face_short_range.tflite"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "faces"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

height, width = image.shape[:2]


image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=image_rgb
)

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.5
)
with vision.FaceDetector.create_from_options(
    options
) as detector:

    start_time = time.perf_counter()

    detection_result = detector.detect(mp_image)

    end_time = time.perf_counter()

inference_time = (end_time - start_time) * 1000

detections = detection_result.detections


print("=" * 50)
print("MEDIAPIPE FACE DETECTION")
print("=" * 50)

print("Image Shape:", image.shape)
print("Faces Detected:", len(detections))
print(f"Inference Time: {inference_time:.2f} ms")

if not detections:
    print("No faces detected.")
    raise SystemExit(0)


annotated_image = image.copy()

extracted_faces = []


for i, detection in enumerate(detections):

    bbox = detection.bounding_box

    x = bbox.origin_x
    y = bbox.origin_y
    w = bbox.width
    h = bbox.height

    confidence = detection.categories[0].score
    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(width, x + w)
    y2 = min(height, y + h)

    if x2 <= x1 or y2 <= y1:
        continue

    print(f"\nFace {i + 1}")
    print("X:", x)
    print("Y:", y)
    print("Width:", w)
    print("Height:", h)
    print(f"Confidence: {confidence * 100:.2f}%")

    cv2.rectangle(
        annotated_image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    label = f"Face: {confidence * 100:.1f}%"

    cv2.putText(
        annotated_image,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    for keypoint in detection.keypoints:

        keypoint_x = int(keypoint.x * width)
        keypoint_y = int(keypoint.y * height)

        cv2.circle(
            annotated_image,
            (keypoint_x, keypoint_y),
            3,
            (0, 0, 255),
            -1
        )

    face_roi = image[y1:y2, x1:x2]

    resized_face = cv2.resize(
        face_roi,
        (224, 224)
    )

    extracted_faces.append(resized_face)

    output_path = (
        OUTPUT_DIR / f"mediapipe_face_{i + 1}.jpg"
    )

    if not cv2.imwrite(str(output_path), resized_face):
        raise IOError(f"Unable to save: {output_path}")

    print("Extracted Shape:", face_roi.shape)
    print("Resized Shape:", resized_face.shape)
    print("Keypoints:", len(detection.keypoints))
    print("Saved To:", output_path)


if not extracted_faces:
    raise RuntimeError("No valid face crops generated")

annotated_path = OUTPUT_DIR / "mediapipe_detected.jpg"

if not cv2.imwrite(str(annotated_path), annotated_image):
    raise IOError("Unable to save annotated image")


plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(
    cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
)
plt.title("MediaPipe Detection")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(
    cv2.cvtColor(extracted_faces[0], cv2.COLOR_BGR2RGB)
)
plt.title("Extracted Face 224 x 224")
plt.axis("off")

plt.tight_layout()

print("\nMEDIAPIPE FACE DETECTION TEST PASSED")

plt.show()
