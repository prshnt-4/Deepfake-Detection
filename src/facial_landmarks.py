import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"

MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"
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

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=5,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5
)


with vision.FaceLandmarker.create_from_options(
    options
) as landmarker:

    start_time = time.perf_counter()

    result = landmarker.detect(mp_image)

    end_time = time.perf_counter()


inference_time = (end_time - start_time) * 1000

faces = result.face_landmarks


print("=" * 50)
print("FACIAL LANDMARK DETECTION")
print("=" * 50)

print("Image Shape:", image.shape)
print("Faces Detected:", len(faces))
print(f"Inference Time: {inference_time:.2f} ms")


if not faces:
    print("No faces detected.")
    raise SystemExit(0)


annotated_image = image.copy()

mesh_image = np.zeros_like(image)


for face_index, landmarks in enumerate(faces):

    print(f"\nFace {face_index + 1}")
    print("Total Landmarks:", len(landmarks))

    coordinates = []

    for index, landmark in enumerate(landmarks):


        x = landmark.x
        y = landmark.y
        z = landmark.z


        pixel_x = int(x * width)
        pixel_y = int(y * height)

        coordinates.append([x, y, z])

        cv2.circle(
            annotated_image,
            (pixel_x, pixel_y),
            1,
            (0, 255, 0),
            -1
        )

        cv2.circle(
            mesh_image,
            (pixel_x, pixel_y),
            1,
            (0, 255, 0),
            -1
        )


    coordinates = np.array(
        coordinates,
        dtype=np.float32
    )

    print("Landmark Array Shape:", coordinates.shape)
    print("Data Type:", coordinates.dtype)

    print("\nFirst Five Landmarks:")
    print(coordinates[:5])

    landmark_path = (
        OUTPUT_DIR /
        f"landmarks_face_{face_index + 1}.npy"
    )

    np.save(landmark_path, coordinates)

    print("Landmarks Saved To:", landmark_path)

    assert coordinates.shape == (478, 3)
    assert np.isfinite(coordinates).all()

if not cv2.imwrite(
    str(OUTPUT_DIR / "facial_landmarks.jpg"),
    annotated_image
):
    raise IOError("Unable to save annotated image")


if not cv2.imwrite(
    str(OUTPUT_DIR / "landmark_mesh.jpg"),
    mesh_image
):
    raise IOError("Unable to save landmark image")


plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(
    cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )
)
plt.title("478 Facial Landmarks")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(
    cv2.cvtColor(
        mesh_image,
        cv2.COLOR_BGR2RGB
    )
)
plt.title("Facial Landmark Point Cloud")
plt.axis("off")

plt.tight_layout()

print("\nFACIAL LANDMARK TEST PASSED")

plt.show()