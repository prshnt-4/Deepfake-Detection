import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE_DIR / "assets" / "images" / "sample.jpg"

LANDMARK_PATH = (
    BASE_DIR / "outputs" / "faces" / "landmarks_face_1.npy"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "faces"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Unable to load image")

if not LANDMARK_PATH.exists():
    raise FileNotFoundError("Landmark file not found")

landmarks = np.load(LANDMARK_PATH)

assert landmarks.shape == (478, 3)
assert np.isfinite(landmarks).all()


height, width = image.shape[:2]
points = landmarks[:, :2].copy()

points[:, 0] *= width
points[:, 1] *= height
eye_1 = points[468]
eye_2 = points[473]


if eye_1[0] > eye_2[0]:
    eye_1, eye_2 = eye_2, eye_1

dx = float(eye_2[0] - eye_1[0])
dy = float(eye_2[1] - eye_1[1])


angle = np.degrees(np.arctan2(dy, dx))
eye_distance = np.sqrt(dx**2 + dy**2)

if eye_distance < 1:
    raise ValueError("Invalid eye distance")

eye_center = (
    float((eye_1[0] + eye_2[0]) / 2),
    float((eye_1[1] + eye_2[1]) / 2)
)

OUTPUT_SIZE = 224

DESIRED_EYE_DISTANCE = OUTPUT_SIZE * 0.35

DESIRED_EYE_CENTER = (
    OUTPUT_SIZE * 0.5,
    OUTPUT_SIZE * 0.40
)

scale = DESIRED_EYE_DISTANCE / eye_distance
matrix = cv2.getRotationMatrix2D(
    eye_center,
    float(angle),
    float(scale)
)

matrix[0, 2] += (
    DESIRED_EYE_CENTER[0] - eye_center[0]
)

matrix[1, 2] += (
    DESIRED_EYE_CENTER[1] - eye_center[1]
)

aligned_face = cv2.warpAffine(
    image,
    matrix,
    (OUTPUT_SIZE, OUTPUT_SIZE),
    flags=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT
)
eye_points = np.array(
    [[eye_1, eye_2]],
    dtype=np.float32
)

aligned_eyes = cv2.transform(
    eye_points,
    matrix
)[0]

annotated_image = image.copy()

p1 = tuple(eye_1.astype(int))
p2 = tuple(eye_2.astype(int))

cv2.circle(
    annotated_image, p1, 4, (0, 255, 0), -1
)

cv2.circle(
    annotated_image, p2, 4, (0, 255, 0), -1
)

cv2.line(
    annotated_image, p1, p2, (0, 0, 255), 2
)
aligned_annotated = aligned_face.copy()

a1 = tuple(aligned_eyes[0].astype(int))
a2 = tuple(aligned_eyes[1].astype(int))

cv2.circle(
    aligned_annotated, a1, 4, (0, 255, 0), -1
)

cv2.circle(
    aligned_annotated, a2, 4, (0, 255, 0), -1
)

cv2.line(
    aligned_annotated, a1, a2, (0, 0, 255), 2
)
print("=" * 50)
print("AUTOMATIC FACE ALIGNMENT")
print("=" * 50)

print("Image Shape:", image.shape)

print("Eye 1:", eye_1)
print("Eye 2:", eye_2)

print(f"Rotation Angle: {angle:.4f} degrees")
print(f"Original Eye Distance: {eye_distance:.4f}")
print(f"Desired Eye Distance: {DESIRED_EYE_DISTANCE:.4f}")
print(f"Scaling Factor: {scale:.4f}")

print("Eye Center:", eye_center)

print("\nAffine Transformation Matrix:")
print(matrix)

print("\nAligned Eye Coordinates:")
print(aligned_eyes)

print("\nAligned Face Shape:", aligned_face.shape)


vertical_difference = abs(
    aligned_eyes[0][1] - aligned_eyes[1][1]
)

print(
    f"Aligned Eye Vertical Difference: "
    f"{vertical_difference:.6f} pixels"
)

assert aligned_face.shape == (224, 224, 3)

assert vertical_difference < 0.01

assert np.isclose(
    np.linalg.norm(aligned_eyes[1] - aligned_eyes[0]),
    DESIRED_EYE_DISTANCE,
    atol=0.01
)

output_path = OUTPUT_DIR / "aligned_face.jpg"

if not cv2.imwrite(str(output_path), aligned_face):
    raise IOError("Unable to save aligned face")

print("\nSaved To:", output_path)

print("\nFACE ALIGNMENT TEST PASSED")

plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))


plt.title("Original Eye Alignment")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB))

plt.title("Aligned Face 224 x 224")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(aligned_annotated, cv2.COLOR_BGR2RGB))


plt.title("Verified Eye Alignment")
plt.axis("off")

plt.tight_layout()
plt.show()