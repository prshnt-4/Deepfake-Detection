import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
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

OUTPUT_DIR = BASE_DIR / "outputs" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_RUNS = 100
WARMUP_RUNS = 10
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Sample image not found")

if not MODEL_PATH.exists():
    raise FileNotFoundError("MediaPipe model not found")
gray_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

rgb_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_image
)


cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

haar_detector = cv2.CascadeClassifier(cascade_path)

if haar_detector.empty():
    raise RuntimeError("Unable to load Haar Cascade")

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)
options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.5
)

def detect_haar():

    return haar_detector.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )


def benchmark(detector_function):
    for _ in range(WARMUP_RUNS):
        detector_function()

    execution_times = []
    result = None
    for _ in range(NUM_RUNS):

        start = time.perf_counter()

        result = detector_function()

        end = time.perf_counter()

        elapsed_ms = (end - start) * 1000

        execution_times.append(elapsed_ms)

    return np.array(execution_times), result


print("=" * 60)
print("FACE DETECTOR BENCHMARK")
print("=" * 60)

print("Image Shape:", image.shape)
print("Benchmark Runs:", NUM_RUNS)


print("Warm-up Runs:", WARMUP_RUNS)

print("\nBenchmarking Haar Cascade...")

haar_times, haar_faces = benchmark(detect_haar)


print("Benchmarking MediaPipe...")



with vision.FaceDetector.create_from_options(
    options
) as mediapipe_detector:

    def detect_mediapipe():
        return mediapipe_detector.detect(mp_image)

    mediapipe_times, mediapipe_result = benchmark(
        detect_mediapipe
    )

def calculate_statistics(name, times, face_count):

    average_time = np.mean(times)

    return {
        "Detector": name,
        "Faces Detected": face_count,
        "Mean Time (ms)": average_time,
        "Median Time (ms)": np.median(times),
        "Min Time (ms)": np.min(times),
        "Max Time (ms)": np.max(times),
        "Std Dev (ms)": np.std(times),
        "Estimated FPS": 1000 / average_time
    }


haar_stats = calculate_statistics(
    "Haar Cascade",
    haar_times,
    len(haar_faces)
)

mediapipe_stats = calculate_statistics(
    "MediaPipe",
    mediapipe_times,
    len(mediapipe_result.detections)
)

results = pd.DataFrame([
    haar_stats,
    mediapipe_stats
])


print("\nBENCHMARK RESULTS")
print("=" * 60)

print(
    results.round(3).to_string(index=False)
)


speed_ratio = (
    np.mean(haar_times)
    / np.mean(mediapipe_times)
)

if speed_ratio >= 1:

    print(
        f"\nMediaPipe is {speed_ratio:.2f}x "
        "faster on this benchmark."
    )

else:

    print(
        f"\nHaar Cascade is {1 / speed_ratio:.2f}x "
        "faster on this benchmark."
    )

csv_path = OUTPUT_DIR / "face_detector_benchmark.csv"

results.to_csv(csv_path, index=False)
raw_results = pd.DataFrame({
    "Run": np.arange(1, NUM_RUNS + 1),
    "Haar Cascade (ms)": haar_times,
    "MediaPipe (ms)": mediapipe_times
})

raw_results.to_csv(
    OUTPUT_DIR / "face_detector_raw_times.csv",
    index=False
)
haar_image = image.copy()

for x, y, w, h in haar_faces:

    cv2.rectangle(
        haar_image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

mediapipe_image = image.copy()

for detection in mediapipe_result.detections:

    box = detection.bounding_box

    x = box.origin_x
    y = box.origin_y
    w = box.width
    h = box.height

    confidence = detection.categories[0].score

    cv2.rectangle(
        mediapipe_image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        mediapipe_image,
        f"{confidence * 100:.1f}%",
        (x, max(15, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1
    )


plt.figure(figsize=(14, 10))

plt.subplot(2, 2, 1)

plt.imshow(
    cv2.cvtColor(haar_image, cv2.COLOR_BGR2RGB)
)

plt.title("Haar Cascade Detection")
plt.axis("off")


plt.subplot(2, 2, 2)

plt.imshow(
    cv2.cvtColor(mediapipe_image, cv2.COLOR_BGR2RGB)
)

plt.title("MediaPipe Detection")
plt.axis("off")


plt.subplot(2, 2, 3)

plt.bar(
    results["Detector"],
    results["Mean Time (ms)"]
)

plt.title("Average Inference Time")
plt.ylabel("Time (ms)")
plt.grid(axis="y", alpha=0.3)
plt.subplot(2, 2, 4)

plt.plot(
    haar_times,
    label="Haar Cascade"
)

plt.plot(
    mediapipe_times,
    label="MediaPipe"
)

plt.title("Inference Time Across 100 Runs")
plt.xlabel("Run")
plt.ylabel("Time (ms)")
plt.legend()
plt.grid(alpha=0.3)


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "face_detector_benchmark.png",
    dpi=150
)

assert len(haar_times) == NUM_RUNS
assert len(mediapipe_times) == NUM_RUNS

assert np.isfinite(haar_times).all()
assert np.isfinite(mediapipe_times).all()

assert np.all(haar_times > 0)
assert np.all(mediapipe_times > 0)


print("\nReports Saved To:", OUTPUT_DIR)

print("\nFACE DETECTOR BENCHMARK TEST PASSED")

plt.show()