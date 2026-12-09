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

VIDEO_PATH = BASE_DIR / "assets" / "videos" / "sample.mp4"
OUTPUT_DIR = BASE_DIR / "outputs" / "faces" / "video"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = (
    BASE_DIR / "models" / "blaze_face_short_range.tflite"
)

TARGET_FPS = 1
FACE_SIZE = 224
MIN_CONFIDENCE = 0.5
PADDING = 0.20

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

options = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=MIN_CONFIDENCE
)

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Unable to open video")

fps = cap.get(cv2.CAP_PROP_FPS)

if not np.isfinite(fps) or fps <= 0:
    cap.release()
    raise ValueError("Invalid video FPS")

frame_index = 0
sampled_frames = 0
total_faces = 0
frames_with_faces = 0
next_sample_time = 0.0

records = []
preview_images = []

start_time = time.perf_counter()

try:
    with vision.FaceDetector.create_from_options(
        options
    ) as detector:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps

            if timestamp + 1e-9 < next_sample_time:
                frame_index += 1
                continue

            sampled_frames += 1
            next_sample_time += 1 / TARGET_FPS

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            result = detector.detect(mp_image)

            height, width = frame.shape[:2]

            face_count = 0

            for detection in result.detections:

                box = detection.bounding_box

                confidence = detection.categories[0].score

                pad_x = int(box.width * PADDING)
                pad_y = int(box.height * PADDING)

                x1 = max(0, box.origin_x - pad_x)
                y1 = max(0, box.origin_y - pad_y)

                x2 = min(
                    width,
                    box.origin_x + box.width + pad_x
                )

                y2 = min(
                    height,
                    box.origin_y + box.height + pad_y
                )

                if x2 <= x1 or y2 <= y1:
                    continue

                face = frame[y1:y2, x1:x2]

                if face.size == 0:
                    continue

                resized_face = cv2.resize(
                    face,
                    (FACE_SIZE, FACE_SIZE)
                )

                filename = (
                    f"frame_{frame_index:05d}"
                    f"_face_{face_count + 1}.png"
                )

                output_path = OUTPUT_DIR / filename

                if not cv2.imwrite(
                    str(output_path),
                    resized_face
                ):
                    raise IOError(
                        f"Unable to save {output_path}"
                    )

                face_count += 1
                total_faces += 1

                records.append({
                    "Frame": frame_index,
                    "Timestamp": round(timestamp, 3),
                    "Face": face_count,
                    "Confidence": round(confidence, 4),
                    "X1": x1,
                    "Y1": y1,
                    "X2": x2,
                    "Y2": y2,
                    "Filename": filename
                })

                if len(preview_images) < 12:

                    preview_images.append((
                        cv2.cvtColor(
                            resized_face,
                            cv2.COLOR_BGR2RGB
                        ),
                        timestamp,
                        confidence
                    ))

            if face_count > 0:
                frames_with_faces += 1

            print(
                f"Time: {timestamp:.2f}s | "
                f"Faces: {face_count}"
            )

            frame_index += 1

finally:
    cap.release()

processing_time = time.perf_counter() - start_time

report = pd.DataFrame(
    records,
    columns=[
        "Frame",
        "Timestamp",
        "Face",
        "Confidence",
        "X1",
        "Y1",
        "X2",
        "Y2",
        "Filename"
    ]
)

report.to_csv(
    REPORT_DIR / "video_face_extraction.csv",
    index=False
)

detection_rate = (
    frames_with_faces / sampled_frames * 100
    if sampled_frames > 0 else 0
)

print("\n" + "=" * 60)
print("VIDEO FACE EXTRACTION SUMMARY")
print("=" * 60)

print("Original Frames:", frame_index)
print("Sampled Frames:", sampled_frames)
print("Frames With Faces:", frames_with_faces)
print("Total Faces Extracted:", total_faces)
print("Detection Rate:", round(detection_rate, 2), "%")
print("Processing Time:", round(processing_time, 3), "seconds")

if total_faces == 0:
    raise RuntimeError("No faces detected")

fig, axes = plt.subplots(
    3,
    4,
    figsize=(14, 10)
)

axes = axes.flatten()

for ax in axes:
    ax.axis("off")

for i, (face, timestamp, confidence) in enumerate(
    preview_images
):

    axes[i].imshow(face)

    axes[i].set_title(
        f"{timestamp:.2f}s | {confidence:.1%}"
    )

plt.suptitle("Extracted Video Faces")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "video_face_preview.png",
    dpi=150
)

print("\nVIDEO FACE EXTRACTION TEST PASSED")

plt.show()