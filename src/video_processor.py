import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
import time
BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = BASE_DIR / "assets" / "videos" / "sample.mp4"
OUTPUT_DIR = BASE_DIR / "outputs" / "frames"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FPS = 1
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(
        f"Unable to open video: {VIDEO_PATH}"
    )


original_fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)
width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)
height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)


if not np.isfinite(original_fps) or original_fps <= 0:
    cap.release()
    raise ValueError("Invalid video FPS")


duration = total_frames / original_fps


print("=" * 60)
print("VIDEO INFORMATION")
print("=" * 60)

print("Video Path:", VIDEO_PATH)
print("Original FPS:", original_fps)
print("Total Frames:", total_frames)
print("Width:", width)
print("Height:", height)
print("Duration:", round(duration, 2), "seconds")
print("Target FPS:", TARGET_FPS)

frame_index = 0
saved_count = 0
next_sample_time = 0.0

extracted_frames = []
frame_records = []

start_time = time.perf_counter()

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        timestamp = frame_index / original_fps
        if timestamp + 1e-9 >= next_sample_time:

            filename = f"frame_{saved_count:04d}.jpg"

            output_path = OUTPUT_DIR / filename

            saved = cv2.imwrite(
                str(output_path),
                frame
            )

            if not saved:
                raise IOError(
                    f"Unable to save {output_path}"
                )

            frame_records.append({
                "Sample Index": saved_count,
                "Original Frame": frame_index,
                "Timestamp (s)": round(timestamp, 3),
                "Filename": filename
            })

            if len(extracted_frames) < 6:

                extracted_frames.append(
                    cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )
                )

            print(
                f"Saved: {filename} | "
                f"Time: {timestamp:.2f}s"
            )

            saved_count += 1

            next_sample_time += 1 / TARGET_FPS

        frame_index += 1

finally:

    cap.release()


end_time = time.perf_counter()

processing_time = end_time - start_time

if saved_count == 0:
    raise RuntimeError("No frames extracted")


report = pd.DataFrame(frame_records)

report_path = REPORT_DIR / "video_frames.csv"

report.to_csv(
    report_path,
    index=False
)

print("\n" + "=" * 60)
print("FRAME EXTRACTION SUMMARY")
print("=" * 60)

print("Original Frames Read:", frame_index)
print("Extracted Frames:", saved_count)
print("Processing Time:", round(processing_time, 3), "seconds")

reduction = (
    1 - saved_count / frame_index
) * 100

print("Frame Reduction:", round(reduction, 2), "%")
print("Frames Saved To:", OUTPUT_DIR)
print("Report Saved To:", report_path)

fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 8)
)

axes = axes.flatten()

for ax in axes:
    ax.axis("off")


for i, frame in enumerate(extracted_frames):

    axes[i].imshow(frame)

    timestamp = frame_records[i]["Timestamp (s)"]

    axes[i].set_title(
        f"Frame {i + 1} | {timestamp:.2f}s"
    )


plt.suptitle("Extracted Video Frames")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "video_frame_preview.png",
    dpi=150
)

print("\nVIDEO FRAME EXTRACTION TEST PASSED")

plt.show()