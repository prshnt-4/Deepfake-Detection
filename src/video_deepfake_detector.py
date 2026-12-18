import cv2
import time
import json
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from deepfake_pipeline import DeepfakePipeline


BASE_DIR = Path(__file__).resolve().parents[1]

VIDEO_DIR = BASE_DIR / "assets" / "videos"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FACE_MODEL_PATH = MODEL_DIR / "blaze_face_short_range.tflite"

SAMPLE_FPS = 1

SUSPICIOUS_THRESHOLD = 0.5


class VideoDeepfakeDetector:

    def __init__(self, face_model_path):

        self.pipeline = DeepfakePipeline(face_model_path)

    def analyze(self, video_path, sample_fps=1):

        if sample_fps <= 0:
            raise ValueError("Sample FPS must be positive")

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            capture.release()
            raise RuntimeError("Unable to open video")

        start_time = time.perf_counter()

        fps = capture.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if not np.isfinite(fps) or fps <= 0:
            capture.release()
            raise ValueError("Invalid video FPS")

        duration = total_frames / fps

        frame_interval = max(
            1,
            round(fps / sample_fps)
        )

        results = []

        frame_index = 0

        print("=" * 60)
        print("VIDEO INFORMATION")
        print("=" * 60)

        print("Video:", video_path.name)
        print("FPS:", fps)
        print("Resolution:", width, "x", height)
        print("Total Frames:", total_frames)
        print(f"Duration: {duration:.2f} seconds")
        print("Frame Interval:", frame_interval)

        try:

            while True:

                success, frame = capture.read()

                if not success:
                    break

                if frame_index % frame_interval == 0:

                    timestamp = frame_index / fps

                    analysis = self.pipeline.analyze_frame(
                        frame
                    )

                    full = analysis["full_image"]

                    face_probabilities = [
                        face["classification"]["fake_probability"]
                        for face in analysis["faces"]
                    ]

                    mean_face_probability = (
                        float(np.mean(face_probabilities))
                        if face_probabilities
                        else None
                    )

                    max_face_probability = (
                        float(np.max(face_probabilities))
                        if face_probabilities
                        else None
                    )

                    result = {
                        "frame_index": frame_index,
                        "timestamp": timestamp,
                        "prediction": full["prediction"],
                        "confidence": full["confidence"],
                        "real_probability": full[
                            "real_probability"
                        ],
                        "fake_probability": full[
                            "fake_probability"
                        ],
                        "faces_detected": analysis[
                            "faces_detected"
                        ],
                        "mean_face_fake_probability":
                            mean_face_probability,
                        "max_face_fake_probability":
                            max_face_probability,
                        "assessment": analysis["assessment"],
                        "processing_ms": analysis[
                            "processing_ms"
                        ]
                    }

                    results.append(result)

                    print(
                        f"Frame {frame_index:5d} | "
                        f"{timestamp:6.2f}s | "
                        f"{full['prediction']:4s} | "
                        f"Fake: {full['fake_probability']:.2%} | "
                        f"Faces: {analysis['faces_detected']} | "
                        f"{analysis['assessment']}"
                    )

                frame_index += 1

        finally:

            capture.release()

        if not results:
            raise RuntimeError("No frames analyzed")

        probabilities = np.array([
            result["fake_probability"]
            for result in results
        ])

        suspicious_frames = [
            result
            for result in results
            if result["fake_probability"]
            >= SUSPICIOUS_THRESHOLD
        ]

        consistent_frames = sum(
            result["assessment"] == "CONSISTENT"
            for result in results
        )

        inconclusive_frames = sum(
            result["assessment"] == "INCONCLUSIVE"
            for result in results
        )

        face_unavailable_frames = sum(
            result["assessment"] == "FACE_UNAVAILABLE"
            for result in results
        )

        processing_time = (
            time.perf_counter() - start_time
        )

        summary = {
            "video": video_path.name,
            "fps": fps,
            "duration": duration,
            "total_frames": total_frames,
            "frames_read": frame_index,
            "sampled_frames": len(results),
            "effective_sample_fps": fps / frame_interval,
            "resolution": [width, height],
            "mean_fake_probability": float(
                probabilities.mean()
            ),
            "median_fake_probability": float(
                np.median(probabilities)
            ),
            "maximum_fake_probability": float(
                probabilities.max()
            ),
            "minimum_fake_probability": float(
                probabilities.min()
            ),
            "standard_deviation": float(
                probabilities.std()
            ),
            "suspicious_frames": len(suspicious_frames),
            "suspicious_frame_ratio": (
                len(suspicious_frames) / len(results)
            ),
            "suspicious_timestamps": [
                result["timestamp"]
                for result in suspicious_frames
            ],
            "consistent_frames": consistent_frames,
            "inconclusive_frames": inconclusive_frames,
            "face_unavailable_frames":
                face_unavailable_frames,
            "processing_seconds": processing_time
        }

        return {
            "summary": summary,
            "frames": results
        }

    def save_reports(self, report):

        name = Path(
            report["summary"]["video"]
        ).stem

        json_path = REPORT_DIR / f"{name}_analysis.json"

        csv_path = REPORT_DIR / f"{name}_frames.csv"

        with open(json_path, "w") as file:

            json.dump(report, file, indent=4)

        with open(csv_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=report["frames"][0].keys()
            )

            writer.writeheader()

            writer.writerows(report["frames"])

        print("\nJSON Report:", json_path)
        print("CSV Report:", csv_path)

    def visualize(self, report):

        frames = report["frames"]

        timestamps = [
            frame["timestamp"]
            for frame in frames
        ]

        full_probabilities = [
            frame["fake_probability"] * 100
            for frame in frames
        ]

        face_probabilities = [
            frame["mean_face_fake_probability"] * 100
            if frame["mean_face_fake_probability"] is not None
            else np.nan
            for frame in frames
        ]

        plt.figure(figsize=(14, 7))

        plt.plot(
            timestamps,
            full_probabilities,
            marker="o",
            label="Full Frame Fake Score"
        )

        plt.plot(
            timestamps,
            face_probabilities,
            marker="s",
            label="Mean Face Fake Score"
        )

        plt.axhline(
            y=SUSPICIOUS_THRESHOLD * 100,
            linestyle="--",
            label="Suspicious Threshold"
        )

        plt.xlabel("Video Timestamp (seconds)")
        plt.ylabel("Model Fake Score (%)")

        plt.title(
            "Video Deepfake Detection - Temporal Analysis"
        )

        plt.ylim(0, 105)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        name = Path(
            report["summary"]["video"]
        ).stem

        graph_path = (
            REPORT_DIR / f"{name}_temporal_analysis.png"
        )

        plt.savefig(graph_path, dpi=200)

        print("Graph Saved:", graph_path)

        plt.show()

    def close(self):

        self.pipeline.close()


if __name__ == "__main__":

    video_paths = sorted(
        path for path in VIDEO_DIR.iterdir()
        if path.suffix.lower() in [
            ".mp4",
            ".mov",
            ".avi",
            ".mkv"
        ]
    )

    if not video_paths:
        raise FileNotFoundError("No video files found")

    detector = VideoDeepfakeDetector(FACE_MODEL_PATH)

    try:

        for video_path in video_paths:

            report = detector.analyze(
                video_path,
                SAMPLE_FPS
            )

            summary = report["summary"]

            print("\n" + "=" * 60)
            print("VIDEO DEEPFAKE ANALYSIS SUMMARY")
            print("=" * 60)

            for key, value in summary.items():

                print(f"{key}: {value}")

            detector.save_reports(report)

            assert summary["sampled_frames"] > 0

            assert 0 <= summary[
                "mean_fake_probability"
            ] <= 1

            print("\nVIDEO DEEPFAKE ANALYSIS TEST PASSED")

            detector.visualize(report)

    finally:

        detector.close()