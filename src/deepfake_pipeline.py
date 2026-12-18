import cv2
import time
import numpy as np

from pathlib import Path
from PIL import Image
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MPImage
from mediapipe import ImageFormat

from inference_engine import DeepfakeDetector


BASE_DIR = Path(__file__).resolve().parents[1]


class DeepfakePipeline:

    def __init__(
        self,
        face_model_path,
        min_detection_confidence=0.5,
        face_margin=0.20
    ):

        self.detector = DeepfakeDetector()
        self.face_margin = face_margin

        options = vision.FaceDetectorOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(face_model_path)
            ),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence
        )

        self.face_detector = (
            vision.FaceDetector.create_from_options(options)
        )

    def detect_faces(self, image):

        image = np.ascontiguousarray(image)

        mp_image = MPImage(
            image_format=ImageFormat.SRGB,
            data=image
        )

        result = self.face_detector.detect(mp_image)

        height, width = image.shape[:2]

        faces = []

        for detection in result.detections:

            box = detection.bounding_box

            margin_x = int(box.width * self.face_margin)
            margin_y = int(box.height * self.face_margin)

            x1 = max(0, box.origin_x - margin_x)
            y1 = max(0, box.origin_y - margin_y)

            x2 = min(
                width,
                box.origin_x + box.width + margin_x
            )

            y2 = min(
                height,
                box.origin_y + box.height + margin_y
            )

            face = image[y1:y2, x1:x2]

            if face.size == 0:
                continue

            faces.append({
                "bounding_box": [x1, y1, x2, y2],
                "detection_confidence": float(
                    detection.categories[0].score
                ),
                "image": face
            })

        return faces

    def analyze(self, image):

        start = time.perf_counter()

        if isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))

        image = np.ascontiguousarray(image)

        full_result = self.detector.predict(image)

        detected_faces = self.detect_faces(image)

        face_results = []

        for index, face in enumerate(detected_faces):

            prediction = self.detector.predict(
                face["image"]
            )

            agreement = (
                prediction["prediction"] ==
                full_result["prediction"]
            )

            face_results.append({
                "face_id": index + 1,
                "bounding_box": face["bounding_box"],
                "detection_confidence": face[
                    "detection_confidence"
                ],
                "classification": prediction,
                "agreement": agreement
            })

        if not face_results:
            assessment = "FACE_UNAVAILABLE"

        elif all(
            face["agreement"]
            for face in face_results
        ):
            assessment = "CONSISTENT"

        else:
            assessment = "INCONCLUSIVE"

        processing_time = (
            time.perf_counter() - start
        ) * 1000

        return {
            "full_image": full_result,
            "faces_detected": len(face_results),
            "faces": face_results,
            "assessment": assessment,
            "processing_ms": processing_time
        }

    def analyze_image(self, image_path):

        with Image.open(image_path) as image:
            return self.analyze(image)

    def analyze_frame(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        return self.analyze(rgb)

    def close(self):

        self.face_detector.close()
        