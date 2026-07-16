import cv2
import numpy as np
from typing import List, Tuple, Optional
from abc import ABC, abstractmethod
from loguru import logger
from app.config.config import settings


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        pass

    @abstractmethod
    def get_name(self) -> str:
        pass


class RetinaFaceDetector(BaseDetector):
    def __init__(self):
        self.name = "RetinaFace"
        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            import insightface
            self._model = insightface.model_zoo.get_model("buffalo_l")
            self._model.prepare(ctx_id=-1)
            logger.info("RetinaFace model loaded (CPU mode)")
        except Exception as e:
            logger.warning(f"Failed to load RetinaFace via insightface: {e}")
            logger.info("Falling back to OpenCV DNN face detector")
            self._load_opencv_fallback()

    def _load_opencv_fallback(self):
        try:
            prototxt = "app/face_detection/deploy.prototxt"
            caffemodel = "app/face_detection/res10_300x300_ssd_iter_140000.caffemodel"
            self._model = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
            self._using_opencv = True
            logger.info("OpenCV DNN face detector loaded")
            return
        except Exception as e:
            logger.warning(f"OpenCV DNN fallback failed: {e}")
        self._load_haar_fallback()

    def _load_haar_fallback(self):
        try:
            from pathlib import Path
            cascade_path = str(Path(__file__).parent / "haarcascade_frontalface_default.xml")
            if not Path(cascade_path).exists():
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar_cascade = cv2.CascadeClassifier(cascade_path)
            if self._haar_cascade.empty():
                raise RuntimeError("Empty cascade classifier")
            self._using_haar = True
            self._model = self._haar_cascade
            logger.info("OpenCV Haar cascade face detector loaded")
        except Exception as e:
            logger.error(f"All face detectors failed: {e}")
            self._model = None

    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        faces = []
        if image is None or image.size == 0:
            return faces

        try:
            if hasattr(self, '_using_haar') and self._using_haar:
                return self._detect_haar(image)

            if hasattr(self, '_using_opencv') and self._using_opencv and self._model is not None:
                return self._detect_opencv(image)

            if self._model is not None:
                results = self._model.get(image)
                if len(results) > 0:
                    for result in results:
                        bbox = result.bbox.astype(int)
                        confidence = float(result.det_score)
                        faces.append((bbox[0], bbox[1], bbox[2], bbox[3], confidence))
            else:
                faces = self._detect_opencv(image)

        except Exception as e:
            logger.error(f"Face detection error: {e}")

        return faces

    def _detect_opencv(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        faces = []
        try:
            h, w = image.shape[:2]
            blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))
            self._model.setInput(blob)
            detections = self._model.forward()

            for i in range(detections.shape[2]):
                confidence = float(detections[0, 0, i, 2])
                if confidence > settings.confidence_threshold:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    x1, y1, x2, y2 = box.astype(int)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    faces.append((x1, y1, x2, y2, confidence))
        except Exception as e:
            logger.error(f"OpenCV detection error: {e}")

        return faces

    def _detect_haar(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        faces = []
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detections = self._haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )
            for x, y, w, h in detections:
                faces.append((x, y, x + w, y + h, 0.95))
        except Exception as e:
            logger.error(f"Haar detection error: {e}")
        return faces

    def get_name(self) -> str:
        return self.name


class YOLOv8FaceDetector(BaseDetector):
    def __init__(self):
        self.name = "YOLOv8 Face"
        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            self._model = YOLO("app/face_detection/yolov8n-face.pt")
            logger.info("YOLOv8 face model loaded")
        except Exception as e:
            logger.error(f"Failed to load YOLOv8 face model: {e}")
            logger.info("Falling back to RetinaFace")
            self._fallback = RetinaFaceDetector()

    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        if self._model is None:
            return self._fallback.detect(image)

        faces = []
        try:
            results = self._model(image, verbose=False)
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        confidence = float(box.conf[0])
                        faces.append((int(x1), int(y1), int(x2), int(y2), confidence))
        except Exception as e:
            logger.error(f"YOLOv8 detection error: {e}")

        return faces

    def get_name(self) -> str:
        return self.name


class FaceDetector:
    def __init__(self):
        self.detector = self._create_detector()
        logger.info(f"Face detector initialized: {self.detector.get_name()}")

    def _create_detector(self) -> BaseDetector:
        detector_type = settings.face_detector.lower()
        try:
            if detector_type == "yolov8":
                return YOLOv8FaceDetector()
            return RetinaFaceDetector()
        except Exception as e:
            logger.error(f"Failed to create {detector_type} detector: {e}")
            from app.face_detection.mock_detector import MockDetector
            return MockDetector()

    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        return self.detector.detect(image)

    def detect_single(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int, float]]:
        faces = self.detect(image)
        if len(faces) == 0:
            return None
        return max(faces, key=lambda x: x[4])

    def get_face_count(self, image: np.ndarray) -> int:
        return len(self.detect(image))


face_detector = FaceDetector()
