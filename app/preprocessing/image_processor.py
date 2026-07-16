import cv2
import numpy as np
from typing import Tuple, Optional
from loguru import logger
from app.config.config import settings


class ImageProcessor:
    def __init__(self):
        self.target_size = settings.image_size
        self._config = {
            "clahe": settings.enable_clahe,
            "hist_eq": settings.enable_hist_eq,
            "gaussian_blur": settings.enable_gaussian_blur,
            "median_blur": settings.enable_median_blur,
            "brightness": settings.enable_brightness_correction,
            "contrast": settings.enable_contrast_enhancement,
            "gamma": settings.enable_gamma_correction,
            "gamma_value": settings.gamma_value,
            "alignment": settings.enable_face_alignment,
        }

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Invalid image")

        processed = image.copy()

        if self._config["clahe"]:
            processed = self._apply_clahe(processed)

        if self._config["hist_eq"]:
            processed = self._apply_histogram_equalization(processed)

        if self._config["gaussian_blur"]:
            processed = self._apply_gaussian_blur(processed)

        if self._config["median_blur"]:
            processed = self._apply_median_blur(processed)

        if self._config["brightness"]:
            processed = self._apply_brightness_correction(processed)

        if self._config["contrast"]:
            processed = self._apply_contrast_enhancement(processed)

        if self._config["gamma"]:
            processed = self._apply_gamma_correction(processed, self._config["gamma_value"])

        processed = self._resize(processed)

        return processed

    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _apply_histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return cv2.equalizeHist(image)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y = cv2.equalizeHist(y)
        ycrcb = cv2.merge([y, cr, cb])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def _apply_gaussian_blur(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    def _apply_median_blur(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        return cv2.medianBlur(image, kernel_size)

    def _apply_brightness_correction(self, image: np.ndarray, beta: int = 30) -> np.ndarray:
        return cv2.convertScaleAbs(image, alpha=1.0, beta=beta)

    def _apply_contrast_enhancement(self, image: np.ndarray, alpha: float = 1.3) -> np.ndarray:
        return cv2.convertScaleAbs(image, alpha=alpha, beta=0)

    def _apply_gamma_correction(self, image: np.ndarray, gamma: float = 1.5) -> np.ndarray:
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype(np.uint8)
        return cv2.LUT(image, table)

    def _resize(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if max(h, w) > self.target_size:
            scale = self.target_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return image

    def detect_blur(self, image: np.ndarray, threshold: float = 100.0) -> Tuple[bool, float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        fm = cv2.Laplacian(gray, cv2.CV_64F).var()
        return fm < threshold, fm

    def detect_brightness(self, image: np.ndarray) -> Tuple[str, float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        if mean_brightness < 50:
            return "dark", mean_brightness
        elif mean_brightness > 200:
            return "bright", mean_brightness
        return "normal", mean_brightness

    def validate_face_quality(self, image: np.ndarray) -> Tuple[bool, str]:
        is_blurry, blur_score = self.detect_blur(image)
        if is_blurry:
            return False, f"Image is too blurry (score: {blur_score:.2f})"

        brightness_status, brightness = self.detect_brightness(image)
        if brightness_status != "normal":
            return False, f"Poor brightness: {brightness_status} ({brightness:.2f})"

        h, w = image.shape[:2]
        min_dim = min(h, w)
        if min_dim < 100:
            return False, f"Face too small ({min_dim}px), minimum 100px required"

        return True, "Good quality"

    def extract_face_region(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        return image[y1:y2, x1:x2]

    def draw_face_box(self, image: np.ndarray, bbox: Tuple[int, int, int, int], label: str, confidence: float, color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = f"{label} ({confidence:.2f})"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
        cv2.putText(image, text, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return image


processor = ImageProcessor()
