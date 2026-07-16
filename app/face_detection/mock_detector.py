import numpy as np
from typing import List, Tuple
from loguru import logger
from app.face_detection.detector import BaseDetector


class MockDetector(BaseDetector):
    def __init__(self):
        self.name = "MockDetector"
        logger.warning("MockDetector initialized. Install insightface/opencv-contrib for actual detection.")

    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        return []

    def get_name(self) -> str:
        return self.name
