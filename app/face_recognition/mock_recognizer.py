import numpy as np
from typing import List, Tuple, Optional
from loguru import logger
from app.face_recognition.recognizer import BaseRecognizer


class MockRecognizer(BaseRecognizer):
    def __init__(self):
        self.name = "MockRecognizer"
        self.embedding_size = 512
        logger.warning("MockRecognizer initialized. Install insightface for actual face recognition.")

    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        if face_image is None or face_image.size == 0:
            raise ValueError("Invalid face image")

        rng = np.random.RandomState(42)
        embedding = rng.randn(self.embedding_size).astype(np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def get_name(self) -> str:
        return self.name
