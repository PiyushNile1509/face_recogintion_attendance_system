import os
import pickle
import numpy as np
from typing import List, Tuple, Optional, Dict
from pathlib import Path
from abc import ABC, abstractmethod
from loguru import logger
from app.config.config import settings
from app.database.models import User


class BaseRecognizer(ABC):
    @abstractmethod
    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def get_name(self) -> str:
        pass


class InsightFaceRecognizer(BaseRecognizer):
    def __init__(self):
        self.name = "InsightFace"
        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            import insightface
            from insightface.app import FaceAnalysis
            self._app = FaceAnalysis(name="buffalo_l", root=str(Path.home() / ".insightface"))
            self._app.prepare(ctx_id=-1, det_thresh=0.5)
            logger.info("InsightFace recognition model loaded (CPU mode)")
        except Exception as e:
            logger.error(f"Failed to load InsightFace: {e}")
            raise

    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        if face_image is None or face_image.size == 0:
            raise ValueError("Invalid face image")

        faces = self._app.get(face_image)
        if len(faces) == 0:
            raise ValueError("No face detected in image")

        return faces[0].normed_embedding

    def get_name(self) -> str:
        return self.name


class FaceNetRecognizer(BaseRecognizer):
    def __init__(self):
        self.name = "FaceNet"
        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            import torch
            import torch.nn as nn
            from facenet_pytorch import InceptionResnetV1
            self._model = InceptionResnetV1(pretrained="vggface2").eval()
            logger.info("FaceNet model loaded")
        except Exception as e:
            logger.error(f"Failed to load FaceNet: {e}")
            raise

    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        if face_image is None or face_image.size == 0:
            raise ValueError("Invalid face image")

        import torch
        import cv2
        from facenet_pytorch import fixed_image_standardization

        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (160, 160))
        face_tensor = torch.tensor(face_resized).permute(2, 0, 1).float()
        face_tensor = fixed_image_standardization(face_tensor).unsqueeze(0)

        with torch.no_grad():
            embedding = self._model(face_tensor).numpy().flatten()

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def get_name(self) -> str:
        return self.name


class FaceRecognizer:
    def __init__(self):
        self.recognizer = self._create_recognizer()
        self.embeddings_cache: Dict[str, np.ndarray] = {}
        self.threshold = settings.recognition_threshold
        logger.info(f"Face recognizer initialized: {self.recognizer.get_name()}")

    def _create_recognizer(self) -> BaseRecognizer:
        recognizer_type = settings.face_recognizer.lower()
        try:
            if recognizer_type == "facenet":
                return FaceNetRecognizer()
            return InsightFaceRecognizer()
        except (ImportError, Exception) as e:
            logger.warning(f"Failed to create {recognizer_type} recognizer: {e}")
            from app.face_recognition.mock_recognizer import MockRecognizer
            return MockRecognizer()

    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        return self.recognizer.get_embedding(face_image)

    def load_embeddings(self, users: List[User]) -> Dict[str, np.ndarray]:
        self.embeddings_cache = {}
        for user in users:
            emb_path = user.embedding_file
            if emb_path and os.path.exists(emb_path):
                try:
                    embedding = np.load(emb_path)
                    self.embeddings_cache[user.employee_id] = embedding
                except Exception as e:
                    logger.error(f"Failed to load embedding for {user.employee_id}: {e}")
            else:
                logger.warning(f"Embedding file not found for {user.employee_id}: {emb_path}")

        logger.info(f"Loaded {len(self.embeddings_cache)} embeddings")
        return self.embeddings_cache

    def save_embedding(self, employee_id: str, embedding: np.ndarray) -> str:
        emb_path = os.path.join(settings.embeddings_path, f"{employee_id}.npy")
        np.save(emb_path, embedding)
        self.embeddings_cache[employee_id] = embedding
        logger.info(f"Embedding saved for {employee_id}")
        return emb_path

    def delete_embedding(self, employee_id: str) -> bool:
        emb_path = os.path.join(settings.embeddings_path, f"{employee_id}.npy")
        if os.path.exists(emb_path):
            os.remove(emb_path)
        self.embeddings_cache.pop(employee_id, None)
        return True

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        dot = np.dot(emb1, emb2)
        norm = np.linalg.norm(emb1) * np.linalg.norm(emb2)
        if norm == 0:
            return 0.0
        return float(dot / norm)

    def match(self, embedding: np.ndarray, top_k: int = 1) -> List[Tuple[str, float]]:
        matches = []
        for employee_id, stored_emb in self.embeddings_cache.items():
            similarity = self.cosine_similarity(embedding, stored_emb)
            matches.append((employee_id, similarity))

        matches.sort(key=lambda x: x[1], reverse=True)

        results = []
        for emp_id, sim in matches[:top_k]:
            if sim >= self.threshold:
                results.append((emp_id, sim))

        return results

    def recognize(self, embedding: np.ndarray) -> Tuple[Optional[str], float, bool]:
        matches = self.match(embedding, top_k=1)
        if matches:
            emp_id, confidence = matches[0]
            return emp_id, confidence, True
        return None, 0.0, False

    def refresh_cache(self):
        from app.database.db_manager import db
        users = db.get_all_users()
        self.load_embeddings(users)


face_recognizer = FaceRecognizer()
