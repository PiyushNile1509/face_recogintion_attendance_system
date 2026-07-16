import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    app_name: str = "Smart Attendance System"
    app_version: str = "1.0.0"
    debug: bool = True
    secret_key: str = "default-secret-key-change-in-production"

    database_path: str = "data/attendance.db"

    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    recognition_threshold: float = 0.6
    confidence_threshold: float = 0.7
    face_detector: str = "retinaface"
    face_recognizer: str = "insightface"
    embedding_size: int = 512
    max_face_samples: int = 10

    image_size: int = 640
    enable_clahe: bool = True
    enable_hist_eq: bool = False
    enable_gaussian_blur: bool = False
    enable_median_blur: bool = False
    enable_brightness_correction: bool = True
    enable_contrast_enhancement: bool = True
    enable_gamma_correction: bool = False
    gamma_value: float = 1.0
    enable_face_alignment: bool = True

    duplicate_prevention: bool = True
    mark_once_per_day: bool = True
    auto_mark_attendance: bool = True
    require_confirmation: bool = False

    log_level: str = "INFO"
    log_file: str = "logs/app.log"
    log_retention: str = "30 days"
    log_rotation: str = "10 MB"

    embeddings_dir: str = "data/embeddings"
    unknown_faces_dir: str = "data/unknown_faces"
    reports_dir: str = "data/reports"
    upload_dir: str = "data/uploads"

    @property
    def base_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent.parent

    @property
    def db_path(self) -> str:
        return str(self.base_dir / self.database_path)

    @property
    def embeddings_path(self) -> str:
        path = self.base_dir / self.embeddings_dir
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    @property
    def unknown_faces_path(self) -> str:
        path = self.base_dir / self.unknown_faces_dir
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    @property
    def reports_path(self) -> str:
        path = self.base_dir / self.reports_dir
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    @property
    def upload_path(self) -> str:
        path = self.base_dir / self.upload_dir
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    @property
    def logs_path(self) -> str:
        path = self.base_dir / Path(self.log_file).parent
        path.mkdir(parents=True, exist_ok=True)
        return str(self.base_dir / self.log_file)


settings = Settings()
