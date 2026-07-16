from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class User:
    id: Optional[int] = None
    employee_id: str = ""
    full_name: str = ""
    department: str = ""
    email: str = ""
    phone: str = ""
    image_folder: str = ""
    embedding_file: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "employee_id": self.employee_id,
            "full_name": self.full_name,
            "department": self.department,
            "email": self.email,
            "phone": self.phone,
            "image_folder": self.image_folder,
            "embedding_file": self.embedding_file,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "User":
        return cls(
            id=data.get("id"),
            employee_id=data.get("employee_id", ""),
            full_name=data.get("full_name", ""),
            department=data.get("department", ""),
            email=data.get("email", ""),
            phone=data.get("phone", ""),
            image_folder=data.get("image_folder", ""),
            embedding_file=data.get("embedding_file", ""),
            created_at=data.get("created_at", datetime.now().isoformat()),
        )


@dataclass
class Attendance:
    id: Optional[int] = None
    employee_id: str = ""
    date: str = ""
    time: str = ""
    status: str = "present"
    confidence: float = 0.0
    inference_time: float = 0.0
    camera_id: str = "default"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "employee_id": self.employee_id,
            "date": self.date,
            "time": self.time,
            "status": self.status,
            "confidence": self.confidence,
            "inference_time": self.inference_time,
            "camera_id": self.camera_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Attendance":
        return cls(
            id=data.get("id"),
            employee_id=data.get("employee_id", ""),
            date=data.get("date", ""),
            time=data.get("time", ""),
            status=data.get("status", "present"),
            confidence=data.get("confidence", 0.0),
            inference_time=data.get("inference_time", 0.0),
            camera_id=data.get("camera_id", "default"),
        )


@dataclass
class UnknownFace:
    id: Optional[int] = None
    image_path: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "image_path": self.image_path,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "UnknownFace":
        return cls(
            id=data.get("id"),
            image_path=data.get("image_path", ""),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
            confidence=data.get("confidence", 0.0),
        )
