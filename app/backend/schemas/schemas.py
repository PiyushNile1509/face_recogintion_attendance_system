from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List
from datetime import datetime, date


class UserCreate(BaseModel):
    employee_id: str = Field(..., min_length=1, max_length=50)
    full_name: str = Field(..., min_length=1, max_length=100)
    department: str = ""
    email: str = ""
    phone: str = ""


class UserUpdate(BaseModel):
    full_name: Optional[str] = None
    department: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    employee_id: str
    full_name: str
    department: str
    email: str
    phone: str
    image_folder: str
    embedding_file: str
    created_at: str


class AttendanceMark(BaseModel):
    employee_id: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    inference_time: float = 0.0
    camera_id: str = "default"


class AttendanceResponse(BaseModel):
    id: int
    employee_id: str
    date: str
    time: str
    status: str
    confidence: float
    inference_time: float
    camera_id: str


class RecognitionResult(BaseModel):
    employee_id: Optional[str] = None
    full_name: Optional[str] = None
    confidence: float = 0.0
    recognized: bool = False
    bbox: Optional[List[int]] = None


class RegisterRequest(BaseModel):
    user: UserCreate
    images: List[str] = []


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime: float
    database: str
    face_detector: str
    face_recognizer: str


class AnalyticsResponse(BaseModel):
    total_users: int
    total_attendance: int
    today_attendance: int
    attendance_percentage: float
    unknown_faces: int
    avg_confidence: float
    avg_inference_time: float


class SystemInfo(BaseModel):
    app_name: str
    version: str
    python_version: str
    opencv_version: str
    torch_version: str
    face_detector: str
    face_recognizer: str
    database_size: str
    total_users: int
    total_attendance: int
    embeddings_count: int


class AttendanceStats(BaseModel):
    date: str
    total: int
    present: int
    absent: int
    percentage: float


class DepartmentStats(BaseModel):
    department: str
    total: int
    present: int
    percentage: float


class ErrorResponse(BaseModel):
    detail: str
    error_code: Optional[str] = None
