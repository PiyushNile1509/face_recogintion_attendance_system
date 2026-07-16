import time
import sys
import os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from typing import List, Optional
import numpy as np
import cv2
from datetime import date, datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config.config import settings
from app.config.logging_config import setup_logging
from app.database.db_manager import db
from app.database.models import User, Attendance, UnknownFace
from app.backend.schemas.schemas import (
    UserCreate, UserUpdate, UserResponse, AttendanceMark, AttendanceResponse,
    RecognitionResult, RegisterRequest, HealthResponse, AnalyticsResponse,
    SystemInfo, AttendanceStats, DepartmentStats, ErrorResponse,
)
from app.face_detection.detector import face_detector
from app.face_recognition.recognizer import face_recognizer
from app.preprocessing.image_processor import processor
from loguru import logger

start_time = time.time()

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Smart Attendance System backend...")
    _ = db.get_all_users()
    face_recognizer.refresh_cache()
    logger.info(f"Backend ready. {len(face_recognizer.embeddings_cache)} embeddings loaded.")
    yield
    logger.info("Shutting down backend...")
    db.close()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        uptime=round(time.time() - start_time, 2),
        database="connected",
        face_detector=face_detector.detector.get_name(),
        face_recognizer=face_recognizer.recognizer.get_name(),
    )


@app.get("/system-info", response_model=SystemInfo)
async def system_info():
    db_size = os.path.getsize(settings.db_path) if os.path.exists(settings.db_path) else 0
    db_size_str = f"{db_size / 1024:.1f} KB" if db_size < 1024 * 1024 else f"{db_size / (1024*1024):.1f} MB"

    torch_version = "N/A"
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        pass

    return SystemInfo(
        app_name=settings.app_name,
        version=settings.app_version,
        python_version=sys.version,
        opencv_version=cv2.__version__,
        torch_version=torch_version,
        face_detector=face_detector.detector.get_name(),
        face_recognizer=face_recognizer.recognizer.get_name(),
        database_size=db_size_str,
        total_users=db.get_user_count(),
        total_attendance=db.get_attendance_count(),
        embeddings_count=len(face_recognizer.embeddings_cache),
    )


# ---- User Management ----

@app.post("/register")
async def register_user(data: RegisterRequest):
    user_data = data.user
    existing = db.get_user_by_employee_id(user_data.employee_id)
    if existing:
        raise HTTPException(status_code=400, detail="Employee ID already exists")

    user = User(
        employee_id=user_data.employee_id,
        full_name=user_data.full_name,
        department=user_data.department,
        email=user_data.email,
        phone=user_data.phone,
    )

    if data.images:
        image_dir = os.path.join(settings.upload_path, user_data.employee_id)
        Path(image_dir).mkdir(parents=True, exist_ok=True)

        embeddings = []
        for i, img_b64 in enumerate(data.images):
            import base64
            img_bytes = base64.b64decode(img_b64)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is not None:
                img_path = os.path.join(image_dir, f"sample_{i}.jpg")
                cv2.imwrite(img_path, img)

                processed = processor.preprocess(img)
                embedding = face_recognizer.get_embedding(processed)
                embeddings.append(embedding)

        if embeddings:
            avg_embedding = np.mean(embeddings, axis=0)
            norm = np.linalg.norm(avg_embedding)
            if norm > 0:
                avg_embedding = avg_embedding / norm
            emb_path = face_recognizer.save_embedding(user_data.employee_id, avg_embedding)
            user.image_folder = image_dir
            user.embedding_file = emb_path

    user_id = db.add_user(user)
    if user_id is None:
        raise HTTPException(status_code=400, detail="Failed to register user")

    face_recognizer.refresh_cache()

    return {"message": "User registered successfully", "user_id": user_id}


@app.post("/register/with-images")
async def register_with_images(
    employee_id: str = Query(...),
    full_name: str = Query(...),
    department: str = Query(""),
    email: str = Query(""),
    phone: str = Query(""),
    files: List[UploadFile] = File(...),
):
    existing = db.get_user_by_employee_id(employee_id)
    if existing:
        raise HTTPException(status_code=400, detail="Employee ID already exists")

    user = User(
        employee_id=employee_id,
        full_name=full_name,
        department=department,
        email=email,
        phone=phone,
    )

    image_dir = os.path.join(settings.upload_path, employee_id)
    Path(image_dir).mkdir(parents=True, exist_ok=True)

    embeddings = []
    for i, file in enumerate(files):
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is not None:
            img_path = os.path.join(image_dir, f"sample_{i}.jpg")
            cv2.imwrite(img_path, img)
            processed = processor.preprocess(img)
            embedding = face_recognizer.get_embedding(processed)
            embeddings.append(embedding)

    if embeddings:
        avg_embedding = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(avg_embedding)
        if norm > 0:
            avg_embedding = avg_embedding / norm
        emb_path = face_recognizer.save_embedding(employee_id, avg_embedding)
        user.image_folder = image_dir
        user.embedding_file = emb_path

    user_id = db.add_user(user)
    face_recognizer.refresh_cache()

    return {"message": "User registered successfully", "user_id": user_id}


@app.get("/users", response_model=List[UserResponse])
async def get_users():
    users = db.get_all_users()
    return [UserResponse(**u.to_dict()) for u in users]


@app.get("/users/{employee_id}", response_model=UserResponse)
async def get_user(employee_id: str):
    user = db.get_user_by_employee_id(employee_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return UserResponse(**user.to_dict())


@app.put("/users/{employee_id}")
async def update_user(employee_id: str, data: UserUpdate):
    user = db.get_user_by_employee_id(employee_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if data.full_name is not None:
        user.full_name = data.full_name
    if data.department is not None:
        user.department = data.department
    if data.email is not None:
        user.email = data.email
    if data.phone is not None:
        user.phone = data.phone

    db.update_user(user)
    return {"message": "User updated successfully"}


@app.delete("/users/{employee_id}")
async def delete_user(employee_id: str):
    user = db.get_user_by_employee_id(employee_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    face_recognizer.delete_embedding(employee_id)

    import shutil
    if user.image_folder and os.path.exists(user.image_folder):
        shutil.rmtree(user.image_folder, ignore_errors=True)

    db.delete_user(employee_id)
    face_recognizer.refresh_cache()
    return {"message": "User deleted successfully"}


# ---- Recognition ----

@app.post("/recognize", response_model=RecognitionResult)
async def recognize_face(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    processed = processor.preprocess(img)
    faces = face_detector.detect(processed)
    if not faces:
        return RecognitionResult(recognized=False)

    x1, y1, x2, y2, det_conf = max(faces, key=lambda f: f[4])
    face_region = processed[y1:y2, x1:x2]

    if face_region.size == 0:
        return RecognitionResult(recognized=False)

    try:
        embedding = face_recognizer.get_embedding(processed)
    except ValueError:
        return RecognitionResult(recognized=False)

    emp_id, confidence, recognized = face_recognizer.recognize(embedding)

    result = RecognitionResult(
        employee_id=emp_id,
        confidence=confidence,
        recognized=recognized,
        bbox=[int(x1), int(y1), int(x2), int(y2)],
    )

    if recognized and emp_id:
        user = db.get_user_by_employee_id(emp_id)
        if user:
            result.full_name = user.full_name

    return result


# ---- Attendance ----

@app.post("/attendance")
async def mark_attendance(data: AttendanceMark):
    user = db.get_user_by_employee_id(data.employee_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")

    attendance = Attendance(
        employee_id=data.employee_id,
        date=today,
        time=now,
        status="present",
        confidence=data.confidence,
        inference_time=data.inference_time,
        camera_id=data.camera_id,
    )

    success, message = db.mark_attendance(attendance)

    return {
        "success": success,
        "message": message,
        "attendance": attendance.to_dict() if success else None,
    }


@app.get("/attendance", response_model=List[AttendanceResponse])
async def get_attendance(
    limit: int = Query(100, ge=1, le=10000),
    offset: int = Query(0, ge=0),
    date_filter: Optional[str] = Query(None),
    employee_id: Optional[str] = Query(None),
):
    if date_filter:
        records = db.get_attendance_by_date(date_filter)
    elif employee_id:
        records = db.get_attendance_by_employee(employee_id)
    else:
        records = db.get_all_attendance(limit=limit, offset=offset)
    return [AttendanceResponse(**r.to_dict()) for r in records]


@app.get("/attendance/today", response_model=List[AttendanceResponse])
async def get_today_attendance():
    records = db.get_today_attendance()
    return [AttendanceResponse(**r.to_dict()) for r in records]


@app.delete("/attendance/{attendance_id}")
async def delete_attendance(attendance_id: int):
    success = db.delete_attendance(attendance_id)
    if not success:
        raise HTTPException(status_code=404, detail="Attendance record not found")
    return {"message": "Attendance record deleted"}


# ---- Image/Video Upload ----

@app.post("/upload/image")
async def upload_image(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    processed = processor.preprocess(img)
    faces = face_detector.detect(processed)
    results = []

    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")

    for x1, y1, x2, y2, det_conf in faces:
        if det_conf < settings.confidence_threshold:
            continue

        face_region = processed[y1:y2, x1:x2]
        if face_region.size == 0:
            continue

        try:
            embedding = face_recognizer.get_embedding(processed)
        except ValueError:
            continue

        emp_id, confidence, recognized = face_recognizer.recognize(embedding)
        full_name = None

        if recognized and emp_id:
            user = db.get_user_by_employee_id(emp_id)
            if user:
                full_name = user.full_name
                attendance = Attendance(
                    employee_id=emp_id,
                    date=today,
                    time=now,
                    confidence=confidence,
                )
                db.mark_attendance(attendance)

            face_region_img = processor.draw_face_box(
                img.copy(), (x1, y1, x2, y2),
                full_name or "Unknown",
                confidence,
                (0, 255, 0) if recognized else (0, 0, 255),
            )
        else:
            unknown = UnknownFace(
                image_path="",
                confidence=confidence,
            )
            db.add_unknown_face(unknown)
            face_region_img = processor.draw_face_box(
                img.copy(), (x1, y1, x2, y2),
                "Unknown",
                confidence,
                (0, 0, 255),
            )

        results.append({
            "employee_id": emp_id,
            "full_name": full_name,
            "confidence": confidence,
            "recognized": recognized,
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
        })

    output_path = os.path.join(settings.upload_path, f"result_{int(time.time())}.jpg")
    cv2.imwrite(output_path, img)

    return {
        "faces_detected": len(faces),
        "recognized": len([r for r in results if r["recognized"]]),
        "unknown": len([r for r in results if not r["recognized"]]),
        "results": results,
        "output_image": output_path,
    }


# ---- Analytics ----

@app.get("/analytics", response_model=AnalyticsResponse)
async def get_analytics():
    today = date.today().isoformat()
    total_users = db.get_user_count()
    today_attendance = db.get_attendance_count(today)
    total_attendance = db.get_attendance_count()
    unknown_faces = db.get_unknown_face_count()

    stats = db.get_daily_stats(today)

    attendance_records = db.get_all_attendance(limit=1000)
    if attendance_records:
        avg_confidence = sum(r.confidence for r in attendance_records) / len(attendance_records)
        avg_inference = sum(r.inference_time for r in attendance_records) / len(attendance_records)
    else:
        avg_confidence = 0.0
        avg_inference = 0.0

    return AnalyticsResponse(
        total_users=total_users,
        total_attendance=total_attendance,
        today_attendance=today_attendance,
        attendance_percentage=stats["percentage"],
        unknown_faces=unknown_faces,
        avg_confidence=round(avg_confidence, 3),
        avg_inference_time=round(avg_inference, 3),
    )


@app.get("/analytics/daily")
async def get_daily_analytics(date_str: Optional[str] = None):
    if date_str is None:
        date_str = date.today().isoformat()
    return db.get_daily_stats(date_str)


@app.get("/analytics/department")
async def get_department_analytics(date_str: Optional[str] = None):
    if date_str is None:
        date_str = date.today().isoformat()
    return db.get_department_attendance(date_str)


@app.get("/analytics/timeline")
async def get_timeline(days: int = Query(30, ge=1, le=365)):
    return db.get_attendance_timeline(days)


@app.get("/analytics/summary")
async def get_summary(start_date: str, end_date: str):
    return db.get_attendance_summary(start_date, end_date)


# ---- Unknown Faces ----

@app.get("/unknown-faces")
async def get_unknown_faces(limit: int = Query(50, ge=1, le=500)):
    return [f.to_dict() for f in db.get_unknown_faces(limit)]


@app.get("/health/camera")
async def camera_health():
    try:
        cap = cv2.VideoCapture(settings.camera_index)
        if not cap.isOpened():
            return {"status": "unavailable", "message": "Camera not found"}
        ret, frame = cap.read()
        cap.release()
        if ret:
            return {"status": "available", "message": "Camera working"}
        return {"status": "error", "message": "Camera failed to capture frame"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
