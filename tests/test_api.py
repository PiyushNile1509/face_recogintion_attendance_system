import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.backend.main import app as _app
from app.database.db_manager import DatabaseManager, db
from app.config.config import settings
from app.face_recognition.recognizer import face_recognizer


@pytest.fixture(autouse=True)
def clean_db():
    conn = db._get_connection()
    conn.execute("DELETE FROM attendance")
    conn.execute("DELETE FROM users")
    conn.execute("DELETE FROM unknown_faces")
    conn.commit()
    face_recognizer.embeddings_cache = {}
    yield


@pytest.fixture
def client():
    with TestClient(_app) as c:
        yield c


class TestAPI:
    _counter = 0

    def _emp_id(self):
        TestAPI._counter += 1
        return f"TEMP{TestAPI._counter:03d}"

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_system_info(self, client):
        response = client.get("/system-info")
        assert response.status_code == 200
        data = response.json()
        assert "app_name" in data
        assert "total_users" in data

    def test_register_user(self, client):
        emp_id = self._emp_id()
        payload = {
            "user": {
                "employee_id": emp_id,
                "full_name": "John Doe",
                "department": "Engineering",
                "email": "john@example.com",
                "phone": "1234567890",
            },
            "images": [],
        }
        response = client.post("/register", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "User registered successfully"

    def test_register_duplicate_user(self, client):
        emp_id = self._emp_id()
        payload = {
            "user": {"employee_id": emp_id, "full_name": "John Doe"},
            "images": [],
        }
        client.post("/register", json=payload)
        response = client.post("/register", json=payload)
        assert response.status_code == 400

    def test_get_users(self, client):
        e1, e2 = self._emp_id(), self._emp_id()
        client.post("/register", json={
            "user": {"employee_id": e1, "full_name": "Alice"},
            "images": [],
        })
        client.post("/register", json={
            "user": {"employee_id": e2, "full_name": "Bob"},
            "images": [],
        })
        response = client.get("/users")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2

    def test_get_user_by_id(self, client):
        emp_id = self._emp_id()
        client.post("/register", json={
            "user": {"employee_id": emp_id, "full_name": "Alice"},
            "images": [],
        })
        response = client.get(f"/users/{emp_id}")
        assert response.status_code == 200
        assert response.json()["full_name"] == "Alice"

    def test_get_user_not_found(self, client):
        response = client.get("/users/NONEXISTENT")
        assert response.status_code == 404

    def test_delete_user(self, client):
        emp_id = self._emp_id()
        client.post("/register", json={
            "user": {"employee_id": emp_id, "full_name": "Alice"},
            "images": [],
        })
        response = client.delete(f"/users/{emp_id}")
        assert response.status_code == 200
        response = client.get(f"/users/{emp_id}")
        assert response.status_code == 404

    def test_mark_attendance(self, client):
        emp_id = self._emp_id()
        client.post("/register", json={
            "user": {"employee_id": emp_id, "full_name": "Alice"},
            "images": [],
        })
        response = client.post("/attendance", json={
            "employee_id": emp_id,
            "confidence": 0.95,
            "inference_time": 0.1,
            "camera_id": "cam1",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_duplicate_attendance(self, client):
        emp_id = self._emp_id()
        client.post("/register", json={
            "user": {"employee_id": emp_id, "full_name": "Alice"},
            "images": [],
        })
        payload = {"employee_id": emp_id, "confidence": 0.95}
        client.post("/attendance", json=payload)
        response = client.post("/attendance", json=payload)
        assert response.status_code == 200
        assert response.json()["success"] is False

    def test_get_attendance(self, client):
        emp_id = self._emp_id()
        client.post("/register", json={
            "user": {"employee_id": emp_id, "full_name": "Alice"},
            "images": [],
        })
        client.post("/attendance", json={
            "employee_id": emp_id, "confidence": 0.95,
        })
        response = client.get("/attendance")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1

    def test_get_analytics(self, client):
        response = client.get("/analytics")
        assert response.status_code == 200
        data = response.json()
        assert "total_users" in data
        assert "today_attendance" in data

    def test_analytics_daily(self, client):
        response = client.get("/analytics/daily")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "present" in data

    def test_recognize_no_face(self, client):
        import cv2
        import numpy as np
        blank = np.zeros((100, 100, 3), dtype=np.uint8)
        _, buffer = cv2.imencode(".jpg", blank)
        response = client.post("/recognize", files={"file": ("test.jpg", buffer.tobytes(), "image/jpeg")})
        assert response.status_code == 200
        data = response.json()
        assert data["recognized"] is False
