import pytest
import os
import tempfile
from app.database.db_manager import DatabaseManager
from app.database.models import User, Attendance, UnknownFace


@pytest.fixture
def db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    old_path = None
    try:
        from app.config.config import settings
        old_path = settings.database_path
        settings.database_path = db_path

        DatabaseManager._instance = None
        db = DatabaseManager()

        yield db
    finally:
        if old_path:
            from app.config.config import settings
            settings.database_path = old_path
        if os.path.exists(db_path):
            os.unlink(db_path)


class TestDatabase:
    def test_add_user(self, db):
        user = User(employee_id="EMP001", full_name="John Doe", department="Engineering")
        user_id = db.add_user(user)
        assert user_id is not None

        fetched = db.get_user_by_employee_id("EMP001")
        assert fetched is not None
        assert fetched.full_name == "John Doe"
        assert fetched.department == "Engineering"

    def test_duplicate_employee_id(self, db):
        user1 = User(employee_id="EMP001", full_name="John Doe")
        db.add_user(user1)
        user2 = User(employee_id="EMP001", full_name="Jane Doe")
        result = db.add_user(user2)
        assert result is None

    def test_get_all_users(self, db):
        db.add_user(User(employee_id="EMP001", full_name="Alice"))
        db.add_user(User(employee_id="EMP002", full_name="Bob"))
        users = db.get_all_users()
        assert len(users) == 2

    def test_delete_user(self, db):
        db.add_user(User(employee_id="EMP001", full_name="Alice"))
        result = db.delete_user("EMP001")
        assert result is True
        assert db.get_user_by_employee_id("EMP001") is None

    def test_mark_attendance(self, db):
        db.add_user(User(employee_id="EMP001", full_name="Alice"))
        attendance = Attendance(employee_id="EMP001", date="2024-01-15", time="09:00:00")
        success, msg = db.mark_attendance(attendance)
        assert success is True

        records = db.get_attendance_by_date("2024-01-15")
        assert len(records) == 1

    def test_duplicate_attendance(self, db):
        db.add_user(User(employee_id="EMP001", full_name="Alice"))
        a1 = Attendance(employee_id="EMP001", date="2024-01-15", time="09:00:00")
        a2 = Attendance(employee_id="EMP001", date="2024-01-15", time="10:00:00")
        db.mark_attendance(a1)
        success, msg = db.mark_attendance(a2)
        assert success is False
        assert "already" in msg

    def test_has_attendance_today(self, db):
        from datetime import date
        db.add_user(User(employee_id="EMP001", full_name="Alice"))
        today = date.today().isoformat()
        assert db.has_attendance_today("EMP001") is False
        attendance = Attendance(employee_id="EMP001", date=today, time="09:00:00")
        db.mark_attendance(attendance)
        assert db.has_attendance_today("EMP001") is True

    def test_unknown_faces(self, db):
        uf = UnknownFace(image_path="/tmp/test.jpg", confidence=0.75)
        uf_id = db.add_unknown_face(uf)
        assert uf_id is not None

        faces = db.get_unknown_faces()
        assert len(faces) == 1
        assert faces[0].confidence == 0.75

    def test_daily_stats(self, db):
        from datetime import date
        today = date.today().isoformat()
        db.add_user(User(employee_id="EMP001", full_name="Alice"))
        db.add_user(User(employee_id="EMP002", full_name="Bob"))
        a1 = Attendance(employee_id="EMP001", date=today, time="09:00:00")
        db.mark_attendance(a1)
        stats = db.get_daily_stats(today)
        assert stats["total"] == 2
        assert stats["present"] == 1
        assert stats["absent"] == 1
