import sqlite3
import threading
from datetime import datetime, date
from typing import List, Optional, Tuple
from pathlib import Path

from loguru import logger
from app.config.config import settings
from app.database.models import User, Attendance, UnknownFace


class DatabaseManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.db_path = settings.db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._create_tables()

    def _get_connection(self) -> sqlite3.Connection:
        if not hasattr(self._local, "connection") or self._local.connection is None:
            self._local.connection = sqlite3.connect(self.db_path)
            self._local.connection.row_factory = sqlite3.Row
            self._local.connection.execute("PRAGMA journal_mode=WAL")
            self._local.connection.execute("PRAGMA foreign_keys=ON")
        return self._local.connection

    def _create_tables(self):
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                department TEXT DEFAULT '',
                email TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                image_folder TEXT DEFAULT '',
                embedding_file TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                status TEXT DEFAULT 'present',
                confidence REAL DEFAULT 0.0,
                inference_time REAL DEFAULT 0.0,
                camera_id TEXT DEFAULT 'default',
                UNIQUE(employee_id, date)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS unknown_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                timestamp TEXT DEFAULT (datetime('now')),
                confidence REAL DEFAULT 0.0
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_attendance_employee ON attendance(employee_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_users_employee ON users(employee_id)
        """)

        conn.commit()
        logger.info("Database tables created successfully")

    # ---- User Operations ----

    def add_user(self, user: User) -> Optional[int]:
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (employee_id, full_name, department, email, phone, image_folder, embedding_file)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (user.employee_id, user.full_name, user.department, user.email, user.phone, user.image_folder, user.embedding_file))
            conn.commit()
            logger.info(f"User added: {user.full_name} (ID: {user.employee_id})")
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            logger.warning(f"Duplicate employee_id: {user.employee_id}")
            return None

    def get_user_by_employee_id(self, employee_id: str) -> Optional[User]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE employee_id = ?", (employee_id,))
        row = cursor.fetchone()
        return User.from_dict(dict(row)) if row else None

    def get_user_by_id(self, user_id: int) -> Optional[User]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        return User.from_dict(dict(row)) if row else None

    def get_all_users(self) -> List[User]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users ORDER BY full_name")
        return [User.from_dict(dict(row)) for row in cursor.fetchall()]

    def update_user(self, user: User) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE users SET full_name=?, department=?, email=?, phone=?, image_folder=?, embedding_file=?
            WHERE employee_id=?
        """, (user.full_name, user.department, user.email, user.phone, user.image_folder, user.embedding_file, user.employee_id))
        conn.commit()
        return cursor.rowcount > 0

    def delete_user(self, employee_id: str) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM users WHERE employee_id = ?", (employee_id,))
        conn.commit()
        return cursor.rowcount > 0

    def get_user_count(self) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM users")
        return cursor.fetchone()[0]

    def get_departments(self) -> List[str]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT department FROM users WHERE department != '' ORDER BY department")
        return [row[0] for row in cursor.fetchall()]

    # ---- Attendance Operations ----

    def mark_attendance(self, attendance: Attendance) -> Tuple[bool, str]:
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO attendance (employee_id, date, time, status, confidence, inference_time, camera_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (attendance.employee_id, attendance.date, attendance.time, attendance.status, attendance.confidence, attendance.inference_time, attendance.camera_id))
            conn.commit()
            logger.info(f"Attendance marked: {attendance.employee_id} on {attendance.date}")
            return True, "Attendance marked successfully"
        except sqlite3.IntegrityError:
            logger.info(f"Duplicate attendance: {attendance.employee_id} on {attendance.date}")
            return False, "Attendance already marked for today"

    def get_attendance_by_date(self, date_str: str) -> List[Attendance]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM attendance WHERE date = ? ORDER BY time", (date_str,))
        return [Attendance.from_dict(dict(row)) for row in cursor.fetchall()]

    def get_attendance_by_employee(self, employee_id: str) -> List[Attendance]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM attendance WHERE employee_id = ? ORDER BY date DESC, time DESC", (employee_id,))
        return [Attendance.from_dict(dict(row)) for row in cursor.fetchall()]

    def get_all_attendance(self, limit: int = 1000, offset: int = 0) -> List[Attendance]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM attendance ORDER BY date DESC, time DESC LIMIT ? OFFSET ?", (limit, offset))
        return [Attendance.from_dict(dict(row)) for row in cursor.fetchall()]

    def get_today_attendance(self) -> List[Attendance]:
        today = date.today().isoformat()
        return self.get_attendance_by_date(today)

    def has_attendance_today(self, employee_id: str) -> bool:
        today = date.today().isoformat()
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM attendance WHERE employee_id = ? AND date = ?", (employee_id, today))
        return cursor.fetchone()[0] > 0

    def get_attendance_count(self, date_str: Optional[str] = None) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        if date_str:
            cursor.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (date_str,))
        else:
            cursor.execute("SELECT COUNT(*) FROM attendance")
        return cursor.fetchone()[0]

    def delete_attendance(self, attendance_id: int) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM attendance WHERE id = ?", (attendance_id,))
        conn.commit()
        return cursor.rowcount > 0

    def get_attendance_summary(self, start_date: str, end_date: str) -> List[dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT a.employee_id, u.full_name, u.department,
                   COUNT(a.id) as total_days,
                   ROUND(AVG(a.confidence), 2) as avg_confidence
            FROM attendance a
            JOIN users u ON a.employee_id = u.employee_id
            WHERE a.date BETWEEN ? AND ?
            GROUP BY a.employee_id
            ORDER BY total_days DESC
        """, (start_date, end_date))
        return [dict(row) for row in cursor.fetchall()]

    def get_daily_stats(self, date_str: str) -> dict:
        conn = self._get_connection()
        cursor = conn.cursor()
        total = self.get_user_count()
        cursor.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (date_str,))
        present = cursor.fetchone()[0]
        return {
            "total": total,
            "present": present,
            "absent": max(0, total - present),
            "percentage": round((present / total * 100), 2) if total > 0 else 0,
        }

    def get_department_attendance(self, date_str: str) -> List[dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.department, COUNT(a.id) as present_count, COUNT(u.id) as total_count
            FROM users u
            LEFT JOIN attendance a ON u.employee_id = a.employee_id AND a.date = ?
            GROUP BY u.department
            ORDER BY u.department
        """, (date_str,))
        return [dict(row) for row in cursor.fetchall()]

    def get_attendance_timeline(self, days: int = 30) -> List[dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT date, COUNT(*) as count
            FROM attendance
            WHERE date >= date('now', ?)
            GROUP BY date
            ORDER BY date
        """, (f"-{days} days",))
        return [dict(row) for row in cursor.fetchall()]

    # ---- Unknown Face Operations ----

    def add_unknown_face(self, unknown_face: UnknownFace) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO unknown_faces (image_path, timestamp, confidence)
            VALUES (?, ?, ?)
        """, (unknown_face.image_path, unknown_face.timestamp, unknown_face.confidence))
        conn.commit()
        return cursor.lastrowid

    def get_unknown_faces(self, limit: int = 50) -> List[UnknownFace]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM unknown_faces ORDER BY timestamp DESC LIMIT ?", (limit,))
        return [UnknownFace.from_dict(dict(row)) for row in cursor.fetchall()]

    def get_unknown_face_count(self) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM unknown_faces")
        return cursor.fetchone()[0]

    def close(self):
        if hasattr(self._local, "connection") and self._local.connection:
            self._local.connection.close()
            self._local.connection = None


db = DatabaseManager()
