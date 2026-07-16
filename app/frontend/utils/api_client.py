import requests
import streamlit as st
from typing import Optional, Dict, Any, List
from loguru import logger


class APIClient:
    def __init__(self, base_url: str = None):
        self.base_url = base_url or "http://localhost:8000"
        self.timeout = 30

    def _get_url(self, endpoint: str) -> str:
        base = self.base_url.rstrip("/")
        ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        return f"{base}{ep}"

    def health_check(self) -> bool:
        try:
            resp = requests.get(self._get_url("/health"), timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def get(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Dict]:
        try:
            resp = requests.get(self._get_url(endpoint), params=params, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"GET {endpoint} failed: {e}")
            st.error(f"API Error: {e}")
            return None

    def post(self, endpoint: str, data: Optional[Dict] = None, files: Optional[Dict] = None) -> Optional[Dict]:
        resp = None
        try:
            if files:
                resp = requests.post(self._get_url(endpoint), files=files, timeout=self.timeout)
            else:
                resp = requests.post(self._get_url(endpoint), json=data, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError:
            detail = resp.json().get("detail", resp.text) if resp is not None else "Unknown"
            logger.error(f"POST {endpoint} failed: {resp.status_code if resp else 'N/A'} - {detail}")
            st.error(f"API Error ({resp.status_code if resp else 'N/A'}): {detail}")
            return None
        except Exception as e:
            logger.error(f"POST {endpoint} failed: {e}")
            st.error(f"API Error: {e}")
            return None

    def put(self, endpoint: str, data: Optional[Dict] = None) -> Optional[Dict]:
        try:
            resp = requests.put(self._get_url(endpoint), json=data, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"PUT {endpoint} failed: {e}")
            st.error(f"API Error: {e}")
            return None

    def delete(self, endpoint: str) -> Optional[Dict]:
        try:
            resp = requests.delete(self._get_url(endpoint), timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"DELETE {endpoint} failed: {e}")
            st.error(f"API Error: {e}")
            return None

    def upload_image(self, file_bytes: bytes, filename: str = "image.jpg") -> Optional[Dict]:
        return self.post("/upload/image", files={"file": (filename, file_bytes, "image/jpeg")})

    def recognize(self, file_bytes: bytes, filename: str = "face.jpg") -> Optional[Dict]:
        return self.post("/recognize", files={"file": (filename, file_bytes, "image/jpeg")})

    def mark_attendance(self, employee_id: str, confidence: float, inference_time: float = 0.0, camera_id: str = "default") -> Optional[Dict]:
        return self.post("/attendance", data={
            "employee_id": employee_id,
            "confidence": confidence,
            "inference_time": inference_time,
            "camera_id": camera_id,
        })

    def get_users(self) -> Optional[List]:
        return self.get("/users")

    def get_analytics(self) -> Optional[Dict]:
        return self.get("/analytics")

    def get_today_attendance(self) -> Optional[List]:
        return self.get("/attendance/today")

    def get_attendance(self, date_filter: Optional[str] = None, employee_id: Optional[str] = None, limit: Optional[int] = None, offset: Optional[int] = None) -> Optional[List]:
        params = {}
        if date_filter:
            params["date_filter"] = date_filter
        if employee_id:
            params["employee_id"] = employee_id
        if limit is not None:
            params["limit"] = limit
        if offset is not None:
            params["offset"] = offset
        return self.get("/attendance", params=params)

    def get_system_info(self) -> Optional[Dict]:
        return self.get("/system-info")

    def get_analytics_daily(self, date_str: Optional[str] = None) -> Optional[Dict]:
        params = {}
        if date_str:
            params["date_str"] = date_str
        return self.get("/analytics/daily", params=params)

    def get_department_analytics(self, date_str: Optional[str] = None) -> Optional[List]:
        params = {}
        if date_str:
            params["date_str"] = date_str
        return self.get("/analytics/department", params=params)

    def get_timeline(self, days: int = 30) -> Optional[List]:
        return self.get("/analytics/timeline", params={"days": days})


def get_api_client() -> APIClient:
    if "api_client" not in st.session_state:
        st.session_state.api_client = APIClient(st.session_state.get("api_url", "http://localhost:8000"))
    return st.session_state.api_client
