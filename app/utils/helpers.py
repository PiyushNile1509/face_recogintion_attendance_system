import cv2
import numpy as np
import json
import os
import hashlib
from datetime import datetime
from typing import Optional, Tuple
from pathlib import Path
from loguru import logger


def load_image(image_path: str) -> Optional[np.ndarray]:
    img = cv2.imread(image_path)
    if img is None:
        logger.error(f"Failed to load image: {image_path}")
    return img


def save_image(image: np.ndarray, save_path: str) -> bool:
    try:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save_path, image)
        return True
    except Exception as e:
        logger.error(f"Failed to save image: {e}")
        return False


def bytes_to_image(image_bytes: bytes) -> Optional[np.ndarray]:
    nparr = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def image_to_bytes(image: np.ndarray, ext: str = ".jpg") -> Optional[bytes]:
    success, buffer = cv2.imencode(ext, image)
    if success:
        return buffer.tobytes()
    return None


def resize_with_aspect_ratio(image: np.ndarray, target_size: int = 640) -> np.ndarray:
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    if scale < 1:
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return image


def generate_employee_id(name: str, department: str = "") -> str:
    prefix = "EMP"
    name_part = name[:3].upper() if name else "XXX"
    dept_part = department[:2].upper() if department else "XX"
    time_part = datetime.now().strftime("%m%d%H")
    return f"{prefix}{name_part}{dept_part}{time_part}"


def calculate_face_metrics(bbox: Tuple[int, int, int, int], image_shape: Tuple[int, int]) -> dict:
    x1, y1, x2, y2 = bbox
    img_h, img_w = image_shape[:2]
    face_w = x2 - x1
    face_h = y2 - y1
    face_area = face_w * face_h
    image_area = img_w * img_h

    return {
        "width": face_w,
        "height": face_h,
        "area": face_area,
        "area_ratio": round(face_area / max(image_area, 1), 4),
        "center_x": (x1 + x2) // 2,
        "center_y": (y1 + y2) // 2,
        "aspect_ratio": round(face_w / max(face_h, 1), 2),
    }


def format_timestamp(timestamp: str) -> str:
    try:
        dt = datetime.fromisoformat(timestamp)
        return dt.strftime("%Y-%m-%d %I:%M %p")
    except (ValueError, TypeError):
        return timestamp


def get_file_hash(filepath: str) -> str:
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_dir(directory: str) -> str:
    Path(directory).mkdir(parents=True, exist_ok=True)
    return directory


def safe_json_load(filepath: str) -> dict:
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.error(f"Failed to load JSON {filepath}: {e}")
    return {}


def safe_json_save(filepath: str, data: dict) -> bool:
    try:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        return True
    except OSError as e:
        logger.error(f"Failed to save JSON {filepath}: {e}")
        return False
