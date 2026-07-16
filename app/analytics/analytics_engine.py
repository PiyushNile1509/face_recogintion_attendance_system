from typing import List, Dict, Any, Optional
from datetime import datetime, date, timedelta
from loguru import logger


class AnalyticsEngine:
    @staticmethod
    def calculate_attendance_rate(total_present: int, total_employees: int) -> float:
        if total_employees == 0:
            return 0.0
        return round((total_present / total_employees) * 100, 2)

    @staticmethod
    def calculate_avg_confidence(records: List[Dict]) -> float:
        if not records:
            return 0.0
        confidences = [r.get("confidence", 0) for r in records if r.get("confidence") is not None]
        if not confidences:
            return 0.0
        return round(sum(confidences) / len(confidences), 3)

    @staticmethod
    def calculate_avg_inference_time(records: List[Dict]) -> float:
        if not records:
            return 0.0
        times = [r.get("inference_time", 0) for r in records if r.get("inference_time") is not None]
        if not times:
            return 0.0
        return round(sum(times) / len(times), 3)

    @staticmethod
    def department_breakdown(users: List[Dict], attendance: List[Dict], date_str: str) -> List[Dict]:
        dept_users = {}
        for user in users:
            dept = user.get("department", "Unassigned") or "Unassigned"
            if dept not in dept_users:
                dept_users[dept] = {"total": 0, "present": 0}
            dept_users[dept]["total"] += 1

        for att in attendance:
            if att.get("date") == date_str:
                emp_id = att.get("employee_id")
                for user in users:
                    if user.get("employee_id") == emp_id:
                        dept = user.get("department", "Unassigned") or "Unassigned"
                        if dept in dept_users:
                            dept_users[dept]["present"] += 1

        return [
            {
                "department": dept,
                "total": data["total"],
                "present": data["present"],
                "absent": data["total"] - data["present"],
                "percentage": round((data["present"] / data["total"]) * 100, 1) if data["total"] > 0 else 0,
            }
            for dept, data in sorted(dept_users.items())
        ]

    @staticmethod
    def weekly_trend(attendance: List[Dict]) -> Dict[str, int]:
        trend = {}
        for att in attendance:
            d = att.get("date", "")
            if d:
                trend[d] = trend.get(d, 0) + 1
        return dict(sorted(trend.items()))

    @staticmethod
    def most_punctual(attendance: List[Dict], top_n: int = 5) -> List[Dict]:
        emp_times = {}
        for att in attendance:
            emp_id = att.get("employee_id")
            time_str = att.get("time", "00:00:00")
            if emp_id:
                if emp_id not in emp_times:
                    emp_times[emp_id] = []
                emp_times[emp_id].append(time_str)

        avg_times = []
        for emp_id, times in emp_times.items():
            total_seconds = 0
            for t in times:
                parts = t.split(":")
                if len(parts) == 3:
                    total_seconds += int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
            avg_seconds = total_seconds / len(times)
            hours = avg_seconds // 3600
            minutes = (avg_seconds % 3600) // 60
            avg_times.append({
                "employee_id": emp_id,
                "avg_time": f"{int(hours):02d}:{int(minutes):02d}",
                "days_present": len(times),
            })

        avg_times.sort(key=lambda x: x["avg_time"])
        return avg_times[:top_n]

    @staticmethod
    def recognition_accuracy(records: List[Dict], threshold: float = 0.6) -> Dict:
        if not records:
            return {"total": 0, "high_confidence": 0, "accuracy": 0.0}
        total = len(records)
        high_conf = sum(1 for r in records if r.get("confidence", 0) >= threshold)
        return {
            "total": total,
            "high_confidence": high_conf,
            "accuracy": round((high_conf / total) * 100, 2) if total > 0 else 0.0,
        }


analytics_engine = AnalyticsEngine()
