import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import cv2
import numpy as np
import time
from datetime import datetime, date
from app.frontend.utils.api_client import get_api_client


def detect_cameras(max_index=10):
    available = []
    for i in range(max_index):
        try:
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    available.append(i)
                cap.release()
        except Exception:
            pass
    return available


st.markdown('<div class="main-header">📹 Live Attendance</div>', unsafe_allow_html=True)

api = get_api_client()
if not api.health_check():
    st.error("⚠️ Backend not connected")
    st.stop()

tab1, tab2 = st.tabs(["📷 Live Camera", "✏️ Manual Entry"])

with tab1:
    col1, col2 = st.columns([3, 1])

    with col2:
        st.subheader("Camera Setup")
        available_cams = detect_cameras()
        if available_cams:
            cam_labels = {i: f"Camera {i}" + (" (DroidCam/External)" if i > 0 else " (Built-in)") for i in available_cams}
            st.success(f"✅ {len(available_cams)} camera(s) found")
            camera_id = st.selectbox(
                "Camera",
                options=available_cams,
                format_func=lambda x: cam_labels.get(x, f"Camera {x}"),
                index=0,
                key="cam_select",
            )
        else:
            st.warning("No cameras auto-detected")
            camera_id = st.number_input("Camera ID", 0, 10, 0, key="cam_manual")

        confidence_threshold = st.slider(
            "Confidence", 0.0, 1.0, 0.6, 0.05, key="conf_slider",
            help="Minimum confidence to mark attendance",
        )

        if st.button("📷 Test Camera", use_container_width=True, key="test_cam"):
            with st.spinner(f"Testing camera {camera_id}..."):
                cap = cv2.VideoCapture(camera_id)
                if cap.isOpened():
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        st.success(f"✅ Camera {camera_id} OK ({frame.shape[1]}x{frame.shape[0]})")
                    else:
                        st.error("Frame capture failed")
                else:
                    st.error(f"Camera {camera_id} unavailable")

    with col1:
        st.subheader("Camera Feed")

        img_file = st.camera_input(
            "Capture frame for attendance",
            key="live_cam",
            help="Face will be recognized and attendance marked automatically",
        )

        if img_file is not None:
            bytes_data = img_file.getvalue()
            nparr = np.frombuffer(bytes_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            with st.spinner("Recognizing faces..."):
                result = api.upload_image(bytes_data)

            if result and result.get("results"):
                annotated = frame.copy()
                for r in result["results"]:
                    bbox = r.get("bbox")
                    if bbox:
                        x1, y1, x2, y2 = bbox
                        name = r.get("full_name", "Unknown")
                        conf = r.get("confidence", 0)
                        recognized = r.get("recognized", False)
                        color = (0, 255, 0) if recognized else (0, 0, 255)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        label = f"{name} ({conf:.2f})"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
                        cv2.putText(annotated, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, use_column_width=True, caption="Recognition Result")

                st.markdown("---")
                st.subheader("📋 Detection Results")

                cols = st.columns(4)
                with cols[0]:
                    st.metric("Faces", result.get("faces_detected", 0))
                with cols[1]:
                    st.metric("Recognized", result.get("recognized", 0))
                with cols[2]:
                    st.metric("Unknown", result.get("unknown", 0))
                with cols[3]:
                    if result.get("results"):
                        avg_conf = sum(r.get("confidence", 0) for r in result["results"] if r.get("confidence")) / max(len(result["results"]), 1)
                        st.metric("Avg Confidence", f"{avg_conf:.1%}")

                for r in result["results"]:
                    emp_id = r.get("employee_id")
                    conf = r.get("confidence", 0)
                    recognized = r.get("recognized", False)
                    if recognized and emp_id:
                        st.success(f"✅ Recognized: {r.get('full_name', emp_id)} (confidence: {conf:.1%})")

            else:
                st.info("No faces detected in the captured frame")
        else:
            st.info("Click the camera button above to capture a frame for recognition")

with tab2:
    st.subheader("Manual Attendance Entry")
    users = api.get_users()
    if users:
        user_options = {u["employee_id"]: f"{u['employee_id']} - {u['full_name']}" for u in users}
        with st.form("manual_form"):
            selected = st.selectbox(
                "Select User",
                options=list(user_options.keys()),
                format_func=lambda x: user_options.get(x, x),
            )
            submitted = st.form_submit_button("Mark Attendance", type="primary", use_container_width=True)
            if submitted:
                result = api.mark_attendance(selected, 1.0, 0.0, "manual")
                if result and result.get("success"):
                    st.success(f"✅ Attendance marked for {selected}")
                else:
                    msg = result.get("message", "Failed") if result else "API Error"
                    st.warning(msg)
    else:
        st.warning("No registered users found. Register users first.")
