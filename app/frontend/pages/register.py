import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import cv2
import numpy as np
import base64
from PIL import Image
import io
import os
from datetime import datetime
from app.frontend.utils.api_client import get_api_client


st.markdown('<div class="main-header">👤 Register User</div>', unsafe_allow_html=True)

api = get_api_client()

if not api.health_check():
    st.error("⚠️ Backend not connected")
    st.stop()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("User Details")
    employee_id = st.text_input("Employee ID *", placeholder="e.g., EMP001")
    full_name = st.text_input("Full Name *", placeholder="e.g., John Doe")
    department = st.selectbox(
        "Department",
        ["", "Engineering", "Sales", "Marketing", "HR", "Finance", "Operations", "IT", "Management", "Other"]
    )
    email = st.text_input("Email", placeholder="john@company.com")
    phone = st.text_input("Phone", placeholder="+1-234-567-8900")

with col2:
    st.subheader("Face Images")
    st.markdown("Capture or upload at least 3 face images for better accuracy")

    input_method = st.radio("Image Source", ["Upload Images", "Use Camera"], horizontal=True)

    captured_images = []

    if input_method == "Upload Images":
        uploaded_files = st.file_uploader(
            "Choose images (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            for f in uploaded_files:
                image = Image.open(f)
                img_array = np.array(image)
                if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    captured_images.append(img_bgr)

            st.success(f"{len(captured_images)} images uploaded")
    else:
        st.markdown("### Webcam Capture")
        img_file_buffer = st.camera_input("Capture face image")
        if img_file_buffer is not None:
            bytes_data = img_file_buffer.getvalue()
            nparr = np.frombuffer(bytes_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is not None:
                captured_images.append(img)
                st.success("Image captured!")

        st.info(f"Captured: {len(captured_images)} images (need at least 3)")

st.markdown("---")

if captured_images:
    st.subheader("Preview")
    cols = st.columns(min(len(captured_images), 5))
    for i, img in enumerate(captured_images[:5]):
        with cols[i % 5]:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption=f"Sample {i+1}", width=120)

if st.button("Register User", type="primary", use_container_width=True):
    if not employee_id or not full_name:
        st.error("Employee ID and Full Name are required")
        st.stop()

    if len(captured_images) < 1:
        st.warning("At least 1 face image is required")
        st.stop()

    with st.spinner("Generating face embeddings and registering user..."):
        img_b64_list = []
        for img in captured_images:
            success, buffer = cv2.imencode('.jpg', img)
            if success:
                b64_str = base64.b64encode(buffer.tobytes()).decode('utf-8')
                img_b64_list.append(b64_str)

        payload = {
            "user": {
                "employee_id": employee_id,
                "full_name": full_name,
                "department": department if department else "",
                "email": email,
                "phone": phone,
            },
            "images": img_b64_list,
        }

        result = api.post("/register", data=payload)

        if result:
            st.success(f"✅ User '{full_name}' registered successfully!")
            st.balloons()

            st.markdown("""
                <div class="success-box">
                    <strong>Registration Complete</strong><br>
                    Face embeddings have been generated and saved.
                    The user can now be recognized by the attendance system.
                </div>
            """, unsafe_allow_html=True)
        else:
            st.error("Registration failed. Check if employee ID is unique.")

st.markdown("---")
st.subheader("Registered Users")
users = api.get_users()
if users:
    import pandas as pd
    df = pd.DataFrame(users)
    df_display = df[['employee_id', 'full_name', 'department', 'email', 'created_at']]
    df_display.columns = ['Employee ID', 'Name', 'Department', 'Email', 'Registered']
    st.dataframe(df_display, use_container_width=True, hide_index=True)
else:
    st.info("No users registered yet")
