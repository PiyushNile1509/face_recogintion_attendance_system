import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from app.config.config import settings
from app.frontend.utils.api_client import get_api_client


st.markdown('<div class="main-header">⚙ Settings</div>', unsafe_allow_html=True)

api = get_api_client()
system_info = api.get_system_info()

tab1, tab2, tab3, tab4 = st.tabs(["General", "Recognition", "Camera", "System Info"])

with tab1:
    st.subheader("Application Settings")
    st.text_input("Backend URL", value=st.session_state.get("api_url", "http://localhost:8000"),
                  key="api_url_input")
    if st.button("Update URL", use_container_width=True):
        st.session_state.api_url = st.session_state.api_url_input
        st.session_state.api_client = None
        st.success("API URL updated")

    st.markdown("---")
    st.subheader("Configuration")
    st.code(f"""
Application: {settings.app_name}
Version: {settings.app_version}
Debug Mode: {settings.debug}
Database: {settings.db_path}
Log Level: {settings.log_level}
    """)

with tab2:
    st.subheader("Face Recognition Settings")
    st.markdown(f"**Detector:** {settings.face_detector}")
    st.markdown(f"**Recognizer:** {settings.face_recognizer}")
    st.markdown(f"**Embedding Size:** {settings.embedding_size}")
    st.markdown(f"**Max Face Samples:** {settings.max_face_samples}")

    st.slider(
        "Recognition Threshold",
        min_value=0.0, max_value=1.0, value=settings.recognition_threshold, step=0.05,
        key="recognition_threshold",
    )
    st.slider(
        "Confidence Threshold",
        min_value=0.0, max_value=1.0, value=settings.confidence_threshold, step=0.05,
        key="confidence_threshold",
    )

    st.checkbox("Duplicate Prevention", value=settings.duplicate_prevention, key="dup_prevention")
    st.checkbox("Mark Once Per Day", value=settings.mark_once_per_day, key="once_per_day")

with tab3:
    st.subheader("Camera Settings")
    st.markdown(f"**Default Camera:** {settings.camera_index}")
    st.markdown(f"**Resolution:** {settings.camera_width}x{settings.camera_height}")
    st.markdown(f"**FPS:** {settings.camera_fps}")

    if st.button("Test Camera", use_container_width=True):
        camera_status = api.get("health/camera")
        if camera_status:
            st.json(camera_status)
        else:
            st.error("Camera check failed")

with tab4:
    st.subheader("System Information")
    if system_info:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Python", system_info.get('python_version', 'N/A').split()[0])
            st.metric("OpenCV", system_info.get('opencv_version', 'N/A'))
            st.metric("PyTorch", system_info.get('torch_version', 'N/A'))
        with col2:
            st.metric("Face Detector", system_info.get('face_detector', 'N/A'))
            st.metric("Face Recognizer", system_info.get('face_recognizer', 'N/A'))
            st.metric("Database Size", system_info.get('database_size', 'N/A'))

        st.markdown("---")
        st.subheader("Usage Statistics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Users", system_info.get('total_users', 0))
        with col2:
            st.metric("Total Attendance", system_info.get('total_attendance', 0))
        with col3:
            st.metric("Embeddings", system_info.get('embeddings_count', 0))
    else:
        st.warning("Could not fetch system info. Backend may be offline.")
