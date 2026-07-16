import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import os
from datetime import datetime, date
from app.frontend.utils.api_client import get_api_client


st.markdown('<div class="main-header">📷 Image Attendance</div>', unsafe_allow_html=True)

api = get_api_client()
if not api.health_check():
    st.error("⚠️ Backend not connected")
    st.stop()

st.markdown("""
    <div class="info-box">
        Upload an image containing faces. The system will detect faces, recognize individuals,
        and automatically mark attendance.
    </div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)

    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_column_width=True)

    with col2:
        st.subheader("Detection Results")
        result_placeholder = st.empty()

    if st.button("🔍 Detect & Mark Attendance", type="primary", use_container_width=True):
        with st.spinner("Processing image..."):
            file_bytes = uploaded_file.getvalue()
            result = api.upload_image(file_bytes)

            if result:
                annotated = img_bgr.copy()
                for r in result.get("results", []):
                    bbox = r.get("bbox")
                    if bbox:
                        x1, y1, x2, y2 = bbox
                        name = r.get("full_name", "Unknown")
                        confidence = r.get("confidence", 0)
                        recognized = r.get("recognized", False)
                        color = (0, 255, 0) if recognized else (0, 0, 255)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        label = f"{name} ({confidence:.2f})"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                        cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
                        cv2.putText(annotated, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                result_placeholder.image(annotated_rgb, use_column_width=True)

                st.markdown("---")
                st.subheader("📋 Results Summary")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #1E88E5, #1565C0);">
                            <div class="metric-value">{result.get('faces_detected', 0)}</div>
                            <div class="metric-label">Faces Detected</div>
                        </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #43A047, #2E7D32);">
                            <div class="metric-value">{result.get('recognized', 0)}</div>
                            <div class="metric-label">Recognized</div>
                        </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #E53935, #C62828);">
                            <div class="metric-value">{result.get('unknown', 0)}</div>
                            <div class="metric-label">Unknown</div>
                        </div>
                    """, unsafe_allow_html=True)

                if result.get("results"):
                    st.subheader("Recognition Details")
                    import pandas as pd
                    df = pd.DataFrame(result["results"])
                    df_display = df[['employee_id', 'full_name', 'confidence', 'recognized']]
                    df_display['confidence'] = df_display['confidence'].apply(lambda x: f"{x:.2%}" if x else "N/A")
                    df_display['recognized'] = df_display['recognized'].apply(lambda x: "✅" if x else "❌")
                    df_display.columns = ['Employee ID', 'Name', 'Confidence', 'Status']
                    st.dataframe(df_display, use_container_width=True, hide_index=True)

                buf = io.BytesIO()
                Image.fromarray(annotated_rgb).save(buf, format="PNG")
                st.download_button(
                    label="📥 Download Annotated Image",
                    data=buf.getvalue(),
                    file_name=f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                    mime="image/png",
                    use_container_width=True,
                )
            else:
                st.error("Failed to process image")
