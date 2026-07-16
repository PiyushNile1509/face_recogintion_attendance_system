import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from datetime import datetime
from app.config.config import settings

pg = st.navigation(
    [
        st.Page("pages/dashboard.py", title="Dashboard", icon="🏠", default=True),
        st.Page("pages/register.py", title="Register User", icon="👤"),
        st.Page("pages/image_attendance.py", title="Image Attendance", icon="📷"),
        st.Page("pages/live_attendance.py", title="Live Attendance", icon="📹"),
        st.Page("pages/history.py", title="Attendance History", icon="📋"),
        st.Page("pages/analytics.py", title="Analytics", icon="📊"),
        st.Page("pages/settings_page.py", title="Settings", icon="⚙"),
        st.Page("pages/about.py", title="About", icon="ℹ"),
    ],
    position="hidden",
)

st.set_page_config(page_title="Smart Attendance System", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
        .main-header { font-size: 2.5rem; font-weight: 700; color: #1E88E5; text-align: center; padding: 1rem; border-bottom: 2px solid #1E88E5; margin-bottom: 2rem; }
        .metric-card { background: linear-gradient(135deg, #1E88E5, #1565C0); padding: 1.5rem; border-radius: 10px; color: white; text-align: center; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
        .metric-value { font-size: 2.5rem; font-weight: 700; }
        .metric-label { font-size: 0.9rem; opacity: 0.9; }
        .footer { text-align: center; padding: 2rem; color: #666; font-size: 0.8rem; }
        .stButton button { width: 100%; border-radius: 5px; font-weight: 600; }
        div[data-testid="stSidebar"] { background: #0E1117; }
    </style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div style="text-align:center;padding:1rem 0;"><h1 style="color:#1E88E5;font-size:1.8rem;">🎯</h1><h2 style="color:white;font-size:1.2rem;">Smart Attendance</h2><p style="color:#666;font-size:0.8rem;">Face Recognition System</p></div>', unsafe_allow_html=True)
    st.page_link("pages/dashboard.py", label="Dashboard", icon="🏠")
    st.page_link("pages/register.py", label="Register User", icon="👤")
    st.page_link("pages/image_attendance.py", label="Image Attendance", icon="📷")
    st.page_link("pages/live_attendance.py", label="Live Attendance", icon="📹")
    st.page_link("pages/history.py", label="Attendance History", icon="📋")
    st.page_link("pages/analytics.py", label="Analytics", icon="📊")
    st.page_link("pages/settings_page.py", label="Settings", icon="⚙")
    st.page_link("pages/about.py", label="About", icon="ℹ")
    st.markdown(f'<div style="text-align:center;color:#666;font-size:0.7rem;">v{settings.app_version}<br>{datetime.now().strftime("%Y-%m-%d %H:%M")}</div>', unsafe_allow_html=True)

pg.run()
