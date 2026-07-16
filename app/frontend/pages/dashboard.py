import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime
from app.frontend.utils.api_client import get_api_client
from app.config.config import settings

st.markdown('<div class="main-header">📊 Dashboard</div>', unsafe_allow_html=True)

api = get_api_client()
if not api.health_check():
    st.error("⚠️ Cannot connect to backend. Make sure the FastAPI server is running on http://localhost:8000")
    if st.button("Retry Connection"):
        st.rerun()
else:
    analytics = api.get_analytics()
    if analytics:
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.markdown(f'<div class="metric-card"><div class="metric-value">{analytics.get("total_users",0)}</div><div class="metric-label">Registered Users</div></div>', unsafe_allow_html=True)
        with col2: st.markdown(f'<div class="metric-card" style="background:linear-gradient(135deg,#43A047,#2E7D32);"><div class="metric-value">{analytics.get("today_attendance",0)}</div><div class="metric-label">Today\'s Attendance</div></div>', unsafe_allow_html=True)
        with col3:
            pct = analytics.get('attendance_percentage',0)
            c = "#43A047" if pct>=75 else "#FB8C00" if pct>=50 else "#E53935"
            st.markdown(f'<div class="metric-card" style="background:linear-gradient(135deg,{c},{c});"><div class="metric-value">{pct:.1f}%</div><div class="metric-label">Attendance %</div></div>', unsafe_allow_html=True)
        with col4: st.markdown(f'<div class="metric-card" style="background:linear-gradient(135deg,#8E24AA,#6A1B9A);"><div class="metric-value">{analytics.get("unknown_faces",0)}</div><div class="metric-label">Unknown Faces</div></div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1: st.markdown(f'<div class="metric-card" style="background:linear-gradient(135deg,#00897B,#00695C);"><div class="metric-value">{analytics.get("avg_confidence",0):.2%}</div><div class="metric-label">Avg Recognition Confidence</div></div>', unsafe_allow_html=True)
        with col2: st.markdown(f'<div class="metric-card" style="background:linear-gradient(135deg,#5C6BC0,#3949AB);"><div class="metric-value">{analytics.get("total_attendance",0)}</div><div class="metric-label">Total Attendance Records</div></div>', unsafe_allow_html=True)
        with col3: st.markdown(f'<div class="metric-card" style="background:linear-gradient(135deg,#F4511E,#BF360C);"><div class="metric-value">{analytics.get("avg_inference_time",0):.3f}s</div><div class="metric-label">Avg Inference Time</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        col1, col2 = st.columns([2,1])
        with col1:
            st.subheader("📋 Recent Attendance")
            today_att = api.get_today_attendance()
            if today_att:
                df = pd.DataFrame(today_att)
                df['time'] = df['time'].str[:8]
                d = df[['employee_id','time','confidence','status']]; d.columns=['Employee ID','Time','Confidence','Status']
                d['Confidence'] = d['Confidence'].apply(lambda x: f"{x:.2%}")
                st.dataframe(d, use_container_width=True, hide_index=True)
            else: st.info("No attendance records for today")

        with col2:
            st.subheader("👥 Registered Users")
            users = api.get_users()
            if users:
                dept_counts = {}
                for u in users:
                    dept = u.get('department','Unassigned') or 'Unassigned'
                    dept_counts[dept] = dept_counts.get(dept,0) + 1
                st.dataframe(pd.DataFrame(list(dept_counts.items()), columns=['Department','Count']), use_container_width=True, hide_index=True)
            else: st.info("No users registered")

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📈 Attendance Timeline (Last 30 Days)")
            timeline = api.get_timeline(30)
            if timeline:
                df_tl = pd.DataFrame(timeline)
                if not df_tl.empty:
                    fig = px.line(df_tl, x='date', y='count', labels={'date':'Date','count':'Attendance Count'}, line_shape='spline')
                    fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=300, margin=dict(l=20,r=20,t=20,b=20))
                    fig.update_traces(line_color='#1E88E5')
                    st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.subheader("🏢 Department Distribution")
            users = api.get_users()
            if users:
                dept_data = {}
                for u in users:
                    dept = u.get('department','Unassigned') or 'Unassigned'
                    dept_data[dept] = dept_data.get(dept,0) + 1
                fig = px.pie(pd.DataFrame(list(dept_data.items()),columns=['Department','Count']), values='Count', names='Department', color_discrete_sequence=px.colors.qualitative.Set2)
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=300, margin=dict(l=20,r=20,t=20,b=20))
                st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="footer">Smart Attendance System v1.0.0</div>', unsafe_allow_html=True)
