import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date, timedelta
from app.frontend.utils.api_client import get_api_client


st.markdown('<div class="main-header">📊 Analytics</div>', unsafe_allow_html=True)

api = get_api_client()
if not api.health_check():
    st.error("⚠️ Backend not connected")
    st.stop()

analytics = api.get_analytics()
if not analytics:
    st.warning("Could not fetch analytics data")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Users", analytics.get('total_users', 0))
with col2:
    st.metric("Total Records", analytics.get('total_attendance', 0))
with col3:
    st.metric("Today's Attendance", analytics.get('today_attendance', 0))
with col4:
    st.metric("Unknown Faces", analytics.get('unknown_faces', 0))

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Daily & Weekly", "🏢 Department", "🎯 Confidence", "📅 Timeline"
])

with tab1:
    st.subheader("Daily Attendance")
    today = date.today().isoformat()
    daily = api.get_analytics_daily(today)

    if daily:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Employees", daily.get('total', 0))
        with col2:
            st.metric("Present", daily.get('present', 0))
        with col3:
            st.metric("Absent", daily.get('absent', 0))

        labels = ['Present', 'Absent']
        values = [daily.get('present', 0), daily.get('absent', 0)]
        colors = ['#43A047', '#E53935']

        fig = go.Figure(data=[go.Pie(
            labels=labels, values=values,
            marker_colors=colors,
            textinfo='label+percent',
            hole=0.4,
        )])
        fig.update_layout(
            title="Today's Attendance Distribution",
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Weekly Attendance Trend (Last 7 Days)")
    timeline = api.get_timeline(7)
    if timeline:
        df_tl = pd.DataFrame(timeline)
        if not df_tl.empty:
            fig = px.bar(
                df_tl, x='date', y='count',
                labels={'date': 'Date', 'count': 'Attendance Count'},
                color='count',
                color_continuous_scale='Viridis',
            )
            fig.update_layout(
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                xaxis_tickangle=-45,
            )
            st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Department-wise Attendance")
    dept_data = api.get_department_analytics(today)
    if dept_data:
        df_dept = pd.DataFrame(dept_data)
        if not df_dept.empty:
            df_dept['percentage'] = (df_dept['present_count'] / df_dept['total_count'] * 100).round(1)
            df_dept['absent_count'] = df_dept['total_count'] - df_dept['present_count']

            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Present',
                x=df_dept['department'],
                y=df_dept['present_count'],
                marker_color='#43A047',
            ))
            fig.add_trace(go.Bar(
                name='Absent',
                x=df_dept['department'],
                y=df_dept['absent_count'],
                marker_color='#E53935',
            ))
            fig.update_layout(
                barmode='group',
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                title="Department Attendance Today",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                df_dept[['department', 'total_count', 'present_count', 'absent_count', 'percentage']],
                column_config={
                    'department': 'Department',
                    'total_count': 'Total',
                    'present_count': 'Present',
                    'absent_count': 'Absent',
                    'percentage': st.column_config.ProgressColumn('Rate', format="%.1f%%", min_value=0, max_value=100),
                },
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("---")
    st.subheader("Department Distribution")
    users = api.get_users()
    if users:
        dept_counts = {}
        for u in users:
            dept = u.get('department', 'Unassigned') or 'Unassigned'
            dept_counts[dept] = dept_counts.get(dept, 0) + 1
        df_dept_pie = pd.DataFrame(list(dept_counts.items()), columns=['Department', 'Count'])
        fig = px.pie(
            df_dept_pie, values='Count', names='Department',
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        fig.update_layout(
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
        )
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Recognition Confidence Distribution")
    attendance_records = api.get_attendance(limit=1000)
    if attendance_records:
        df_conf = pd.DataFrame(attendance_records)
        if not df_conf.empty and 'confidence' in df_conf.columns:
            fig = px.histogram(
                df_conf, x='confidence',
                nbins=20,
                labels={'confidence': 'Confidence Score'},
                color_discrete_sequence=['#1E88E5'],
            )
            fig.update_layout(
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                title="Distribution of Recognition Confidence",
            )
            st.plotly_chart(fig, use_container_width=True)

            avg_conf = df_conf['confidence'].mean()
            st.metric("Average Confidence", f"{avg_conf:.2%}")

with tab4:
    st.subheader("Attendance Timeline")
    days = st.slider("Number of days", min_value=7, max_value=90, value=30, step=1)
    timeline = api.get_timeline(days)

    if timeline:
        df_tl = pd.DataFrame(timeline)
        if not df_tl.empty:
            df_tl['date'] = pd.to_datetime(df_tl['date'])
            df_tl['weekday'] = df_tl['date'].dt.day_name()

            fig = px.line(
                df_tl, x='date', y='count',
                labels={'date': 'Date', 'count': 'Attendance Count'},
                line_shape='spline',
                markers=True,
            )
            fig.update_traces(line_color='#1E88E5', marker_color='#1E88E5')
            fig.update_layout(
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("---")
            st.subheader("Day of Week Analysis")
            dow_counts = df_tl.groupby('weekday')['count'].mean().reset_index()
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dow_counts['weekday'] = pd.Categorical(dow_counts['weekday'], categories=day_order, ordered=True)
            dow_counts = dow_counts.sort_values('weekday')

            fig = px.bar(
                dow_counts, x='weekday', y='count',
                labels={'weekday': 'Day', 'count': 'Avg Attendance'},
                color='count',
                color_continuous_scale='Viridis',
            )
            fig.update_layout(
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
            )
            st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("📋 Attendance Summary Report")
end_date = date.today().isoformat()
start_date = (date.today() - timedelta(days=30)).isoformat()
summary = api.get("/analytics/summary", params={"start_date": start_date, "end_date": end_date})
if summary:
    df_summary = pd.DataFrame(summary)
    if not df_summary.empty:
        df_summary['avg_confidence'] = df_summary['avg_confidence'].apply(lambda x: f"{x:.2%}")
        df_summary.columns = ['Employee ID', 'Name', 'Department', 'Days Present', 'Avg Confidence']
        st.dataframe(df_summary, use_container_width=True, hide_index=True)
