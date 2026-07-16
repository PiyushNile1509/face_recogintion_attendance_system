import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import pandas as pd
from datetime import datetime, date, timedelta
from app.frontend.utils.api_client import get_api_client
from app.reports.report_generator import ReportGenerator


st.markdown('<div class="main-header">📋 Attendance History</div>', unsafe_allow_html=True)

api = get_api_client()
if not api.health_check():
    st.error("⚠️ Backend not connected")
    st.stop()

col1, col2, col3 = st.columns(3)

with col1:
    date_filter = st.date_input(
        "Filter by Date",
        value=None,
        min_value=date(2020, 1, 1),
        max_value=date.today(),
    )

with col2:
    users = api.get_users() or []
    user_options = {u["employee_id"]: f"{u['employee_id']} - {u['full_name']}" for u in users}
    user_options[""] = "All Users"
    selected_employee = st.selectbox(
        "Filter by Employee",
        options=list(user_options.keys()),
        format_func=lambda x: user_options.get(x, "All Users"),
    )

with col3:
    export_format = st.selectbox(
        "Export Format",
        ["None", "CSV", "Excel", "PDF"],
    )

records = api.get_attendance(
    date_filter=date_filter.isoformat() if date_filter else None,
    employee_id=selected_employee if selected_employee else None,
)

if records:
    df = pd.DataFrame(records)

    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    df['time'] = df['time'].str[:8]
    df['confidence'] = df['confidence'].apply(lambda x: f"{x:.2%}")

    user_map = {u["employee_id"]: u["full_name"] for u in users}
    df['full_name'] = df['employee_id'].map(user_map)

    df_display = df[['employee_id', 'full_name', 'date', 'time', 'status', 'confidence', 'camera_id']]
    df_display.columns = ['Employee ID', 'Name', 'Date', 'Time', 'Status', 'Confidence', 'Camera']

    st.dataframe(df_display, use_container_width=True, hide_index=True)

    total = len(df)
    st.markdown(f"**Total Records: {total}**")

    if export_format != "None":
        report_gen = ReportGenerator()
        today_str = datetime.now().strftime("%Y%m%d_%H%M%S")

        if export_format == "CSV":
            csv_data = report_gen.generate_csv(records)
            st.download_button(
                label="📥 Download CSV",
                data=csv_data,
                file_name=f"attendance_{today_str}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        elif export_format == "Excel":
            excel_data = report_gen.generate_excel(records)
            st.download_button(
                label="📥 Download Excel",
                data=excel_data,
                file_name=f"attendance_{today_str}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        elif export_format == "PDF":
            pdf_data = report_gen.generate_pdf(records, users)
            st.download_button(
                label="📥 Download PDF",
                data=pdf_data,
                file_name=f"attendance_{today_str}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
else:
    st.info("No attendance records found for the selected filters")

st.markdown("---")
st.subheader("Quick Stats")
today_att = api.get_today_attendance()
if today_att:
    st.markdown(f"**Today's Attendance:** {len(today_att)} records")
    df_today = pd.DataFrame(today_att)
    present_count = len(df_today[df_today['status'] == 'present'])
    st.markdown(f"**Present:** {present_count}")
