import io
import csv
import os
from datetime import datetime, date
from typing import List, Dict, Any, Optional
from loguru import logger
from app.config.config import settings


class ReportGenerator:
    def generate_csv(self, records: List[Dict]) -> bytes:
        output = io.StringIO()
        if not records:
            return output.getvalue().encode()

        fieldnames = ['employee_id', 'full_name', 'date', 'time', 'status', 'confidence', 'camera_id']
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {k: record.get(k, '') for k in fieldnames}
            row['full_name'] = record.get('full_name', '')
            if 'confidence' in record and isinstance(record['confidence'], float):
                row['confidence'] = f"{record['confidence']:.2%}"
            writer.writerow(row)

        return output.getvalue().encode()

    def generate_excel(self, records: List[Dict]) -> bytes:
        try:
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Attendance Report"

            header_font = Font(bold=True, color="FFFFFF", size=12)
            header_fill = PatternFill(start_color="1E88E5", end_color="1565C0", fill_type="solid")
            thin_border = Border(
                left=Side(style='thin'),
                right=Side(style='thin'),
                top=Side(style='thin'),
                bottom=Side(style='thin'),
            )

            headers = ['Employee ID', 'Full Name', 'Date', 'Time', 'Status', 'Confidence', 'Camera']
            for col, header in enumerate(headers, 1):
                cell = ws.cell(row=1, column=col, value=header)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal='center')
                cell.border = thin_border

            for row_idx, record in enumerate(records, 2):
                ws.cell(row=row_idx, column=1, value=record.get('employee_id', '')).border = thin_border
                ws.cell(row=row_idx, column=2, value=record.get('full_name', '')).border = thin_border
                ws.cell(row=row_idx, column=3, value=record.get('date', '')).border = thin_border
                ws.cell(row=row_idx, column=4, value=str(record.get('time', ''))[:8]).border = thin_border
                ws.cell(row=row_idx, column=5, value=record.get('status', '')).border = thin_border
                confidence = record.get('confidence', 0)
                if isinstance(confidence, float):
                    ws.cell(row=row_idx, column=6, value=f"{confidence:.2%}").border = thin_border
                else:
                    ws.cell(row=row_idx, column=6, value=str(confidence)).border = thin_border
                ws.cell(row=row_idx, column=7, value=record.get('camera_id', '')).border = thin_border

            for col in range(1, 8):
                ws.column_dimensions[chr(64 + col)].width = 18

            output = io.BytesIO()
            wb.save(output)
            output.seek(0)
            return output.getvalue()

        except ImportError:
            logger.warning("openpyxl not installed, falling back to CSV")
            return self.generate_csv(records)

    def generate_pdf(self, records: List[Dict], users: Optional[List[Dict]] = None) -> bytes:
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib import colors
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
            from reportlab.lib.units import inch
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            output = io.BytesIO()
            doc = SimpleDocTemplate(output, pagesize=A4)
            styles = getSampleStyleSheet()
            elements = []

            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Title'],
                fontSize=20,
                textColor=colors.HexColor('#1E88E5'),
                spaceAfter=20,
            )
            elements.append(Paragraph("AI-Powered Smart Attendance System", title_style))
            elements.append(Paragraph(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles['Normal']))
            elements.append(Spacer(1, 20))

            if records:
                elements.append(Paragraph("Attendance Summary", styles['Heading2']))
                elements.append(Spacer(1, 10))

                table_data = [['Employee ID', 'Date', 'Time', 'Status', 'Confidence']]
                for record in records[:50]:
                    confidence = record.get('confidence', 0)
                    conf_str = f"{confidence:.2%}" if isinstance(confidence, float) else str(confidence)
                    table_data.append([
                        record.get('employee_id', ''),
                        record.get('date', ''),
                        str(record.get('time', ''))[:8],
                        record.get('status', ''),
                        conf_str,
                    ])

                table = Table(table_data, colWidths=[1.2*inch, 1.2*inch, 0.8*inch, 0.8*inch, 1*inch])
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E88E5')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 9),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
                ]))
                elements.append(table)

            if users:
                elements.append(Spacer(1, 20))
                elements.append(Paragraph("Registered Users", styles['Heading2']))
                elements.append(Spacer(1, 10))
                user_data = [['Employee ID', 'Name', 'Department', 'Email']]
                for user in users:
                    user_data.append([
                        user.get('employee_id', ''),
                        user.get('full_name', ''),
                        user.get('department', ''),
                        user.get('email', ''),
                    ])
                user_table = Table(user_data, colWidths=[1.2*inch, 1.5*inch, 1*inch, 1.8*inch])
                user_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#43A047')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 9),
                    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                ]))
                elements.append(user_table)

            elements.append(Spacer(1, 30))
            elements.append(Paragraph(f"Total Records: {len(records)}", styles['Normal']))
            elements.append(Paragraph(f"Total Users: {len(users) if users else 0}", styles['Normal']))

            doc.build(elements)
            output.seek(0)
            return output.getvalue()

        except ImportError:
            logger.warning("reportlab not installed, falling back to CSV")
            return self.generate_csv(records)


report_generator = ReportGenerator()
