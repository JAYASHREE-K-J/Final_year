from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors

PAGE_WIDTH, PAGE_HEIGHT = letter


def build_paragraph(canvas_obj, x, y, text, size=12, bold=False):
    font_name = 'Helvetica-Bold' if bold else 'Helvetica'
    canvas_obj.setFont(font_name, size)
    canvas_obj.drawString(x, y, text)


def create_pdf_report(prediction_details: dict) -> bytes:
    buffer = BytesIO()
    canvas_obj = canvas.Canvas(buffer, pagesize=letter)

    canvas_obj.setFillColor(colors.HexColor('#0f172a'))
    canvas_obj.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, stroke=0, fill=1)

    canvas_obj.setFillColor(colors.white)
    build_paragraph(canvas_obj, 40, PAGE_HEIGHT - 60, 'Crime AI Intelligence Report', size=24, bold=True)
    build_paragraph(canvas_obj, 40, PAGE_HEIGHT - 90, f"Generated: {prediction_details.get('timestamp', '')}", size=10)

    y = PAGE_HEIGHT - 140
    fields = [
        ('Location', prediction_details.get('location', 'N/A')),
        ('Crime Type', prediction_details.get('crime_type', 'N/A')),
        ('Hour', str(prediction_details.get('crime_hour', 'N/A'))),
        ('Day of Week', prediction_details.get('crime_day_of_week', 'N/A')),
        ('Month', str(prediction_details.get('crime_month', 'N/A'))),
        ('Day', str(prediction_details.get('crime_day', 'N/A'))),
        ('Predicted Risk', prediction_details.get('predicted_label', 'N/A')),
        ('Predicted Value', str(prediction_details.get('predicted_value', 'N/A'))),
    ]

    for label, value in fields:
        build_paragraph(canvas_obj, 40, y, f'{label}: {value}', size=12)
        y -= 22
        if y < 80:
            canvas_obj.showPage()
            canvas_obj.setFillColor(colors.HexColor('#0f172a'))
            canvas_obj.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, stroke=0, fill=1)
            canvas_obj.setFillColor(colors.white)
            y = PAGE_HEIGHT - 60

    canvas_obj.setFillColor(colors.HexColor('#7c3aed'))
    canvas_obj.rect(40, 80, PAGE_WIDTH - 80, 3, fill=1, stroke=0)
    build_paragraph(canvas_obj, 40, 60, 'Crime AI Intelligence - Safe decisions start with smart predictions', size=10)

    canvas_obj.showPage()
    canvas_obj.save()
    buffer.seek(0)
    return buffer.getvalue()
