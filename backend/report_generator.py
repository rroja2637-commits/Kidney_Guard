"""
Kidney Guard - PDF Report Generator
Generates academic/clinical summary reports using ReportLab.
Includes scan metadata, classification outcome, probability breakdown, and research disclaimer.
"""

import io
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as ReportLabImage,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT


def generate_pdf_report(
    scan_record: Dict[str, Any],
    image_bytes: Optional[bytes] = None
) -> bytes:
    """
    Builds a professional PDF report from scan data and returns the PDF as raw bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1e1b4b"),
        alignment=TA_LEFT
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#6366f1")
    )

    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155")
    )

    disclaimer_style = ParagraphStyle(
        "DisclaimerText",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#dc2626"),
        alignment=TA_CENTER
    )

    story = []

    # 1. Header with branding
    story.append(Paragraph("KIDNEY GUARD", title_style))
    story.append(Paragraph("AI-Based Kidney Stone Classification Analysis Report", subtitle_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#6366f1"), spaceAfter=14))

    # 2. Metadata Table
    scan_id = scan_record.get("id", "N/A")
    filename = scan_record.get("filename", "N/A")
    timestamp = scan_record.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    prediction = scan_record.get("prediction", "UNKNOWN")
    confidence = scan_record.get("confidence", 0.0)
    prob_normal = scan_record.get("prob_normal", 0.0)
    prob_stone = scan_record.get("prob_stone", 0.0)
    proc_time = scan_record.get("processing_time_ms", 0.0)
    status = scan_record.get("status", "SUCCESS")

    # Pick color for verdict
    if "STONE" in prediction.upper() and "NO" not in prediction.upper():
        verdict_color = colors.HexColor("#dc2626")  # Red
        verdict_bg = colors.HexColor("#fee2e2")
    elif "NO STONE" in prediction.upper():
        verdict_color = colors.HexColor("#16a34a")  # Green
        verdict_bg = colors.HexColor("#dcfce7")
    else:
        verdict_color = colors.HexColor("#d97706")  # Amber
        verdict_bg = colors.HexColor("#fef3c7")

    meta_data = [
        [Paragraph("<b>Scan ID:</b>", body_style), Paragraph(str(scan_id), body_style),
         Paragraph("<b>Analysis Date:</b>", body_style), Paragraph(str(timestamp), body_style)],
        [Paragraph("<b>Original File:</b>", body_style), Paragraph(str(filename), body_style),
         Paragraph("<b>Inference Time:</b>", body_style), Paragraph(f"{proc_time:.1f} ms", body_style)],
        [Paragraph("<b>Model Architecture:</b>", body_style), Paragraph("YOLOv8 Classification (clean_best.pt)", body_style),
         Paragraph("<b>Validation Status:</b>", body_style), Paragraph(str(status), body_style)]
    ]

    meta_table = Table(meta_data, colWidths=[110, 155, 110, 155])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    # 3. Primary Classification Verdict Banner
    verdict_text = f"<b>CLASSIFICATION VERDICT:</b> {prediction} ({confidence * 100:.2f}% Confidence)"
    verdict_para = Paragraph(f"<font color='{verdict_color.hexval()}'><b>{verdict_text}</b></font>", ParagraphStyle(
        "VerdictPara",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        alignment=TA_CENTER
    ))
    verdict_box = Table([[verdict_para]], colWidths=[530])
    verdict_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), verdict_bg),
        ('BOX', (0, 0), (-1, -1), 1.5, verdict_color),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(verdict_box)
    story.append(Spacer(1, 14))

    # 4. Optional Image Rendering (if bytes provided)
    if image_bytes:
        try:
            img_io = io.BytesIO(image_bytes)
            scan_img = ReportLabImage(img_io, width=220, height=180)
            img_table = Table([[scan_img]], colWidths=[530])
            img_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#020617")),
                ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#334155")),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(Paragraph("Input CT Scan Reference", section_heading))
            story.append(img_table)
            story.append(Spacer(1, 14))
        except Exception:
            pass  # Fall back gracefully if image rendering encounters an issue

    # 5. Class Probabilities Table
    story.append(Paragraph("Class Probability Distribution", section_heading))
    prob_data = [
        [Paragraph("<b>Target Class</b>", body_style), Paragraph("<b>Probability Score</b>", body_style), Paragraph("<b>Interpretation</b>", body_style)],
        [Paragraph("Renal Calculi (Stone)", body_style), Paragraph(f"{prob_stone * 100:.2f}% ({prob_stone:.4f})", body_style),
         Paragraph("Calcification density likelihood", body_style)],
        [Paragraph("Normal Renal Parenchyma", body_style), Paragraph(f"{prob_normal * 100:.2f}% ({prob_normal:.4f})", body_style),
         Paragraph("Unremarkable parenchyma likelihood", body_style)],
    ]
    prob_table = Table(prob_data, colWidths=[170, 160, 200])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#ede9fe")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(prob_table)
    story.append(Spacer(1, 18))

    # 6. Technical Notes
    story.append(Paragraph("Methodological Architecture Notes", section_heading))
    story.append(Paragraph(
        "This evaluation utilizes an Ultralytics YOLOv8 classification backbone trained on axial abdominal CT imaging. "
        "The classification model computes binary categorical probabilities across normalized tensor slices. "
        "Spatial bounding boxes and volume segmentations are not rendered as this network executes pure class-level triage.",
        body_style
    ))
    story.append(Spacer(1, 18))

    # 7. Mandatory Research Disclaimer Box
    disclaimer_html = (
        "<b>RESEARCH PROTOTYPE ONLY — NOT FOR MEDICAL DIAGNOSIS</b><br/>"
        "This software is an engineering academic research prototype developed exclusively for experimental evaluation. "
        "It is not certified by the FDA, CE, or medical authorities as a primary clinical diagnostic device. "
        "Results must be reviewed and interpreted by qualified board-certified radiologists."
    )
    disc_table = Table([[Paragraph(disclaimer_html, disclaimer_style)]], colWidths=[530])
    disc_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#fff1f2")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#f87171")),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
    ]))
    story.append(disc_table)

    doc.build(story)
    return buffer.getvalue()
