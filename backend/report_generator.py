"""
Kidney Guard - Professional Clinical PDF Report Generator
Generates clinical-grade AI-assisted kidney CT analysis reports for nephrologists and radiologists.

Report Sections:
1. Report Header: System branding, Scan ID, Generation Date/Time, Status
2. Scan Overview: Original CT image, file metadata, acquisition reference
3. YOLOv8 Analysis: Full-frame detection findings, annotated CT, coordinates, latency metrics
4. SAHI Analysis: Sliced hyper-inference findings, annotated CT, small calculi localization, latency metrics
5. Model Comparison: Side-by-side parameter comparison (detection count, confidence, timings, localization)
6. AI-Generated Observations: Objective technical observations distinguishing AI predictions from confirmed diagnoses
7. Clinical Review Note: Professional neutral disclaimer without warning-style boxes
"""

import io
import json
import logging
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    KeepTogether,
    HRFlowable,
)

logger = logging.getLogger("kidney_guard")

PAGE_WIDTH, PAGE_HEIGHT = letter

# Clinical palette
PRIMARY_NAVY = colors.HexColor("#0f2744")
SECONDARY_NAVY = colors.HexColor("#1e3a8a")
SLATE_TEXT = colors.HexColor("#1e293b")
MUTED_TEXT = colors.HexColor("#64748b")
BORDER_COLOR = colors.HexColor("#cbd5e1")
BG_LIGHT = colors.HexColor("#f8fafc")
BG_HEADER = colors.HexColor("#f1f5f9")
ACCENT_BLUE = colors.HexColor("#2563eb")
ACCENT_TEAL = colors.HexColor("#0f766e")
COLOR_STONE = colors.HexColor("#b45309")
COLOR_NORMAL = colors.HexColor("#047857")


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas that accurately computes and prints the total page count
    ('Page X of Y') and clinical running header/footer.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: List[Dict[str, Any]] = []
        self.scan_id = "N/A"

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_decorations(num_pages)
            super().showPage()
        super().save()

    def _draw_decorations(self, total_pages: int):
        self.saveState()
        # Header (pages after page 1)
        if self._pageNumber > 1:
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(PRIMARY_NAVY)
            self.drawString(36, PAGE_HEIGHT - 28, "KIDNEY GUARD")
            self.setFont("Helvetica", 7.5)
            self.setFillColor(MUTED_TEXT)
            self.drawString(110, PAGE_HEIGHT - 28, "|   AI-Assisted Kidney CT Analysis Report")
            self.drawRightString(PAGE_WIDTH - 36, PAGE_HEIGHT - 28, f"Scan ID: {self.scan_id}")
            self.setStrokeColor(BORDER_COLOR)
            self.setLineWidth(0.6)
            self.line(36, PAGE_HEIGHT - 33, PAGE_WIDTH - 36, PAGE_HEIGHT - 33)

        # Footer (all pages)
        self.setStrokeColor(BORDER_COLOR)
        self.setLineWidth(0.6)
        self.line(36, 36, PAGE_WIDTH - 36, 36)
        self.setFont("Helvetica", 7)
        self.setFillColor(MUTED_TEXT)
        self.drawString(36, 24, "Kidney Guard · AI Nephrolithiasis Analysis Research Prototype · Clinical Review Required")
        self.drawRightString(PAGE_WIDTH - 36, 24, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _get_pil_aspect_image(img_bytes: Optional[bytes], max_width: float, max_height: float) -> Optional[RLImage]:
    """Wraps image bytes into a ReportLab Image respecting bounding box constraints."""
    if not img_bytes:
        return None
    try:
        bio = io.BytesIO(img_bytes)
        pil_img = Image.open(bio)
        orig_w, orig_h = pil_img.size
        aspect = orig_w / float(orig_h)

        if max_width / max_height > aspect:
            fit_h = max_height
            fit_w = fit_h * aspect
        else:
            fit_w = max_width
            fit_h = fit_w / aspect

        bio.seek(0)
        rl_img = RLImage(bio, width=fit_w, height=fit_h)
        return rl_img
    except Exception as e:
        logger.warning(f"Could not load image for PDF: {e}")
        return None


def _parse_detections_json(val: Any) -> List[Dict[str, Any]]:
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return []


def generate_pdf_report(
    scan_record: Dict[str, Any],
    image_bytes: Optional[bytes] = None,
    annotated_image_bytes: Optional[bytes] = None,
    *,
    yolo_annotated_image_bytes: Optional[bytes] = None,
    sahi_annotated_image_bytes: Optional[bytes] = None,
) -> bytes:
    """
    Compiles a comprehensive, professional clinical analysis report into PDF bytes.
    Preserves and renders both YOLOv8 and SAHI results when both are available.
    """
    scan_id = str(scan_record.get("id") or "N/A")
    filename = str(scan_record.get("filename") or "scan_input.jpg")
    timestamp = str(scan_record.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    # Extract method results
    method_results = scan_record.get("method_results", [])
    yolo_result: Optional[Dict[str, Any]] = None
    sahi_result: Optional[Dict[str, Any]] = None

    for m in method_results:
        m_name = m.get("method")
        if m_name == "standard_yolo":
            yolo_result = m
        elif m_name == "sahi_sliced":
            sahi_result = m

    # Fallback checking from top-level keys
    if yolo_result is None and scan_record.get("yolo_detections_json") is not None:
        yolo_result = {
            "method": "standard_yolo",
            "model_name": "YOLOv8n-det",
            "model_version": "Ultralytics 8.x",
            "detections_json": scan_record.get("yolo_detections_json"),
            "processing_time_ms": scan_record.get("yolo_processing_time_ms", 0.0),
            "confidence_threshold": scan_record.get("yolo_confidence_threshold", 0.35),
            "device": scan_record.get("device", "CPU"),
        }

    if sahi_result is None and scan_record.get("sahi_detections_json") is not None:
        sahi_result = {
            "method": "sahi_sliced",
            "model_name": "SAHI Sliced Inference (YOLOv8n-det)",
            "model_version": "SAHI 0.14.0 + Ultralytics 8.x",
            "detections_json": scan_record.get("sahi_detections_json"),
            "processing_time_ms": scan_record.get("sahi_processing_time_ms", 0.0),
            "confidence_threshold": scan_record.get("sahi_confidence_threshold", 0.40),
            "device": scan_record.get("device", "CPU"),
        }

    # If neither method result is partitioned but detections_json exists on record:
    if yolo_result is None and sahi_result is None and scan_record.get("detections_json"):
        inf_mode = str(scan_record.get("inference_method") or scan_record.get("inference_mode") or "").lower()
        active_dict = {
            "method": inf_mode or "standard_yolo",
            "model_name": "SAHI Sliced Inference" if "sahi" in inf_mode else "YOLOv8n-det",
            "model_version": "1.0",
            "detections_json": scan_record.get("detections_json"),
            "processing_time_ms": scan_record.get("processing_time_ms", 0.0),
            "confidence_threshold": scan_record.get("confidence_threshold", 0.35),
            "device": scan_record.get("device", "CPU"),
        }
        if "sahi" in inf_mode:
            sahi_result = active_dict
        else:
            yolo_result = active_dict

    # Assign annotated image bytes
    if not yolo_annotated_image_bytes and yolo_result:
        yolo_annotated_image_bytes = annotated_image_bytes
    if not sahi_annotated_image_bytes and sahi_result and not yolo_result:
        sahi_annotated_image_bytes = annotated_image_bytes

    # Document setup
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=40,
        bottomMargin=46,
    )

    styles = getSampleStyleSheet()

    # Custom paragraph styles
    title_style = ParagraphStyle(
        "DocTitle",
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=PRIMARY_NAVY,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=MUTED_TEXT,
    )
    h2_style = ParagraphStyle(
        "SectionHeading",
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=PRIMARY_NAVY,
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "DocBody",
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=SLATE_TEXT,
    )
    bold_body_style = ParagraphStyle(
        "DocBodyBold",
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=11,
        textColor=SLATE_TEXT,
    )
    table_cell_style = ParagraphStyle(
        "TableCell",
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        textColor=SLATE_TEXT,
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=10,
        textColor=SLATE_TEXT,
    )
    disclaimer_style = ParagraphStyle(
        "ClinicalDisclaimer",
        fontName="Helvetica",
        fontSize=7.5,
        leading=10.5,
        textColor=MUTED_TEXT,
    )

    story: List[Any] = []

    # =========================================================================
    # SECTION 1: REPORT HEADER
    # =========================================================================
    header_table_data = [
        [
            Paragraph("<b>KIDNEY GUARD</b><br/><font size=8.5 color='#64748b'>AI-Assisted Kidney CT Analysis Report</font>", title_style),
            Paragraph(
                f"<b>Scan Reference:</b> {scan_id}<br/>"
                f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>"
                f"<b>Status:</b> Completed (Automated Output)",
                table_cell_style,
            ),
        ]
    ]
    header_table = Table(header_table_data, colWidths=[330, 210])
    header_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(header_table)
    story.append(HRFlowable(width="100%", thickness=1.2, color=SECONDARY_NAVY, spaceBefore=4, spaceAfter=8))

    # =========================================================================
    # SECTION 2: SCAN OVERVIEW
    # =========================================================================
    story.append(Paragraph("1. Scan Overview", h2_style))

    overview_meta = [
        [
            Paragraph("<b>Original File:</b>", table_cell_bold),
            Paragraph(filename, table_cell_style),
            Paragraph("<b>Analysis Date:</b>", table_cell_bold),
            Paragraph(timestamp, table_cell_style),
        ],
        [
            Paragraph("<b>Scan Identifier:</b>", table_cell_bold),
            Paragraph(scan_id, table_cell_style),
            Paragraph("<b>Acquisition Data:</b>", table_cell_bold),
            Paragraph("Not supplied with the uploaded image", table_cell_style),
        ],
    ]
    meta_table = Table(overview_meta, colWidths=[90, 180, 95, 175])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # Render original image preview
    orig_rl_img = _get_pil_aspect_image(image_bytes, max_width=240, max_height=180)
    if orig_rl_img:
        # Place original image alongside quick summary
        yolo_cnt = len(_parse_detections_json(yolo_result.get("detections_json"))) if yolo_result else "Not executed"
        sahi_cnt = len(_parse_detections_json(sahi_result.get("detections_json"))) if sahi_result else "Not executed"

        summary_rows = [
            [Paragraph("<b>Parameter</b>", table_cell_bold), Paragraph("<b>Status / Value</b>", table_cell_bold)],
            [Paragraph("YOLOv8 Detection", table_cell_style), Paragraph(f"{yolo_cnt} calculus/calculi" if isinstance(yolo_cnt, int) else str(yolo_cnt), table_cell_style)],
            [Paragraph("SAHI Sliced Inference", table_cell_style), Paragraph(f"{sahi_cnt} calculus/calculi" if isinstance(sahi_cnt, int) else str(sahi_cnt), table_cell_style)],
            [Paragraph("Image Screening", table_cell_style), Paragraph("Automated heuristic only; not diagnostic", table_cell_style)],
            [Paragraph("Evaluation Scope", table_cell_style), Paragraph("Single uploaded image", table_cell_style)],
        ]
        sum_table = Table(summary_rows, colWidths=[130, 160])
        sum_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BG_HEADER),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))

        img_sum_table = Table([[orig_rl_img, sum_table]], colWidths=[245, 295])
        img_sum_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(img_sum_table)
    else:
        story.append(Paragraph("<i>[Original CT scan preview unavailable in cache]</i>", subtitle_style))

    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 3: YOLOv8 ANALYSIS
    # =========================================================================
    story.append(Paragraph("2. YOLOv8 Full-Frame Detection Analysis", h2_style))

    if yolo_result is not None:
        y_dets = _parse_detections_json(yolo_result.get("detections_json"))
        y_count = len(y_dets)
        y_scores = [float(d.get("confidence", 0.0)) for d in y_dets if d.get("confidence") is not None]
        y_top_conf = max(y_scores) if y_scores else 0.0
        y_mean_conf = sum(y_scores) / len(y_scores) if y_scores else 0.0

        y_inf_time = float(yolo_result.get("inference_time_ms") or 0.0)
        y_pre_time = float(yolo_result.get("preprocess_time_ms") or 0.0)
        y_post_time = float(yolo_result.get("postprocess_time_ms") or 0.0)
        y_tot_time = float(yolo_result.get("processing_time_ms") or 0.0)
        y_thresh = float(yolo_result.get("confidence_threshold") or 0.35)
        y_device = str(yolo_result.get("device") or "CPU")
        y_model_name = str(yolo_result.get("model_name") or "YOLOv8n-det")

        # Telemetry panel
        y_tele_rows = [
            [
                Paragraph("<b>Model Architecture:</b>", table_cell_bold), Paragraph(y_model_name, table_cell_style),
                Paragraph("<b>Detection Status:</b>", table_cell_bold),
                Paragraph(
                    f"<font color='#047857'><b>No stone-like detection identified</b></font>" if y_count == 0
                    else f"<font color='#b45309'><b>{y_count} stone-like detection(s) identified</b></font>",
                    table_cell_style,
                ),
            ],
            [
                Paragraph("<b>Inference Latency:</b>", table_cell_bold), Paragraph(f"{y_inf_time:.1f} ms ({y_device})", table_cell_style),
                Paragraph("<b>Total Pipeline Time:</b>", table_cell_bold), Paragraph(f"{y_tot_time:.1f} ms", table_cell_style),
            ],
            [
                Paragraph("<b>Confidence Threshold:</b>", table_cell_bold), Paragraph(f"{y_thresh:.2f} ({y_thresh*100:.0f}%)", table_cell_style),
                Paragraph("<b>Top / Mean Confidence:</b>", table_cell_bold), Paragraph(f"{y_top_conf*100:.1f}% / {y_mean_conf*100:.1f}%" if y_scores else "N/A", table_cell_style),
            ],
        ]
        y_tele_table = Table(y_tele_rows, colWidths=[105, 165, 105, 165])
        y_tele_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(y_tele_table)
        story.append(Spacer(1, 6))

        # Annotated image & detections table
        y_annot_rl = _get_pil_aspect_image(yolo_annotated_image_bytes, max_width=220, max_height=170)

        # Build table of detections
        if y_dets:
            det_rows = [
                [
                    Paragraph("<b>ID</b>", table_cell_bold),
                    Paragraph("<b>Confidence</b>", table_cell_bold),
                    Paragraph("<b>Bounding Box [x1, y1, x2, y2]</b>", table_cell_bold),
                    Paragraph("<b>Dimensions</b>", table_cell_bold),
                    Paragraph("<b>Area</b>", table_cell_bold),
                ]
            ]
            for idx, d in enumerate(y_dets, 1):
                sid = d.get("stone_id", idx)
                conf = float(d.get("confidence", 0.0))
                bbox = d.get("bbox", [])
                bw = d.get("width_px", bbox[2] - bbox[0] if len(bbox) == 4 else "-")
                bh = d.get("height_px", bbox[3] - bbox[1] if len(bbox) == 4 else "-")
                area = d.get("area_px", (bw * bh) if isinstance(bw, int) and isinstance(bh, int) else "-")
                bbox_str = f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]" if len(bbox) == 4 else str(bbox)

                det_rows.append([
                    Paragraph(f"#{sid}", table_cell_style),
                    Paragraph(f"<b>{conf*100:.1f}%</b>", table_cell_style),
                    Paragraph(bbox_str, table_cell_style),
                    Paragraph(f"{bw} × {bh} px", table_cell_style),
                    Paragraph(f"{area} px²", table_cell_style),
                ])

            det_subtable = Table(det_rows, colWidths=[28, 65, 115, 60, 52])
            det_subtable.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), BG_HEADER),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]))
        else:
            det_subtable = Table(
                [[Paragraph("<i>No stone-like detection identified by YOLOv8 at the current confidence threshold.</i>", table_cell_style)]],
                colWidths=[320]
            )
            det_subtable.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]))

        if y_annot_rl:
            y_annot_card = Table([[y_annot_rl, det_subtable]], colWidths=[225, 315])
            y_annot_card.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]))
            story.append(y_annot_card)
        else:
            story.append(det_subtable)

    else:
        # YOLOv8 was not executed
        not_run_p = Table(
            [[Paragraph("<b>YOLOv8 Analysis Not Performed:</b> This model was not selected or executed for the current scan session.", table_cell_style)]],
            colWidths=[540]
        )
        not_run_p.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(not_run_p)

    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 4: SAHI ANALYSIS
    # =========================================================================
    story.append(Paragraph("3. SAHI Sliced Hyper-Inference Analysis", h2_style))

    if sahi_result is not None:
        s_dets = _parse_detections_json(sahi_result.get("detections_json"))
        s_count = len(s_dets)
        s_scores = [float(d.get("confidence", 0.0)) for d in s_dets if d.get("confidence") is not None]
        s_top_conf = max(s_scores) if s_scores else 0.0
        s_mean_conf = sum(s_scores) / len(s_scores) if s_scores else 0.0

        s_inf_time = float(sahi_result.get("inference_time_ms") or 0.0)
        s_tot_time = float(sahi_result.get("processing_time_ms") or 0.0)
        s_thresh = float(sahi_result.get("confidence_threshold") or 0.40)
        s_device = str(sahi_result.get("device") or "CPU")
        s_model_name = str(sahi_result.get("model_name") or "SAHI Sliced Inference (YOLOv8n-det)")

        # Telemetry panel
        s_tele_rows = [
            [
                Paragraph("<b>Inference Engine:</b>", table_cell_bold), Paragraph(s_model_name, table_cell_style),
                Paragraph("<b>Detection Status:</b>", table_cell_bold),
                Paragraph(
                    f"<font color='#047857'><b>No stone-like detection identified</b></font>" if s_count == 0
                    else f"<font color='#b45309'><b>{s_count} stone-like detection(s) identified</b></font>",
                    table_cell_style,
                ),
            ],
            [
                Paragraph("<b>Slicing Latency:</b>", table_cell_bold), Paragraph(f"{s_inf_time:.1f} ms ({s_device})", table_cell_style),
                Paragraph("<b>Total Slicing Pipeline:</b>", table_cell_bold), Paragraph(f"{s_tot_time:.1f} ms", table_cell_style),
            ],
            [
                Paragraph("<b>Tile Slicing Geometry:</b>", table_cell_bold), Paragraph("384×384 px (20% overlap)", table_cell_style),
                Paragraph("<b>Top / Mean Confidence:</b>", table_cell_bold), Paragraph(f"{s_top_conf*100:.1f}% / {s_mean_conf*100:.1f}%" if s_scores else "N/A", table_cell_style),
            ],
        ]
        s_tele_table = Table(s_tele_rows, colWidths=[105, 165, 105, 165])
        s_tele_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(s_tele_table)
        story.append(Spacer(1, 6))

        # Annotated image & detections table
        s_annot_rl = _get_pil_aspect_image(sahi_annotated_image_bytes, max_width=220, max_height=170)

        if s_dets:
            det_rows = [
                [
                    Paragraph("<b>ID</b>", table_cell_bold),
                    Paragraph("<b>Confidence</b>", table_cell_bold),
                    Paragraph("<b>Bounding Box [x1, y1, x2, y2]</b>", table_cell_bold),
                    Paragraph("<b>Dimensions</b>", table_cell_bold),
                    Paragraph("<b>Area</b>", table_cell_bold),
                ]
            ]
            for idx, d in enumerate(s_dets, 1):
                sid = d.get("stone_id", idx)
                conf = float(d.get("confidence", 0.0))
                bbox = d.get("bbox", [])
                bw = d.get("width_px", bbox[2] - bbox[0] if len(bbox) == 4 else "-")
                bh = d.get("height_px", bbox[3] - bbox[1] if len(bbox) == 4 else "-")
                area = d.get("area_px", (bw * bh) if isinstance(bw, int) and isinstance(bh, int) else "-")
                bbox_str = f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]" if len(bbox) == 4 else str(bbox)

                det_rows.append([
                    Paragraph(f"#{sid}", table_cell_style),
                    Paragraph(f"<b>{conf*100:.1f}%</b>", table_cell_style),
                    Paragraph(bbox_str, table_cell_style),
                    Paragraph(f"{bw} × {bh} px", table_cell_style),
                    Paragraph(f"{area} px²", table_cell_style),
                ])

            sahi_subtable = Table(det_rows, colWidths=[28, 65, 115, 60, 52])
            sahi_subtable.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), BG_HEADER),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]))
        else:
            sahi_subtable = Table(
                [[Paragraph("<i>No stone-like detection identified by SAHI at the current confidence threshold.</i>", table_cell_style)]],
                colWidths=[320]
            )
            sahi_subtable.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]))

        if s_annot_rl:
            s_annot_card = Table([[s_annot_rl, sahi_subtable]], colWidths=[225, 315])
            s_annot_card.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]))
            story.append(s_annot_card)
        else:
            story.append(sahi_subtable)

    else:
        # SAHI was not executed
        not_run_p = Table(
            [[Paragraph("<b>SAHI Sliced Inference Not Performed:</b> This model was not selected or executed for the current scan session.", table_cell_style)]],
            colWidths=[540]
        )
        not_run_p.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(not_run_p)

    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 5: MODEL COMPARISON
    # =========================================================================
    story.append(Paragraph("4. Model Comparison (YOLOv8 vs. SAHI)", h2_style))

    if yolo_result is not None and sahi_result is not None:
        y_count = len(_parse_detections_json(yolo_result.get("detections_json")))
        s_count = len(_parse_detections_json(sahi_result.get("detections_json")))
        delta_count = s_count - y_count

        y_top = f"{y_top_conf*100:.1f}%" if y_scores else "N/A"
        s_top = f"{s_top_conf*100:.1f}%" if s_scores else "N/A"

        y_time = f"{float(yolo_result.get('inference_time_ms') or 0.0):.1f} ms"
        s_time = f"{float(sahi_result.get('inference_time_ms') or 0.0):.1f} ms"

        time_delta_ms = float(sahi_result.get('inference_time_ms') or 0.0) - float(yolo_result.get('inference_time_ms') or 0.0)

        comp_rows = [
            [
                Paragraph("<b>Parameter</b>", table_cell_bold),
                Paragraph("<b>YOLOv8 (Full-Frame)</b>", table_cell_bold),
                Paragraph("<b>SAHI (Sliced Inference)</b>", table_cell_bold),
                Paragraph("<b>Comparison Observation</b>", table_cell_bold),
            ],
            [
                Paragraph("Detection count", table_cell_style),
                Paragraph(f"<b>{y_count}</b> calculi", table_cell_style),
                Paragraph(f"<b>{s_count}</b> calculi", table_cell_style),
                Paragraph(
                    f"SAHI localized {abs(delta_count)} additional calculus/calculi" if delta_count > 0
                    else f"YOLOv8 localized {abs(delta_count)} more detection(s)" if delta_count < 0
                    else "Identical detection count between both models",
                    table_cell_style,
                ),
            ],
            [
                Paragraph("Top confidence", table_cell_style),
                Paragraph(y_top, table_cell_style),
                Paragraph(s_top, table_cell_style),
                Paragraph(f"Confidence score delta: {(s_top_conf - y_top_conf)*100:+.1f}%" if (y_scores and s_scores) else "Comparable based on detected instances", table_cell_style),
            ],
            [
                Paragraph("Inference latency", table_cell_style),
                Paragraph(y_time, table_cell_style),
                Paragraph(s_time, table_cell_style),
                Paragraph(f"Slicing computational overhead: +{time_delta_ms:.1f} ms" if time_delta_ms > 0 else "Comparable runtime", table_cell_style),
            ],
            [
                Paragraph("Localization sensitivity", table_cell_style),
                Paragraph("Optimized for prominent stones", table_cell_style),
                Paragraph("Enhanced sensitivity for sub-cm calculi", table_cell_style),
                Paragraph("SAHI tiles allow localized feature magnification", table_cell_style),
            ],
        ]
        comp_table = Table(comp_rows, colWidths=[105, 115, 120, 200])
        comp_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BG_HEADER),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(comp_table)
    else:
        single_msg = (
            "Cross-model comparison requires executing both YOLOv8 and SAHI on the same original CT scan. "
            "Execute the remaining model in the Kidney Guard workspace to activate side-by-side comparison."
        )
        comp_notice = Table([[Paragraph(f"<i>{single_msg}</i>", table_cell_style)]], colWidths=[540])
        comp_notice.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(comp_notice)

    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 6: AI-GENERATED OBSERVATIONS
    # =========================================================================
    story.append(Paragraph("5. AI-Generated Technical Observations", h2_style))

    observations: List[str] = []
    if yolo_result and sahi_result:
        y_c = len(_parse_detections_json(yolo_result.get("detections_json")))
        s_c = len(_parse_detections_json(sahi_result.get("detections_json")))
        if s_c > y_c:
            observations.append(
                f"Standard YOLOv8 returned {y_c} candidate detection(s); SAHI returned {s_c}. "
                f"The observed count difference is {s_c - y_c}; it does not establish improved accuracy."
            )
        elif s_c == y_c and s_c > 0:
            observations.append(
                f"Both standard YOLOv8 and SAHI returned {s_c} candidate detection(s). "
                "Equal counts do not establish spatial agreement or diagnostic accuracy."
            )
        elif s_c == 0 and y_c == 0:
            observations.append(
                "Standard YOLOv8 and SAHI both returned zero candidate detections at their configured thresholds. "
                "A zero result does not establish the absence of a finding."
            )
        else:
            observations.append(
                f"Standard YOLOv8 returned {y_c} candidate detection(s); SAHI returned {s_c}. "
                f"The observed count difference is {y_c - s_c}; it does not establish improved accuracy."
            )
    elif yolo_result:
        y_c = len(_parse_detections_json(yolo_result.get("detections_json")))
        observations.append(
            f"YOLOv8 full-frame inference returned {y_c} candidate detection(s). SAHI was not performed."
        )
    elif sahi_result:
        s_c = len(_parse_detections_json(sahi_result.get("detections_json")))
        observations.append(
            f"SAHI sliced inference returned {s_c} candidate detection(s). Standard YOLOv8 was not performed."
        )

    observations.append(
        "These model-generated candidates are limited to the uploaded image and do not establish a medical finding "
        "or a unique patient-level stone count."
    )

    obs_text = "<br/><br/>".join([f"• {obs}" for obs in observations])
    obs_panel = Table([[Paragraph(obs_text, body_style)]], colWidths=[540])
    obs_panel.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(obs_panel)

    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 7: CLINICAL REVIEW NOTE (CLEAN PROFESSIONAL DISCLAIMER)
    # =========================================================================
    story.append(Paragraph("6. Clinical Review Note", h2_style))

    disclaimer_text = (
        "<b>CLINICAL NOTICE:</b> This report contains AI-generated research outputs and is intended to support further review. "
        "It is not a confirmed medical diagnosis. All findings must be independently reviewed by a qualified radiologist or medical professional."
    )
    story.append(Paragraph(disclaimer_text, disclaimer_style))

    # Build PDF with two-pass NumberedCanvas
    def _canvas_factory(*args, **kwargs):
        nc = NumberedCanvas(*args, **kwargs)
        nc.scan_id = scan_id
        return nc

    doc.build(story, canvasmaker=_canvas_factory)
    return buffer.getvalue()
