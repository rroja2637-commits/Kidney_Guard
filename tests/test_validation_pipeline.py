"""
Kidney Guard - End-to-End Validation & Regression Test Suite
Tests:
1. Genuine Normal abdominal CT scan (In-Distribution)
2. Genuine Stone abdominal CT scan (In-Distribution)
3. Excel full-window screenshot (with green header) -> Must be flagged UNCERTAIN_RESULT
4. Excel cells-only screenshot (grayscale spreadsheet) -> Must be flagged UNCERTAIN_RESULT
5. Word document / text page (grayscale document) -> Must be flagged UNCERTAIN_RESULT
6. Color photograph -> Must be flagged UNCERTAIN_RESULT
7. Non-image file (.xlsx format) -> Must be rejected with HTTP 400
8. PDF clinical summary generation for flagged scan -> Must compile with warnings & suppressed probabilities
"""

import os
import sys
import io
import base64
import re
import zlib
from pathlib import Path
from PIL import Image, ImageDraw

# Add backend directory to path
backend_path = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_path))

import main
from image_validation import validate_file_metadata, decode_and_validate_image, inspect_ct_heuristics
from report_generator import generate_pdf_report
from database import init_db, get_scan_history, get_scan_by_id

# FastAPI UploadFile mock
class MockUploadFile:
    def __init__(self, filename: str, content_bytes: bytes):
        self.filename = filename
        self._content = content_bytes
        self.file = io.BytesIO(content_bytes)

    async def read(self) -> bytes:
        return self._content


def create_excel_full_window_bytes() -> bytes:
    """Creates a realistic Excel screenshot with green ribbon and white spreadsheet cells."""
    im = Image.new("RGB", (1000, 700), color=(255, 255, 255))
    d = ImageDraw.Draw(im)
    # Excel green title header
    d.rectangle([(0, 0), (1000, 60)], fill=(16, 124, 65))
    # Formula bar
    d.rectangle([(0, 60), (1000, 95)], fill=(243, 242, 241))
    # Grid lines & cell rows
    for y in range(95, 700, 25):
        d.line([(0, y), (1000, y)], fill=(212, 212, 212))
    for x in range(50, 1000, 80):
        d.line([(x, 95), (x, 700)], fill=(212, 212, 212))
    # Mock text
    for row in range(5):
        d.rectangle([(60 + row*80, 105), (110 + row*80, 115)], fill=(50, 50, 50))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def create_excel_cells_only_bytes() -> bytes:
    """Creates an Excel spreadsheet cropped to only white cells and gray gridlines."""
    im = Image.new("RGB", (800, 600), color=(255, 255, 255))
    d = ImageDraw.Draw(im)
    for y in range(0, 600, 25):
        d.line([(0, y), (800, y)], fill=(212, 212, 212))
    for x in range(0, 800, 80):
        d.line([(x, 0), (x, 600)], fill=(212, 212, 212))
    # Numbers in cells
    for i in range(10):
        d.rectangle([(15, 10 + i*25), (45, 18 + i*25)], fill=(20, 20, 20))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def create_grayscale_document_bytes() -> bytes:
    """Creates a standard white document / PDF page with black text lines."""
    im = Image.new("RGB", (800, 1000), color=(255, 255, 255))
    d = ImageDraw.Draw(im)
    for y in range(60, 940, 22):
        d.line([(60, y), (740, y)], fill=(30, 30, 30))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def create_color_photo_bytes() -> bytes:
    """Creates a colorful non-medical image."""
    im = Image.new("RGB", (600, 600), color=(70, 140, 230))
    d = ImageDraw.Draw(im)
    d.ellipse([(150, 150), (450, 450)], fill=(240, 80, 40))
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    return buf.getvalue()


def extract_pdf_stream_content(pdf_bytes: bytes) -> bytes:
    content_streams = []
    for match in re.finditer(rb"stream\r?\n", pdf_bytes):
        end = pdf_bytes.find(b"endstream", match.end())
        if end < 0:
            continue
        payload = pdf_bytes[match.end():end].strip()
        try:
            encoded = payload if payload.startswith(b"<~") else b"<~" + payload
            content_streams.append(zlib.decompress(base64.a85decode(encoded, adobe=True)))
        except (ValueError, zlib.error):
            continue
    return b"\n".join(content_streams)


async def run_all_tests():
    print("=" * 75)
    print("KIDNEY GUARD - PIPELINE & OOD DEFENSE VALIDATION TEST SUITE")
    print("=" * 75)
    
    init_db()

    dataset_base = Path("dataset/raw/RenSeg-KidneyCT/RenSeg-KidneyCT/RenSeg-KidneyCT")
    norm_dir = dataset_base / "Normal Kidney (Unannotated)"
    stone_dir = dataset_base / "Renal Calculi (Annotated)"

    # -------------------------------------------------------------------------
    # TEST 1: Genuine Normal CT Scan
    # -------------------------------------------------------------------------
    print("Selecting sample Normal CT...", flush=True)
    norm_filename = next(f for f in os.listdir(norm_dir) if f.lower().endswith(".jpg"))
    norm_file_path = norm_dir / norm_filename
    norm_bytes = norm_file_path.read_bytes()
    mock_file = MockUploadFile(norm_filename, norm_bytes)
    
    print("Running predict_scan on Normal CT...", flush=True)
    res1 = await main.predict_scan(mock_file)
    print("\n[TEST 1] Genuine Normal CT Scan:", flush=True)
    print(f"  Verdict: {res1['verdict']}", flush=True)
    print(f"  Confidence: {res1['confidence'] * 100:.2f}%", flush=True)
    print(f"  Probabilities: {res1['class_probabilities']}", flush=True)
    print(f"  Warnings: {res1['warnings']}", flush=True)
    assert res1["verdict"] == "NO STONE CLASSIFIED", f"Expected NO STONE CLASSIFIED, got {res1['verdict']}"
    assert res1["class_probabilities"]["normal"] > 0.90, "Normal probability should be > 0.90"
    assert res1["class_probabilities"]["stone"] < 0.10, "Stone probability should be < 0.10"
    print("  => PASS: Genuine Normal CT correctly classified.", flush=True)

    # -------------------------------------------------------------------------
    # TEST 2: Genuine Stone CT Scan
    # -------------------------------------------------------------------------
    print("Selecting sample Stone CT...", flush=True)
    stone_filename = next(f for f in os.listdir(stone_dir) if f.lower().endswith(".jpg"))
    stone_file_path = stone_dir / stone_filename
    stone_bytes = stone_file_path.read_bytes()
    mock_file = MockUploadFile(stone_filename, stone_bytes)

    print("Running predict_scan on Stone CT...", flush=True)
    res2 = await main.predict_scan(mock_file)
    print("\n[TEST 2] Genuine Stone CT Scan:", flush=True)
    print(f"  Verdict: {res2['verdict']}", flush=True)
    print(f"  Confidence: {res2['confidence'] * 100:.2f}%", flush=True)
    print(f"  Probabilities: {res2['class_probabilities']}", flush=True)
    print(f"  Warnings: {res2['warnings']}", flush=True)
    assert res2["verdict"] == "STONE DETECTED", f"Expected STONE DETECTED, got {res2['verdict']}"
    assert res2["class_probabilities"]["stone"] > 0.90, "Stone probability should be > 0.90"
    assert res2["class_probabilities"]["normal"] < 0.10, "Normal probability should be < 0.10"
    print("  => PASS: Genuine Stone CT correctly classified.", flush=True)

    # -------------------------------------------------------------------------
    # TEST 3: Excel Full Window Screenshot (The Reported Bug)
    # -------------------------------------------------------------------------
    excel_win_bytes = create_excel_full_window_bytes()
    mock_file = MockUploadFile("excel_spreadsheet_window.png", excel_win_bytes)

    res3 = await main.predict_scan(mock_file)
    print("\n[TEST 3] Excel Full-Window Screenshot (User Bug Repro):")
    print(f"  Verdict: {res3['verdict']}")
    print(f"  Status: {res3['status']}")
    print(f"  Confidence: {res3['confidence']}")
    print(f"  Probabilities: {res3['class_probabilities']}")
    print(f"  Warnings: {res3['warnings']}")
    assert res3["verdict"] == "UNCERTAIN RESULT", f"Expected UNCERTAIN RESULT, got {res3['verdict']}"
    assert res3["predicted_class"] == "uncertain", "Predicted class must be uncertain"
    assert res3["confidence"] == 0.0, "Confidence must be 0.0"
    assert res3["class_probabilities"]["stone"] == 0.0, "Stone probability MUST be 0.0 (Suppressed)"
    assert res3["class_probabilities"]["normal"] == 0.0, "Normal probability MUST be 0.0 (Suppressed)"
    assert len(res3["warnings"]) > 0, "Must include explanatory diagnostic warnings"
    print("  => PASS: Excel full-window screenshot correctly rejected with UNCERTAIN_RESULT (Stone: 0.0%).")

    # -------------------------------------------------------------------------
    # TEST 4: Excel Cells-Only Screenshot (Grayscale Table)
    # -------------------------------------------------------------------------
    excel_cells_bytes = create_excel_cells_only_bytes()
    mock_file = MockUploadFile("excel_cropped_cells.png", excel_cells_bytes)

    res4 = await main.predict_scan(mock_file)
    print("\n[TEST 4] Excel Cells-Only Screenshot (Grayscale):")
    print(f"  Verdict: {res4['verdict']}")
    print(f"  Confidence: {res4['confidence']}")
    print(f"  Probabilities: {res4['class_probabilities']}")
    assert res4["verdict"] == "UNCERTAIN RESULT"
    assert res4["class_probabilities"]["stone"] == 0.0
    print("  => PASS: Excel cells-only screenshot correctly rejected with UNCERTAIN_RESULT.")

    # -------------------------------------------------------------------------
    # TEST 5: Word Document / Text Page
    # -------------------------------------------------------------------------
    doc_bytes = create_grayscale_document_bytes()
    mock_file = MockUploadFile("word_document_page.png", doc_bytes)

    res5 = await main.predict_scan(mock_file)
    print("\n[TEST 5] Word Document / Text Page:")
    print(f"  Verdict: {res5['verdict']}")
    print(f"  Confidence: {res5['confidence']}")
    print(f"  Probabilities: {res5['class_probabilities']}")
    assert res5["verdict"] == "UNCERTAIN RESULT"
    assert res5["class_probabilities"]["stone"] == 0.0
    print("  => PASS: Document text page correctly rejected with UNCERTAIN_RESULT.")

    # -------------------------------------------------------------------------
    # TEST 6: Colorful Natural Photo
    # -------------------------------------------------------------------------
    photo_bytes = create_color_photo_bytes()
    mock_file = MockUploadFile("color_photo.jpg", photo_bytes)

    res6 = await main.predict_scan(mock_file)
    print("\n[TEST 6] Colorful Natural Photo:")
    print(f"  Verdict: {res6['verdict']}")
    print(f"  Confidence: {res6['confidence']}")
    print(f"  Probabilities: {res6['class_probabilities']}")
    assert res6["verdict"] == "UNCERTAIN RESULT"
    assert res6["class_probabilities"]["stone"] == 0.0
    print("  => PASS: Colorful photo correctly rejected with UNCERTAIN_RESULT.")

    # -------------------------------------------------------------------------
    # TEST 7: Unsupported File Format Rejection (.xlsx file)
    # -------------------------------------------------------------------------
    mock_file = MockUploadFile("data_sheet.xlsx", b"PK\x03\x04mockexcelcontent")
    try:
        await main.predict_scan(mock_file)
        assert False, "Should have raised HTTPException for .xlsx format"
    except main.HTTPException as he:
        print("\n[TEST 7] Unsupported File Format Rejection (.xlsx):")
        print(f"  HTTP Status: {he.status_code}")
        print(f"  Detail: {he.detail}")
        assert he.status_code == 400
        print("  => PASS: .xlsx file rejected with HTTP 400 Bad Request.")

    # -------------------------------------------------------------------------
    # TEST 8: PDF Report Generation for Flagged Scan
    # -------------------------------------------------------------------------
    scan_id = res3["scan_id"]
    record = get_scan_by_id(scan_id)
    assert record is not None, f"Record for {scan_id} must exist in database"
    
    pdf_bytes = generate_pdf_report(record, image_bytes=excel_win_bytes)
    print("\n[TEST 8] PDF Clinical Report for Flagged Scan:")
    print(f"  PDF Size: {len(pdf_bytes)} bytes")
    print(f"  Magic Bytes: {pdf_bytes[:8]}")
    assert pdf_bytes.startswith(b"%PDF"), "Must be a valid PDF document"
    assert pdf_bytes.rstrip().endswith(b"%%EOF"), "PDF must have a complete trailer"
    report_content = extract_pdf_stream_content(pdf_bytes)
    for expected in (
        b"KIDNEY GUARD",
        b"UNCERTAIN RESULT",
        b"Out-of-distribution",
        b"RESEARCH PROTOTYPE ONLY",
    ):
        assert expected in report_content, f"PDF is missing expected report content: {expected.decode()}"
    print("  => PASS: ReportLab compiled clinical PDF report with rejection advisory.")

    print("\n" + "=" * 75)
    print("ALL 8 VERIFICATION & REGRESSION TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 75)


if __name__ == "__main__":
    import asyncio
    asyncio.run(run_all_tests())
