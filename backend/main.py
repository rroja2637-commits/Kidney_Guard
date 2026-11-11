"""
Kidney Guard - FastAPI Main Application
Provides REST endpoints for Kidney Stone Classification using YOLOv8:
- GET /                     -> Serves the Kidney Guard frontend dashboard
- GET /api/health           -> Health check and model readiness
- POST /api/predict         -> Real YOLOv8 classification inference with input validation
- GET /api/history          -> Retrieves past scan records from SQLite
- GET /api/history/{scan_id}-> Retrieves a specific scan record
- DELETE /api/history       -> Clears the scan history log
- GET /api/report/{scan_id} -> Generates and downloads a ReportLab PDF clinical summary
"""

import os
import uuid
import time
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, File, UploadFile, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse

# Internal module imports
from database import (
    init_db,
    add_scan_record,
    get_scan_history,
    get_scan_by_id,
    clear_scan_history
)
from image_validation import (
    validate_file_metadata,
    decode_and_validate_image,
    inspect_ct_heuristics
)
from model_loader import load_model, run_classification_inference
from report_generator import generate_pdf_report

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("kidney_guard")

# Directories
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
UPLOADS_CACHE_DIR = BACKEND_DIR / "uploads"
UPLOADS_CACHE_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager:
    1. Initializes SQLite database.
    2. Loads the YOLOv8 classification model into memory once at startup.
    """
    logger.info("Initializing Kidney Guard backend...")
    init_db()
    logger.info("Database schema initialized.")

    try:
        model = load_model()
        logger.info(f"Model ready. Task: {getattr(model, 'task', 'classify')}")
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")

    yield

    logger.info("Shutting down Kidney Guard backend.")


app = FastAPI(
    title="Kidney Guard - AI Kidney Stone Classification API",
    description="Academic research prototype using YOLOv8 classification for nephrolithiasis triage.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Configuration
# Allows requests from local development servers (e.g., Live Server on 5500, Vite, React)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """
    Health check endpoint returning system status and model readiness.
    """
    model_loaded = False
    model_classes = {}
    model_task = "classify"

    try:
        model = load_model()
        model_loaded = True
        model_classes = model.names
        model_task = getattr(model, "task", "classify")
    except Exception as e:
        logger.warning(f"Health check model load warning: {e}")

    return {
        "status": "online",
        "service": "Kidney Guard Medical AI API",
        "model_loaded": model_loaded,
        "model_task": model_task,
        "classes": model_classes,
        "disclaimer": "Research prototype only. Not intended for medical diagnosis."
    }


@app.post("/api/predict")
async def predict_scan(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Prediction endpoint:
    1. Validates file extension, size, and image decode integrity.
    2. Runs out-of-distribution (OOD) heuristics to identify non-CT inputs (e.g. Excel screenshots).
    3. Runs YOLOv8 classification inference.
    4. Records the result in the SQLite database.
    5. Returns genuine model prediction, confidence, and class probabilities.
    """
    start_total_time = time.perf_counter()

    # Read uploaded file bytes
    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to read uploaded file: {str(e)}"
        )

    file_size = len(contents)
    filename = file.filename or "uploaded_scan.jpg"

    # Step 1: Validate file metadata (extension and size)
    is_meta_valid, meta_error = validate_file_metadata(filename, file_size)
    if not is_meta_valid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=meta_error
        )

    # Step 2: Decode and verify image integrity with Pillow
    is_img_valid, pil_image, img_error = decode_and_validate_image(contents)
    if not is_img_valid or pil_image is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=img_error or "Image decoding failed. Unsupported or corrupt image format."
        )

    scan_id = "KG-" + str(uuid.uuid4()).split("-")[0].upper()

    # Step 3: Out-of-Distribution (OOD) heuristic analysis
    # Catches non-CT inputs like Excel spreadsheets or colorful everyday photographs
    ood_check = inspect_ct_heuristics(pil_image)
    warnings: List[str] = ood_check.get("warnings", [])

    # If the image strongly resembles a non-CT document or screenshot (e.g. bright white Excel sheet)
    if ood_check.get("is_bright_border") and ood_check.get("is_high_color"):
        verdict = "INVALID IMAGE"
        status_label = "REJECTED_NON_CT"
        confidence = 0.0
        prob_normal = 0.0
        prob_stone = 0.0
        clinical_message = "Rejected: Upload does not match abdominal CT imaging characteristics (detected spreadsheet or color document)."
        processing_time_ms = (time.perf_counter() - start_total_time) * 1000.0

        # Save record of rejected scan to history
        add_scan_record(
            scan_id=scan_id,
            filename=filename,
            status=status_label,
            prediction=verdict,
            confidence=confidence,
            prob_normal=prob_normal,
            prob_stone=prob_stone,
            processing_time_ms=processing_time_ms,
            notes="; ".join(warnings)
        )

        return {
            "scan_id": scan_id,
            "filename": filename,
            "status": status_label,
            "verdict": verdict,
            "predicted_class": "invalid",
            "confidence": 0.0,
            "class_probabilities": {"normal": 0.0, "stone": 0.0},
            "processing_time_ms": round(processing_time_ms, 2),
            "warnings": warnings,
            "clinical_message": clinical_message,
            "disclaimer": "Research prototype only. Not intended for medical diagnosis."
        }

    # Step 4: Run actual YOLOv8 classification inference
    try:
        inf_result = run_classification_inference(pil_image)
    except Exception as e:
        logger.error(f"Inference error for {filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Neural network inference execution failed: {str(e)}"
        )

    verdict = inf_result["verdict"]
    confidence = inf_result["confidence"]
    prob_normal = inf_result["prob_normal"]
    prob_stone = inf_result["prob_stone"]
    status_label = "SUCCESS"

    # If heuristic check raised a warning (e.g. non-grayscale photo or bright borders), annotate it
    if ood_check.get("suspected_non_ct"):
        status_label = "UNCERTAIN"
        verdict = "UNCERTAIN RESULT"
        warnings.append("Image does not fully match typical grayscale KUB CT scan parameters. Verify scan modality.")

    processing_time_ms = (time.perf_counter() - start_total_time) * 1000.0

    # Save a thumbnail in the uploads cache for PDF report generation
    saved_img_name = f"{scan_id}_{filename}"
    try:
        cached_img_path = UPLOADS_CACHE_DIR / saved_img_name
        pil_image.thumbnail((400, 400))
        pil_image.save(cached_img_path, format="JPEG", quality=85)
    except Exception as e:
        logger.warning(f"Could not cache thumbnail for {scan_id}: {e}")
        saved_img_name = None

    # Step 5: Save record to SQLite database
    add_scan_record(
        scan_id=scan_id,
        filename=filename,
        status=status_label,
        prediction=verdict,
        confidence=confidence,
        prob_normal=prob_normal,
        prob_stone=prob_stone,
        processing_time_ms=processing_time_ms,
        image_filename=saved_img_name,
        notes="; ".join(warnings) if warnings else None
    )

    return {
        "scan_id": scan_id,
        "filename": filename,
        "status": status_label,
        "verdict": verdict,
        "predicted_class": inf_result["predicted_class"],
        "confidence": round(confidence, 4),
        "class_probabilities": {
            "normal": round(prob_normal, 4),
            "stone": round(prob_stone, 4)
        },
        "processing_time_ms": round(processing_time_ms, 2),
        "warnings": warnings,
        "clinical_message": inf_result["clinical_message"],
        "disclaimer": "Research prototype only. Not intended for medical diagnosis."
    }


@app.get("/api/history")
def get_history(limit: int = 50) -> Dict[str, Any]:
    """
    Returns the scan history list from the SQLite database.
    """
    scans = get_scan_history(limit=limit)
    return {
        "total": len(scans),
        "scans": scans
    }


@app.get("/api/history/{scan_id}")
def get_scan(scan_id: str) -> Dict[str, Any]:
    """
    Returns a specific scan record by scan_id.
    """
    record = get_scan_by_id(scan_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan record '{scan_id}' not found."
        )
    return record


@app.delete("/api/history")
def clear_history() -> Dict[str, Any]:
    """
    Clears all scan history entries from the SQLite database.
    """
    count = clear_scan_history()
    return {
        "status": "success",
        "deleted_count": count,
        "message": f"Successfully cleared {count} scan records."
    }


@app.get("/api/report/{scan_id}")
def download_pdf_report(scan_id: str) -> Response:
    """
    Generates and returns a downloadable PDF report for a given scan record.
    """
    record = get_scan_by_id(scan_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cannot generate report: Scan ID '{scan_id}' not found."
        )

    # Attempt to load cached thumbnail if available
    img_bytes = None
    if record.get("image_filename"):
        cached_path = UPLOADS_CACHE_DIR / record["image_filename"]
        if cached_path.exists():
            try:
                img_bytes = cached_path.read_bytes()
            except Exception as e:
                logger.warning(f"Could not read cached image for report: {e}")

    try:
        pdf_bytes = generate_pdf_report(record, image_bytes=img_bytes)
    except Exception as e:
        logger.error(f"PDF generation failed for {scan_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"PDF report generation failed: {str(e)}"
        )

    headers = {
        "Content-Disposition": f'attachment; filename="KidneyGuard_Report_{scan_id}.pdf"'
    }
    return Response(content=pdf_bytes, media_type="application/pdf", headers=headers)


# ============================================================================
# STATIC FRONTEND SERVING
# Serves the existing frontend dashboard directly from FastAPI
# ============================================================================

if FRONTEND_DIR.exists():
    @app.get("/", response_class=HTMLResponse)
    def serve_frontend_index():
        """Serves index.html at root URL."""
        index_path = FRONTEND_DIR / "index.html"
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

    @app.get("/style.css")
    def serve_style_css():
        css_path = FRONTEND_DIR / "style.css"
        return Response(content=css_path.read_text(encoding="utf-8"), media_type="text/css")

    @app.get("/script.js")
    def serve_script_js():
        js_path = FRONTEND_DIR / "script.js"
        return Response(content=js_path.read_text(encoding="utf-8"), media_type="application/javascript")

    # Mount remaining frontend static assets
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend_static")
