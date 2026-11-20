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
import json
import hashlib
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
    get_scan_inference_results,
    save_scan_inference_result,
    clear_scan_history,
)
from image_validation import (
    validate_file_metadata,
    decode_and_validate_image,
    inspect_ct_heuristics
)
from model_loader import load_model, run_classification_inference
from sahi_detector import load_yolo_detector, run_stone_detection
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
        logger.info(f"Classification model ready. Task: {getattr(model, 'task', 'classify')}")
    except Exception as e:
        logger.error(f"Failed to load classification model on startup: {e}")

    try:
        detector = load_yolo_detector()
        logger.info(f"Detection model ready. Task: {getattr(detector, 'task', 'detect')}")
    except Exception as e:
        logger.error(f"Failed to load detection model on startup: {e}")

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
    Health check endpoint reporting readiness of the active detection model.
    """
    model_loaded = False
    model_classes = {}
    model_task = "detect"
    model_error = None

    try:
        model = load_yolo_detector()
        model_loaded = True
        model_classes = model.names
        model_task = getattr(model, "task", "detect")
    except Exception as e:
        model_error = str(e)
        logger.warning(f"Detection model health check failed: {e}")

    response = {
        "status": "online",
        "service": "Kidney Guard Medical AI API",
        "model_loaded": model_loaded,
        "model_task": model_task,
        "classes": model_classes,
        "disclaimer": "Research prototype only. Not intended for medical diagnosis."
    }
    if model_error:
        response["model_error"] = model_error
    return response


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
    # Catches non-CT inputs like Excel spreadsheets, office documents, or everyday photographs
    ood_check = inspect_ct_heuristics(pil_image)
    warnings: List[str] = ood_check.get("warnings", [])

    # If the image fails CT validation criteria (e.g. spreadsheet, document, UI screenshot, or color photo)
    if not ood_check.get("is_valid_ct_candidate", True):
        verdict = "UNCERTAIN RESULT"
        status_label = "UNCERTAIN_RESULT"
        confidence = 0.0
        prob_normal = 0.0
        prob_stone = 0.0
        predicted_class = "uncertain"
        clinical_message = (
            "Upload flagged as Out-of-Distribution / Non-CT input. "
            "Calculus classification suppressed to prevent false positive diagnosis. "
            "A valid grayscale abdominal CT scan is required."
        )
        processing_time_ms = (time.perf_counter() - start_total_time) * 1000.0

        # Save thumbnail in uploads cache for audit and PDF report generation
        saved_img_name = f"{scan_id}_{filename}"
        try:
            cached_img_path = UPLOADS_CACHE_DIR / saved_img_name
            thumb = pil_image.copy()
            thumb.thumbnail((400, 400))
            thumb.convert("RGB").save(cached_img_path, format="JPEG", quality=85)
        except Exception as e:
            logger.warning(f"Could not cache thumbnail for flagged scan {scan_id}: {e}")
            saved_img_name = None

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
            image_filename=saved_img_name,
            notes="; ".join(warnings)
        )

        return {
            "scan_id": scan_id,
            "filename": filename,
            "status": status_label,
            "verdict": verdict,
            "predicted_class": predicted_class,
            "confidence": 0.0,
            "class_probabilities": {"normal": 0.0, "stone": 0.0},
            "processing_time_ms": round(processing_time_ms, 2),
            "warnings": warnings,
            "clinical_message": clinical_message,
            "report_download_url": f"/api/report/{scan_id}",
            "disclaimer": "Research prototype only. Not intended for medical diagnosis."
        }

    # Step 4: Run actual YOLOv8 classification inference (In-Distribution CT only)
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

    processing_time_ms = (time.perf_counter() - start_total_time) * 1000.0

    # Save a thumbnail in the uploads cache for PDF report generation
    saved_img_name = f"{scan_id}_{filename}"
    try:
        cached_img_path = UPLOADS_CACHE_DIR / saved_img_name
        thumb = pil_image.copy()
        thumb.thumbnail((400, 400))
        thumb.convert("RGB").save(cached_img_path, format="JPEG", quality=85)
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
        "report_download_url": f"/api/report/{scan_id}",
        "disclaimer": "Research prototype only. Not intended for medical diagnosis."
    }


# ============================================================================
# OBJECT DETECTION & SAHI ENDPOINTS
# ============================================================================

@app.post("/api/detect")
async def detect_stones(
    file: UploadFile = File(...),
    use_sahi: bool = False,
    confidence_threshold: float = 0.25,
    scan_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Genuine YOLOv8 Kidney Stone Detection Endpoint.
    Localizes individual and multiple kidney stones with bounding boxes.
    Supports standard YOLOv8 and SAHI (Slicing Aided Hyper Inference) modes.
    """
    start_total_time = time.perf_counter()

    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to read uploaded file: {str(e)}"
        )

    file_size = len(contents)
    filename = file.filename or "uploaded_scan.jpg"

    # 1. Metadata check
    is_meta_valid, meta_error = validate_file_metadata(filename, file_size)
    if not is_meta_valid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=meta_error
        )

    # 2. Decode image
    is_img_valid, pil_image, img_error = decode_and_validate_image(contents)
    if not is_img_valid or pil_image is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=img_error or "Image decoding failed."
        )

    original_sha256 = hashlib.sha256(contents).hexdigest()
    if scan_id is None:
        is_new_scan = True
        scan_id = "KG-" + str(uuid.uuid4()).split("-")[0].upper()
        existing_results: List[Dict[str, Any]] = []
    else:
        is_new_scan = False
        existing_record = get_scan_by_id(scan_id)
        if not existing_record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Scan record '{scan_id}' not found."
            )
        existing_results = get_scan_inference_results(scan_id)
        if not existing_results:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This scan has no reusable inference session. Start a new scan before adding another method."
            )
        if any(result["original_sha256"] != original_sha256 for result in existing_results):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The uploaded CT image does not match the original image associated with this scan."
            )

    # 3. OOD Heuristic check
    ood_check = inspect_ct_heuristics(pil_image)
    warnings: List[str] = ood_check.get("warnings", [])

    if not ood_check.get("is_valid_ct_candidate", True):
        if not is_new_scan:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The existing scan no longer passes CT image validation; saved method results were left unchanged."
            )
        # Reject non-CT image without hallucinating bounding boxes
        processing_time_ms = (time.perf_counter() - start_total_time) * 1000.0

        add_scan_record(
            scan_id=scan_id,
            filename=filename,
            status="UNCERTAIN_RESULT",
            prediction="UNCERTAIN RESULT",
            confidence=0.0,
            prob_normal=0.0,
            prob_stone=0.0,
            processing_time_ms=processing_time_ms,
            notes="; ".join(warnings)
        )

        return {
            "scan_id": scan_id,
            "filename": filename,
            "status": "UNCERTAIN_RESULT",
            "verdict": "UNCERTAIN RESULT",
            "stone_count": 0,
            "detections": [],
            "inference_mode": "sahi_sliced" if use_sahi else "standard_yolo",
            "confidence": 0.0,
            "processing_time_ms": round(processing_time_ms, 2),
            "warnings": warnings,
            "clinical_message": (
                "Upload flagged as non-CT input (spreadsheet, document, or photo). "
                "Stone localization suppressed to prevent false positive boxes."
            ),
            "report_download_url": f"/api/report/{scan_id}",
            "disclaimer": "Research prototype only. Not intended for medical diagnosis."
        }

    # 4. Run genuine YOLOv8 / SAHI detection
    try:
        det_res = run_stone_detection(
            pil_image,
            confidence_threshold=confidence_threshold,
            use_sahi=use_sahi
        )
    except Exception as e:
        logger.error(f"Detection failed for {filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Detection engine error: {str(e)}"
        )

    processing_time_ms = (time.perf_counter() - start_total_time) * 1000.0

    # Keep one original and separate annotations so either inference can be added later.
    orig_name = f"{scan_id}_original.jpg"
    annot_name = f"{scan_id}_annotated.jpg"
    inference_method = det_res["inference_mode"]
    method_annot_name = f"{scan_id}_{inference_method}_annotated.jpg"
    try:
        original_path = UPLOADS_CACHE_DIR / orig_name
        if not original_path.exists():
            pil_image.convert("RGB").save(original_path, format="JPEG", quality=90)
        det_res["annotated_image"].save(
            UPLOADS_CACHE_DIR / method_annot_name,
            format="JPEG",
            quality=90
        )
        det_res["annotated_image"].save(UPLOADS_CACHE_DIR / annot_name, format="JPEG", quality=90)
    except (OSError, ValueError) as e:
        logger.error(f"Could not save detection images for {scan_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not save scan images for report generation: {str(e)}"
        )

    top_conf = max([d["confidence"] for d in det_res["detections"]], default=0.0)

    # Persist in scan history with localized detections JSON
    detections_json = json.dumps(det_res["detections"])
    timing_info = det_res.get("timing", {})
    if is_new_scan:
        add_scan_record(
            scan_id=scan_id,
            filename=filename,
            status="SUCCESS",
            prediction=det_res["status_label"],
            confidence=top_conf,
            prob_normal=1.0 - top_conf if det_res["stone_count"] > 0 else 1.0,
            prob_stone=top_conf,
            processing_time_ms=det_res["processing_time_ms"],
            image_filename=annot_name,
            notes=f"Detected {det_res['stone_count']} stone(s) via {inference_method}",
            detections_json=detections_json,
            inference_method=inference_method,
            annotated_image_filename=method_annot_name,
            confidence_threshold=confidence_threshold,
            original_sha256=original_sha256,
            inference_time_ms=timing_info.get("inference_ms", 0.0),
            preprocess_time_ms=timing_info.get("preprocess_ms", 0.0),
            postprocess_time_ms=timing_info.get("postprocess_ms", 0.0),
            stone_count=det_res["stone_count"],
            device=timing_info.get("device", "CPU"),
            analysis_status="SUCCESS",
            model_name=det_res.get("model_name"),
            model_version=det_res.get("model_version"),
        )
    else:
        save_scan_inference_result(
            scan_id=scan_id,
            method=inference_method,
            detections_json=detections_json,
            annotated_image_filename=method_annot_name,
            confidence_threshold=confidence_threshold,
            processing_time_ms=det_res["processing_time_ms"],
            original_sha256=original_sha256,
            inference_time_ms=timing_info.get("inference_ms", 0.0),
            preprocess_time_ms=timing_info.get("preprocess_ms", 0.0),
            postprocess_time_ms=timing_info.get("postprocess_ms", 0.0),
            stone_count=det_res["stone_count"],
            device=timing_info.get("device", "CPU"),
            analysis_status="SUCCESS",
            model_name=det_res.get("model_name"),
            model_version=det_res.get("model_version"),
        )
    saved_results = get_scan_inference_results(scan_id)

    all_results_dict = {}
    for r in saved_results:
        try:
            dets = json.loads(r["detections_json"])
        except Exception:
            dets = []
        method_name = r["method"]
        conf_scores = [d.get("confidence", 0.0) for d in dets]
        m_top_conf = max(conf_scores) if conf_scores else 0.0
        m_mean_conf = round(sum(conf_scores) / len(conf_scores), 4) if conf_scores else 0.0
        all_results_dict[method_name] = {
            "method": method_name,
            "model_name": r.get("model_name") or ("YOLOv8n-det" if method_name == "standard_yolo" else "SAHI Sliced Inference (YOLOv8n-det)"),
            "model_version": r.get("model_version") or "1.0",
            "stone_count": r.get("stone_count", len(dets)),
            "detections": dets,
            "top_confidence": round(m_top_conf, 4),
            "mean_confidence": m_mean_conf,
            "confidence_threshold": r.get("confidence_threshold", confidence_threshold),
            "processing_time_ms": r.get("processing_time_ms", 0.0),
            "inference_time_ms": r.get("inference_time_ms", 0.0),
            "preprocess_time_ms": r.get("preprocess_time_ms", 0.0),
            "postprocess_time_ms": r.get("postprocess_time_ms", 0.0),
            "device": r.get("device", "CPU"),
            "analysis_status": r.get("analysis_status", "SUCCESS"),
            "annotated_image_url": f"/api/image/{scan_id}/{method_name}",
        }

    return {
        "scan_id": scan_id,
        "filename": filename,
        "status": "SUCCESS",
        "verdict": det_res["verdict"],
        "status_label": det_res.get("status_label", "Analysis complete"),
        "stone_count": det_res["stone_count"],
        "detections": det_res["detections"],
        "inference_mode": det_res["inference_mode"],
        "model_name": det_res.get("model_name"),
        "model_version": det_res.get("model_version"),
        "inference_methods": [result["method"] for result in saved_results],
        "top_confidence": round(top_conf, 4),
        "mean_confidence": det_res.get("mean_confidence", 0.0),
        "timing": det_res.get("timing", {}),
        "processing_time_ms": det_res["processing_time_ms"],
        "clinical_message": det_res["clinical_message"],
        "original_image_url": f"/api/image/{scan_id}/original",
        "annotated_image_url": f"/api/image/{scan_id}/{inference_method}",
        "yolo_annotated_image_url": f"/api/image/{scan_id}/standard_yolo" if "standard_yolo" in all_results_dict else None,
        "sahi_annotated_image_url": f"/api/image/{scan_id}/sahi_sliced" if "sahi_sliced" in all_results_dict else None,
        "report_download_url": f"/api/report/{scan_id}",
        "all_results": all_results_dict,
        "disclaimer": "Research prototype only. Not intended for medical diagnosis."
    }


@app.get("/api/image/{scan_id}/{img_type}")
def get_scan_image(scan_id: str, img_type: str):
    """Serves the original or annotated image for a given scan."""
    img_type_lower = img_type.lower()
    if img_type_lower in ("original", "orig"):
        filename = f"{scan_id}_original.jpg"
    elif img_type_lower in ("standard_yolo", "yolo"):
        filename = f"{scan_id}_standard_yolo_annotated.jpg"
    elif img_type_lower in ("sahi_sliced", "sahi"):
        filename = f"{scan_id}_sahi_sliced_annotated.jpg"
    elif img_type_lower in ("annotated", "latest"):
        filename = f"{scan_id}_annotated.jpg"
    else:
        filename = f"{scan_id}_{img_type}.jpg"

    file_path = UPLOADS_CACHE_DIR / filename
    if not file_path.exists():
        # Fall back to alternative naming
        if img_type_lower in ("standard_yolo", "yolo") and (UPLOADS_CACHE_DIR / f"{scan_id}_annotated.jpg").exists():
            file_path = UPLOADS_CACHE_DIR / f"{scan_id}_annotated.jpg"
        elif (UPLOADS_CACHE_DIR / f"{scan_id}_original.jpg").exists():
            file_path = UPLOADS_CACHE_DIR / f"{scan_id}_original.jpg"
        else:
            fallback = list(UPLOADS_CACHE_DIR.glob(f"{scan_id}_*"))
            if fallback:
                file_path = fallback[0]
            else:
                raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(str(file_path), media_type="image/jpeg")


@app.post("/api/compare")
async def compare_yolo_sahi(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Executes a side-by-side comparison between Standard YOLOv8 and SAHI Sliced Inference
    on the exact same CT scan to evaluate small-stone detection and latency differences.
    """
    contents = await file.read()
    _, pil_image, _ = decode_and_validate_image(contents)
    if not pil_image:
        raise HTTPException(status_code=400, detail="Invalid image file")

    std_res = run_stone_detection(pil_image, use_sahi=False)
    sahi_res = run_stone_detection(pil_image, use_sahi=True)

    return {
        "filename": file.filename,
        "standard_yolo": {
            "stone_count": std_res["stone_count"],
            "processing_time_ms": std_res["processing_time_ms"],
            "detections": std_res["detections"]
        },
        "sahi_sliced": {
            "stone_count": sahi_res["stone_count"],
            "processing_time_ms": sahi_res["processing_time_ms"],
            "detections": sahi_res["detections"]
        },
        "small_stones_delta": sahi_res["stone_count"] - std_res["stone_count"],
        "latency_overhead_ms": round(sahi_res["processing_time_ms"] - std_res["processing_time_ms"], 2)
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
    Returns a specific scan record by scan_id with structured method results.
    """
    record = get_scan_by_id(scan_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan record '{scan_id}' not found."
        )
    method_results = record.get("method_results", [])
    all_results_dict = {}
    for r in method_results:
        try:
            dets = json.loads(r["detections_json"])
        except Exception:
            dets = []
        method_name = r["method"]
        conf_scores = [d.get("confidence", 0.0) for d in dets]
        m_top_conf = max(conf_scores) if conf_scores else 0.0
        m_mean_conf = round(sum(conf_scores) / len(conf_scores), 4) if conf_scores else 0.0
        all_results_dict[method_name] = {
            "method": method_name,
            "model_name": r.get("model_name") or ("YOLOv8n-det" if method_name == "standard_yolo" else "SAHI Sliced Inference (YOLOv8n-det)"),
            "model_version": r.get("model_version") or "1.0",
            "stone_count": r.get("stone_count", len(dets)),
            "detections": dets,
            "top_confidence": round(m_top_conf, 4),
            "mean_confidence": m_mean_conf,
            "confidence_threshold": r.get("confidence_threshold"),
            "processing_time_ms": r.get("processing_time_ms", 0.0),
            "inference_time_ms": r.get("inference_time_ms", 0.0),
            "preprocess_time_ms": r.get("preprocess_time_ms", 0.0),
            "postprocess_time_ms": r.get("postprocess_time_ms", 0.0),
            "device": r.get("device", "CPU"),
            "analysis_status": r.get("analysis_status", "SUCCESS"),
            "annotated_image_url": f"/api/image/{scan_id}/{method_name}",
        }
    record["all_results"] = all_results_dict
    record["original_image_url"] = f"/api/image/{scan_id}/original"
    record["report_download_url"] = f"/api/report/{scan_id}"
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
    Includes saved original and method-specific inference results.
    """
    record = get_scan_by_id(scan_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cannot generate report: Scan ID '{scan_id}' not found."
        )

    # Attempt to load cached thumbnails if available
    img_bytes = None
    annot_bytes = None

    orig_path = UPLOADS_CACHE_DIR / f"{scan_id}_original.jpg"
    if orig_path.exists():
        try:
            img_bytes = orig_path.read_bytes()
        except Exception as e:
            logger.warning(f"Could not read original image for report {scan_id}: {e}")

    method_results = get_scan_inference_results(scan_id)
    record["method_results"] = method_results
    yolo_annot_bytes = None
    sahi_annot_bytes = None
    for result in method_results:
        method = result["method"]
        detections_key = (
            "yolo_detections_json" if method == "standard_yolo"
            else "sahi_detections_json"
        )
        record[detections_key] = result["detections_json"]
        report_method = "yolo" if method == "standard_yolo" else "sahi"
        record[f"{report_method}_processing_time_ms"] = result["processing_time_ms"]
        record[f"{report_method}_confidence_threshold"] = result["confidence_threshold"]

        annotation_name = result.get("annotated_image_filename")
        if not annotation_name:
            continue
        annotation_path = UPLOADS_CACHE_DIR / annotation_name
        if not annotation_path.exists():
            logger.warning(
                f"Saved {method} annotation is missing for report {scan_id}: {annotation_name}"
            )
            continue
        try:
            if method == "standard_yolo":
                yolo_annot_bytes = annotation_path.read_bytes()
            else:
                sahi_annot_bytes = annotation_path.read_bytes()
        except OSError as e:
            logger.warning(
                f"Could not read saved {method} annotation for report {scan_id}: {e}"
            )

    if not method_results:
        annot_path = UPLOADS_CACHE_DIR / f"{scan_id}_annotated.jpg"
        if annot_path.exists():
            try:
                annot_bytes = annot_path.read_bytes()
            except OSError as e:
                logger.warning(f"Could not read annotated image for report {scan_id}: {e}")

    # Fallback to single image_filename if individual files aren't found
    if not img_bytes and record.get("image_filename"):
        cached_path = UPLOADS_CACHE_DIR / record["image_filename"]
        if cached_path.exists():
            try:
                img_bytes = cached_path.read_bytes()
            except Exception as e:
                logger.warning(f"Could not read cached image for report: {e}")

    try:
        pdf_bytes = generate_pdf_report(
            record,
            image_bytes=img_bytes,
            annotated_image_bytes=annot_bytes,
            yolo_annotated_image_bytes=yolo_annot_bytes,
            sahi_annotated_image_bytes=sahi_annot_bytes,
        )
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
