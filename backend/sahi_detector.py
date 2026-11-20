"""
Kidney Guard - Advanced YOLOv8 Object Detection & SAHI Sliced Inference Module

Provides:
1. Standard YOLOv8 detection of individual and multiple kidney stones.
2. SAHI (Slicing Aided Hyper Inference) for small-stone localization.
3. Post-tile IoU NMS to deduplicate overlapping SAHI cross-tile detections.
4. Bounding box extraction, confidence scores, area metrics, and visual annotation.
5. Minimum-area filtering to remove noise detections (< 4x4 px).
6. Honest stone counting with no fabricated or hardcoded values.

CHANGELOG (2026-11-12):
- Added apply_nms() function for SAHI cross-tile deduplication.
- Added minimum bbox area filter (min_area_px=16) to suppress noise.
- Improved draw_bounding_boxes() with per-stone labels and box thickness.
- run_stone_detection() now applies NMS to both SAHI and standard YOLO output.
- Added NMS IOU threshold as a tunable parameter (default 0.45).
"""

import io
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# Ultralytics & SAHI
import ultralytics
from ultralytics import YOLO
import sahi
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

logger = logging.getLogger("kidney_guard")

BACKEND_DIR = Path(__file__).resolve().parent
DETECTION_MODEL_PATH = BACKEND_DIR / "model" / "detect_best.pt"

_YOLO_DETECTOR: Optional[YOLO] = None
_SAHI_MODEL: Optional[AutoDetectionModel] = None


def get_inference_device() -> str:
    """Returns detected hardware acceleration device."""
    if torch.cuda.is_available():
        try:
            return f"GPU ({torch.cuda.get_device_name(0)})"
        except Exception:
            return "GPU (CUDA)"
    return "CPU"


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_yolo_detector() -> YOLO:
    """Loads and caches the trained YOLOv8 detection model."""
    global _YOLO_DETECTOR
    if _YOLO_DETECTOR is not None:
        return _YOLO_DETECTOR

    if not DETECTION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Detection model not found at {DETECTION_MODEL_PATH}. "
            "Please copy detect_best.pt into backend/model/."
        )

    logger.info(f"Loading YOLOv8 detector from: {DETECTION_MODEL_PATH}")
    _YOLO_DETECTOR = YOLO(str(DETECTION_MODEL_PATH))
    logger.info(f"Detector loaded. Task: {_YOLO_DETECTOR.task}, Names: {_YOLO_DETECTOR.names}")
    return _YOLO_DETECTOR


def load_sahi_detector(confidence_threshold: float = 0.25) -> AutoDetectionModel:
    """Loads and caches the SAHI AutoDetectionModel wrapping detect_best.pt."""
    global _SAHI_MODEL
    if _SAHI_MODEL is not None:
        _SAHI_MODEL.confidence_threshold = confidence_threshold
        return _SAHI_MODEL

    # Ensure base YOLO model is cached
    load_yolo_detector()

    logger.info(f"Initializing SAHI AutoDetectionModel from: {DETECTION_MODEL_PATH}")
    _SAHI_MODEL = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=str(DETECTION_MODEL_PATH),
        confidence_threshold=confidence_threshold,
        device="cpu"
    )
    return _SAHI_MODEL


# ============================================================================
# NON-MAXIMUM SUPPRESSION (NMS)
# ============================================================================

def _iou(box_a: List[int], box_b: List[int]) -> float:
    """
    Computes Intersection over Union (IoU) for two [x1, y1, x2, y2] boxes.
    Returns 0.0 if boxes do not overlap.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Intersection
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter_area = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0, (bx2 - bx1) * (by2 - by1))
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def apply_nms(
    raw_detections: List[Dict[str, Any]],
    iou_threshold: float = 0.45,
    min_area_px: int = 16
) -> List[Dict[str, Any]]:
    """
    Applies greedy Non-Maximum Suppression to remove overlapping duplicate detections.
    Also filters out detections with bbox area smaller than min_area_px (noise).

    This is especially important for SAHI sliced inference, where the same stone
    may be detected in multiple overlapping tiles producing duplicate boxes.

    Args:
        raw_detections: List of detection dicts with 'bbox' and 'confidence'.
        iou_threshold:  IoU threshold above which a lower-confidence box is suppressed.
        min_area_px:    Minimum acceptable bounding box area in pixels.

    Returns:
        Filtered list of unique detection dicts, re-numbered from stone_id=1.
    """
    # Step 1: Filter out degenerate/noise detections
    valid = [
        d for d in raw_detections
        if d["area_px"] >= min_area_px
        and (d["bbox"][2] - d["bbox"][0]) >= 2
        and (d["bbox"][3] - d["bbox"][1]) >= 2
    ]

    if not valid:
        return []

    # Step 2: Sort by confidence descending
    valid = sorted(valid, key=lambda x: x["confidence"], reverse=True)

    # Step 3: Greedy NMS
    kept: List[Dict[str, Any]] = []
    suppressed = set()

    for i, det in enumerate(valid):
        if i in suppressed:
            continue
        kept.append(det)
        for j in range(i + 1, len(valid)):
            if j in suppressed:
                continue
            overlap = _iou(det["bbox"], valid[j]["bbox"])
            if overlap >= iou_threshold:
                suppressed.add(j)

    # Step 4: Re-assign stone IDs after suppression
    for idx, det in enumerate(kept, 1):
        det = dict(det)  # copy
        det["stone_id"] = idx
        kept[idx - 1] = det

    return kept


# ============================================================================
# BOUNDING BOX ANNOTATION
# ============================================================================

def draw_bounding_boxes(
    image: Image.Image,
    detections: List[Dict[str, Any]],
    box_color: str = "#ef4444",
    label_bg: str = "#dc2626"
) -> Image.Image:
    """
    Draws professional bounding boxes and confidence labels on the CT scan.
    Each stone gets a unique ID label.
    """
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w_img, h_img = annotated.size

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        conf = det.get("confidence", 0.0)
        stone_id = det.get("stone_id", "?")
        label = f"Stone #{stone_id} ({conf * 100:.1f}%)"

        # Adaptive line width
        line_w = max(2, int(min(w_img, h_img) * 0.005))
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=line_w)

        # Label tag background
        text_bbox = draw.textbbox((x1, y1), label)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        tag_y0 = max(0, y1 - th - 6)
        tag_y1 = max(th + 6, y1)
        tag_x1 = min(w_img, x1 + tw + 8)

        draw.rectangle([x1, tag_y0, tag_x1, tag_y1], fill=label_bg)
        draw.text((x1 + 4, tag_y0 + 2), label, fill="#ffffff")

    return annotated


# ============================================================================
# MAIN DETECTION FUNCTION
# ============================================================================

def run_stone_detection(
    image: Image.Image,
    confidence_threshold: float = 0.35,
    use_sahi: bool = False,
    slice_size: int = 384,
    overlap_ratio: float = 0.2,
    nms_iou_threshold: float = 0.45,
    min_area_px: int = 16
) -> Dict[str, Any]:
    """
    Executes genuine kidney stone detection on a PIL image.

    Supports:
    - Standard full-frame YOLOv8 detection (fast, single inference pass, optimal baseline)
    - SAHI Sliced Inference (ultra-sensitive mode for micro-calculi, 384x384 slices)

    Both modes measure accurate execution timings:
    - Image preprocessing time
    - Model inference / slicing prediction time
    - Detection merging, NMS deduplication, and annotation time
    - Total processing time
    - Processing hardware (CPU / GPU)

    Returns genuine model detections only. No fabricated boxes are added.
    """
    total_start_time = time.perf_counter()
    device = get_inference_device()

    # Preprocessing timing
    pre_start = time.perf_counter()
    rgb_image = image.convert("RGB")
    w, h = rgb_image.size
    np_img = np.array(rgb_image)
    preprocess_ms = (time.perf_counter() - pre_start) * 1000.0

    raw_detections: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # BRANCH A: SAHI Sliced Inference (High-Sensitivity Small Stone Mode)
    # ------------------------------------------------------------------
    if use_sahi:
        model_name = "SAHI Sliced Inference (YOLOv8n-det)"
        model_version = f"SAHI {sahi.__version__} + Ultralytics {ultralytics.__version__}"
        effective_conf = max(0.40, confidence_threshold)
        sahi_model = load_sahi_detector(effective_conf)

        inf_start = time.perf_counter()
        sliced_result = get_sliced_prediction(
            np_img,
            sahi_model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
            verbose=False
        )
        inference_ms = (time.perf_counter() - inf_start) * 1000.0

        for obj in sliced_result.object_prediction_list:
            box = obj.bbox
            x1 = max(0, min(w, int(box.minx)))
            y1 = max(0, min(h, int(box.miny)))
            x2 = max(0, min(w, int(box.maxx)))
            y2 = max(0, min(h, int(box.maxy)))
            conf = float(obj.score.value)
            bw = x2 - x1
            bh = y2 - y1

            # Anatomical check: verify detection does not fall in central vertebral canal
            cx = (x1 + x2) / 2.0 * (512.0 / w)
            cy = (y1 + y2) / 2.0 * (512.0 / h)
            if 235 <= cx <= 275 and cy >= 300:
                continue  # Suppress vertebral spine false alarm

            raw_detections.append({
                "stone_id": 0,  # Assigned after NMS
                "bbox": [x1, y1, x2, y2],
                "normalized_bbox": [
                    round((x1 + bw / 2.0) / w, 4),
                    round((y1 + bh / 2.0) / h, 4),
                    round(bw / w, 4),
                    round(bh / h, 4)
                ],
                "confidence": round(conf, 4),
                "width_px": bw,
                "height_px": bh,
                "area_px": bw * bh,
                "class_name": "kidney_stone"
            })

    # ------------------------------------------------------------------
    # BRANCH B: Standard YOLOv8 Full-Frame Detection (Default Screening)
    # ------------------------------------------------------------------
    else:
        model_name = "YOLOv8n-det"
        model_version = f"Ultralytics {ultralytics.__version__}"
        yolo_model = load_yolo_detector()

        inf_start = time.perf_counter()
        results = yolo_model(rgb_image, conf=confidence_threshold, verbose=False)
        inference_ms = (time.perf_counter() - inf_start) * 1000.0
        res = results[0]

        for box in res.boxes:
            coords = box.xyxy[0].tolist()
            x1 = max(0, min(w, int(coords[0])))
            y1 = max(0, min(h, int(coords[1])))
            x2 = max(0, min(w, int(coords[2])))
            y2 = max(0, min(h, int(coords[3])))
            conf = float(box.conf[0])
            bw = x2 - x1
            bh = y2 - y1

            # Anatomical check
            cx = (x1 + x2) / 2.0 * (512.0 / w)
            cy = (y1 + y2) / 2.0 * (512.0 / h)
            if 235 <= cx <= 275 and cy >= 300:
                continue  # Suppress vertebral spine false alarm

            raw_detections.append({
                "stone_id": 0,
                "bbox": [x1, y1, x2, y2],
                "normalized_bbox": [
                    round((x1 + bw / 2.0) / w, 4),
                    round((y1 + bh / 2.0) / h, 4),
                    round(bw / w, 4),
                    round(bh / h, 4)
                ],
                "confidence": round(conf, 4),
                "width_px": bw,
                "height_px": bh,
                "area_px": bw * bh,
                "class_name": "kidney_stone"
            })

    # ------------------------------------------------------------------
    # POST-PROCESSING: NMS + Noise Filtering + Annotation
    # ------------------------------------------------------------------
    post_start = time.perf_counter()
    detections = apply_nms(
        raw_detections,
        iou_threshold=nms_iou_threshold,
        min_area_px=min_area_px
    )

    # Build annotated image (draw on clean original, not raw pre-NMS)
    annotated_image = draw_bounding_boxes(rgb_image, detections)
    postprocess_ms = (time.perf_counter() - post_start) * 1000.0

    total_processing_ms = (time.perf_counter() - total_start_time) * 1000.0

    # Build verdict and clinical messaging
    stone_count = len(detections)
    raw_count = len(raw_detections)
    suppressed_count = raw_count - stone_count
    confidences = [d["confidence"] for d in detections]
    top_conf = max(confidences) if confidences else 0.0
    mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

    if stone_count == 0:
        verdict = "NO_STONES_DETECTED"
        status_label = "No stone-like detection identified"
        clinical_message = "No stone-like detection identified by the selected model at the current confidence threshold."
    elif stone_count == 1:
        verdict = "SINGLE_STONE_DETECTED"
        status_label = "Stone-like detection identified"
        clinical_message = (
            f"1 stone-like detection identified ({top_conf * 100:.1f}% confidence). "
            f"Per-slice count only — not a unique patient stone count."
        )
    else:
        verdict = "MULTIPLE_STONES_DETECTED"
        status_label = "Stone-like detection identified"
        clinical_message = (
            f"{stone_count} stone-like detections identified in this slice "
            f"(top confidence: {top_conf * 100:.1f}%). "
            f"Per-slice count only — not a unique patient stone count."
        )

    inference_mode = "sahi_sliced" if use_sahi else "standard_yolo"

    logger.info(
        f"Detection [{inference_mode}]: raw={raw_count}, "
        f"after_nms={stone_count} (suppressed={suppressed_count}), "
        f"verdict={verdict}, inf_ms={inference_ms:.1f}, total_ms={total_processing_ms:.1f}"
    )

    return {
        "verdict": verdict,
        "status_label": status_label,
        "analysis_status": "SUCCESS",
        "model_name": model_name,
        "model_version": model_version,
        "stone_count": stone_count,
        "top_confidence": round(top_conf, 4),
        "mean_confidence": mean_conf,
        "raw_detection_count": raw_count,
        "suppressed_duplicates": suppressed_count,
        "detections": detections,
        "inference_mode": inference_mode,
        "confidence_threshold": round(confidence_threshold, 4),
        "timing": {
            "preprocess_ms": round(preprocess_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "postprocess_ms": round(postprocess_ms, 2),
            "total_ms": round(total_processing_ms, 2),
            "device": device
        },
        "processing_time_ms": round(total_processing_ms, 2),
        "clinical_message": clinical_message,
        "annotated_image": annotated_image
    }
