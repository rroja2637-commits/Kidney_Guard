"""
Kidney Guard - Model Loader & Inference Engine
Loads the trained YOLOv8 classification model (clean_best.pt) once at startup.
Executes genuine model inference without fabricated bounding boxes or simulated outputs.
"""

from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image
import os
import time
import logging

# Disable Ultralytics background network sync/checks for fast offline execution
os.environ["YOLO_VERBOSE"] = "False"
os.environ["ULTRALYTICS_AUTO_INSTALL"] = "0"

from ultralytics import YOLO

try:
    from ultralytics import settings
    settings.update({"sync": False, "checks": False})
except Exception:
    pass

logger = logging.getLogger("kidney_guard")

# Path to the trained classification weights
BACKEND_DIR = Path(__file__).resolve().parent
MODEL_PATH = BACKEND_DIR / "model" / "clean_best.pt"

# Global cached model instance (loaded only once)
_MODEL_INSTANCE: Optional[YOLO] = None


def load_model() -> YOLO:
    """
    Loads and returns the YOLOv8 classification model instance.
    Cached so it is only loaded into memory once.
    """
    global _MODEL_INSTANCE

    if _MODEL_INSTANCE is not None:
        return _MODEL_INSTANCE

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found at expected location: {MODEL_PATH}. "
            "Please ensure clean_best.pt exists in backend/model/."
        )

    logger.info(f"Loading YOLOv8 classification model from: {MODEL_PATH}")
    _MODEL_INSTANCE = YOLO(str(MODEL_PATH))
    logger.info(f"Model loaded successfully. Task: {getattr(_MODEL_INSTANCE, 'task', 'classify')}, Names: {_MODEL_INSTANCE.names}")
    return _MODEL_INSTANCE


def run_classification_inference(image: Image.Image) -> Dict[str, Any]:
    """
    Runs actual YOLOv8 classification inference on a PIL Image.
    Returns the real predicted class, confidence, class probabilities, and latency.
    
    IMPORTANT: This model is a classification model, NOT an object detection model.
    It returns probabilities for:
      0: normal
      1: stone
    """
    model = load_model()

    start_time = time.perf_counter()

    # Ensure image is in RGB format for YOLO
    rgb_image = image.convert("RGB")

    # Run actual YOLO classification inference
    results = model(rgb_image, verbose=False)
    inference_time_ms = (time.perf_counter() - start_time) * 1000.0

    result = results[0]
    probs = result.probs

    # Extract class index and confidence
    top1_idx = int(probs.top1)
    top1_conf = float(probs.top1conf)

    # Class mapping from the model
    # Model names: {0: 'normal', 1: 'stone'}
    names = model.names
    predicted_label = str(names.get(top1_idx, f"class_{top1_idx}")).lower()

    # Extract individual probabilities
    prob_normal = float(probs.data[0]) if len(probs.data) > 0 else 0.0
    prob_stone = float(probs.data[1]) if len(probs.data) > 1 else 0.0

    # Determine clinical verdict based on actual model classification
    # If confidence is borderline (< 65%), flag as UNCERTAIN RESULT
    if top1_conf < 0.65:
        verdict = "UNCERTAIN RESULT"
        clinical_message = "Model confidence is below definitive threshold. Clinical review recommended."
    elif "stone" in predicted_label:
        verdict = "STONE DETECTED"
        clinical_message = f"Hyperdense calculus features classified with {top1_conf * 100:.2f}% model confidence."
    else:
        verdict = "NO STONE CLASSIFIED"
        clinical_message = f"Normal renal parenchyma classified with {top1_conf * 100:.2f}% model confidence."

    return {
        "verdict": verdict,
        "predicted_class": predicted_label,
        "confidence": top1_conf,
        "prob_normal": prob_normal,
        "prob_stone": prob_stone,
        "class_probabilities": {
            "normal": prob_normal,
            "stone": prob_stone
        },
        "processing_time_ms": inference_time_ms,
        "clinical_message": clinical_message,
        "model_task": "classification",
        "model_file": MODEL_PATH.name
    }
