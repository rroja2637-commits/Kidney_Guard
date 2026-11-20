"""
Kidney Guard - Image Validation Module
Provides multi-stage validation for uploaded medical scans:
1. File extension and format check (JPG, JPEG, PNG, WEBP).
2. Image content decode & integrity verification using Pillow.
3. Out-of-Distribution (OOD) heuristic checks to identify non-CT inputs (e.g., Excel screenshots, color photos).
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List
import io
import numpy as np
from PIL import Image, ImageStat

# Allowed image extensions (case-insensitive)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Maximum allowed file size: 15 MB
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024

# Minimum and maximum reasonable image dimensions
MIN_DIMENSION = 32
MAX_DIMENSION = 8192


def validate_file_metadata(filename: str, file_size: int) -> Tuple[bool, Optional[str]]:
    """
    Validates file extension and size limits.
    Returns (is_valid, error_message).
    """
    if not filename:
        return False, "No filename provided."

    ext = Path(filename).suffix.lower()
    if not ext:
        return False, f"File '{filename}' has no extension. Accepted formats: JPG, JPEG, PNG, WEBP."

    if ext not in ALLOWED_EXTENSIONS:
        # Provide specific helpful feedback for common non-medical uploads
        if ext in {".xlsx", ".xls", ".xlsm"}:
            return False, f"Rejected Excel spreadsheet '{filename}'. Only medical image scans (JPG, JPEG, PNG, WEBP) are supported."
        elif ext == ".csv":
            return False, f"Rejected CSV data file '{filename}'. Only medical image scans are supported."
        elif ext == ".pdf":
            return False, f"Rejected PDF document '{filename}'. Please export your CT slice as a JPG or PNG image."
        elif ext in {".docx", ".doc"}:
            return False, f"Rejected Word document '{filename}'. Only medical image scans are supported."
        else:
            return False, f"Unsupported file type '{ext}'. Accepted formats: JPG, JPEG, PNG, WEBP."

    if file_size > MAX_FILE_SIZE_BYTES:
        mb = file_size / (1024 * 1024)
        return False, f"File size ({mb:.1f} MB) exceeds maximum allowed limit (15 MB)."

    if file_size == 0:
        return False, "Uploaded file is empty (0 bytes)."

    return True, None


def decode_and_validate_image(file_bytes: bytes) -> Tuple[bool, Optional[Image.Image], Optional[str]]:
    """
    Attempts to decode raw bytes into a valid PIL Image.
    Verifies that the image is not corrupt and satisfies dimension requirements.
    Returns (is_valid, PIL_Image, error_message).
    """
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()  # Force decode all image data to detect corruption early
    except Exception as e:
        return False, None, f"Failed to decode image. The file may be corrupt or not a valid image: {str(e)}"

    width, height = image.size
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        return False, None, f"Image resolution ({width}x{height}) is too small for clinical classification (minimum {MIN_DIMENSION}x{MIN_DIMENSION})."

    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        return False, None, f"Image resolution ({width}x{height}) exceeds maximum supported dimensions ({MAX_DIMENSION}x{MAX_DIMENSION})."

    return True, image, None


def inspect_ct_heuristics(image: Image.Image) -> Dict[str, Any]:
    """
    Inspects image characteristics to detect Out-of-Distribution (OOD) inputs,
    such as Excel spreadsheets, office documents, UI screenshots, or everyday photographs.

    Medical CT Domain Characteristics:
    - Grayscale pixel values: Axial/coronal abdominal CT scans are single-channel / grayscale.
      Inter-channel RGB difference is near zero (< 1.0).
    - Dark scanner background: Scans have an elliptical patient silhouette surrounded
      by black air/scanner margins (border mean intensity < 50, dark fraction > 25%).
    - Low inverted white fraction: Documents/spreadsheets have large white regions (> 20%),
      whereas CT scans only show white for small cortical bone or calculus pixels (< 15%).

    Returns a diagnostic report dictionary with decision flags and explanatory warnings.
    """
    rgb_image = image.convert("RGB")
    arr = np.array(rgb_image, dtype=np.float32)
    h, w, _ = arr.shape

    # 1. Color divergence check: mean per-pixel inter-channel distance
    # For genuine CT (grayscale), R = G = B, so color_diff is < 0.2
    color_diff = float(np.mean(
        np.abs(arr[:, :, 0] - arr[:, :, 1]) +
        np.abs(arr[:, :, 1] - arr[:, :, 2]) +
        np.abs(arr[:, :, 2] - arr[:, :, 0])
    ))

    # 2. Border & corner luminance check:
    # Sample outer 5% margins on all four sides
    bw = max(2, int(w * 0.05))
    bh = max(2, int(h * 0.05))
    top = arr[:bh, :, :]
    bot = arr[-bh:, :, :]
    left = arr[:, :bw, :]
    right = arr[:, -bw:, :]
    border_pixels = np.concatenate([
        top.reshape(-1, 3),
        bot.reshape(-1, 3),
        left.reshape(-1, 3),
        right.reshape(-1, 3)
    ], axis=0)
    border_mean = float(np.mean(border_pixels))

    # Check the 4 corner patches individually
    corners = [
        float(np.mean(arr[:bh, :bw, :])),
        float(np.mean(arr[:bh, -bw:, :])),
        float(np.mean(arr[-bh:, :bw, :])),
        float(np.mean(arr[-bh:, -bw:, :]))
    ]
    max_corner = float(max(corners))

    # 3. Overall intensity distribution
    gray = np.mean(arr, axis=2)
    img_mean = float(np.mean(gray))
    dark_frac = float(np.mean(gray < 35.0))   # CT air/scanner background (< 35)
    bright_frac = float(np.mean(gray > 215.0)) # White page/cell background (> 215)

    # Decision heuristics
    warning_reasons: List[str] = []

    # Heuristic A: Color saturation
    is_high_color = color_diff > 5.0
    if is_high_color:
        warning_reasons.append(
            f"High color saturation detected (inter-channel divergence: {color_diff:.1f} > 5.0). "
            f"Abdominal CT scans are strictly grayscale."
        )

    # Heuristic B: Border/Corner Brightness
    is_bright_border = (border_mean > 65.0) or (max_corner > 180.0)
    if is_bright_border:
        warning_reasons.append(
            f"Bright outer border or corner detected (border mean: {border_mean:.1f}, max corner: {max_corner:.1f}). "
            f"Abdominal CT scans feature dark scanner backgrounds (typically < 40.0)."
        )

    # Heuristic C: Document/Spreadsheet Luminance Profile
    is_document_like = (bright_frac > 0.20) or (img_mean > 125.0)
    if is_document_like:
        warning_reasons.append(
            f"Spreadsheet or document luminance profile detected "
            f"(bright pixel fraction: {bright_frac:.1%}, overall mean brightness: {img_mean:.1f}). "
            f"Medical CT scans feature predominantly dark parenchyma (typical mean < 80.0)."
        )

    # Heuristic D: Missing CT Air/Scanner Field
    lacks_dark_background = dark_frac < 0.15
    if lacks_dark_background:
        warning_reasons.append(
            f"Lacks characteristic dark scanner field (dark background fraction: {dark_frac:.1%} < 15.0%)."
        )

    suspected_non_ct = is_high_color or is_bright_border or is_document_like or lacks_dark_background
    is_valid_ct_candidate = not suspected_non_ct

    return {
        "is_valid_ct_candidate": is_valid_ct_candidate,
        "suspected_non_ct": suspected_non_ct,
        "is_high_color": is_high_color,
        "is_bright_border": is_bright_border,
        "is_document_like": is_document_like,
        "lacks_dark_background": lacks_dark_background,
        "metrics": {
            "color_diff": round(color_diff, 2),
            "border_mean": round(border_mean, 2),
            "max_corner": round(max_corner, 2),
            "img_mean": round(img_mean, 2),
            "bright_frac": round(bright_frac, 4),
            "dark_frac": round(dark_frac, 4)
        },
        "warnings": warning_reasons
    }
