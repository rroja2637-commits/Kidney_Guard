"""
Kidney Guard - Image Validation Module
Provides multi-stage validation for uploaded medical scans:
1. File extension and format check (JPG, JPEG, PNG, WEBP).
2. Image content decode & integrity verification using Pillow.
3. Out-of-Distribution (OOD) heuristic checks to identify non-CT inputs (e.g., Excel screenshots, color photos).
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import io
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
    Inspects image characteristics to detect potential Out-of-Distribution (OOD) inputs,
    such as Excel screenshots, text documents, or colorful everyday photographs.
    
    Diagnostic heuristics applied:
    1. Color Channel Saturation: Medical CT scans are grayscale; R, G, B are nearly identical.
    2. Border / Corner Intensity: Axial abdominal CT scans have a dark surrounding scanner field.
       Excel sheets and documents have white (near 255) borders.
    """
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size

    # 1. Color saturation check: compute mean inter-channel difference
    # For a genuine grayscale CT, |R - G| + |G - B| + |B - R| is close to 0.
    stat = ImageStat.Stat(rgb_image)
    r_mean, g_mean, b_mean = stat.mean[0], stat.mean[1], stat.mean[2]
    color_diff = abs(r_mean - g_mean) + abs(g_mean - b_mean) + abs(b_mean - r_mean)

    # 2. Border/Corner brightness check:
    # Sample corner patches (top-left, top-right, bottom-left, bottom-right)
    patch_w = max(4, int(width * 0.08))
    patch_h = max(4, int(height * 0.08))

    corners = [
        rgb_image.crop((0, 0, patch_w, patch_h)),
        rgb_image.crop((width - patch_w, 0, width, patch_h)),
        rgb_image.crop((0, height - patch_h, patch_w, height)),
        rgb_image.crop((width - patch_w, height - patch_h, width, height)),
    ]
    corner_means = [ImageStat.Stat(c.convert("L")).mean[0] for c in corners]
    avg_corner_brightness = sum(corner_means) / len(corner_means)

    is_high_color = color_diff > 25.0
    is_bright_border = avg_corner_brightness > 210.0  # Common in Excel screenshots / docs

    suspected_non_ct = is_high_color or is_bright_border
    warning_reasons = []

    if is_high_color:
        warning_reasons.append("High color saturation detected (Abdominal CT scans are typically grayscale).")
    if is_bright_border:
        warning_reasons.append("Bright outer borders detected (Typical of screenshots or documents, whereas CT scans feature dark scanner backgrounds).")

    return {
        "suspected_non_ct": suspected_non_ct,
        "is_high_color": is_high_color,
        "is_bright_border": is_bright_border,
        "color_diff": round(color_diff, 2),
        "corner_brightness": round(avg_corner_brightness, 2),
        "warnings": warning_reasons
    }
